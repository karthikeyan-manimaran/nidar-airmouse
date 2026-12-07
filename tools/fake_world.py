#!/usr/bin/env python3
"""Headless bench/dry-run harness - NOT part of the flight stack.

Stands in for slam_toolbox + lidar + D455 + Pixhawk so the real navigator,
mission manager, survivor localiser and GCS can be exercised on a laptop:
  * random maze ground truth, raycast lidar -> /scan and an incrementally built /map
  * TF map->base_link (perfect localisation) and camera TF
  * first-order velocity response to /nidar/cmd_vel, collision / wall-distance logging
  * fake depth image + detections for a few dummies
  * flight status machine answering /nidar/flight/cmd

  --fusion: instead of a perfect pose, publish what the real drone produces -
    drifting visual odometry (/vo/odom, incl. dropouts), flow body velocity,
    gyro, rangefinder with spikes - and emulate slam_toolbox's map->odom
    correction.  The real nidar_fusion node must then provide odom->base_link.

Usage:  python3 fake_world.py [--cells 5] [--seed 7] [--fusion]
"""
import argparse
import math
import os
import sys

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped, TwistStamped
from rclpy.time import Time
import tf2_ros
from nav_msgs.msg import OccupancyGrid, Odometry
from nidar_msgs.msg import Detection, DetectionArray
from rclpy.node import Node
from sensor_msgs.msg import BatteryState, CameraInfo, Image, Imu, LaserScan, Range
from std_msgs.msg import String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "nidar_nav", "test"))
from test_explore_sim import P, RES, WALL, make_maze  # noqa: E402

from nidar_nav.ros_util import QOS_RELIABLE, QOS_SENSOR  # noqa: E402

FX = FY = 380.0
CX, CY = 320.0, 180.0
CAM_X = 0.15
OPT = "camera_color_optical_frame"


def mat_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return ((R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s)
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = [0.0] * 4
    q[i] = 0.25 * s
    q[j] = (R[j, i] + R[i, j]) / s
    q[k] = (R[k, i] + R[i, k]) / s
    q[3] = (R[k, j] - R[j, k]) / s
    return tuple(q)


# Airframe footprint: Holybro X500 V2 (500 mm wheelbase) with 1045 (10") props, X layout
ARM = 0.25          # motor distance from centre (m)
PROP_R = 0.127      # prop radius (m)
_MOTORS = [(ARM * math.cos(a), ARM * math.sin(a)) for a in (math.pi / 4, 3 * math.pi / 4, -3 * math.pi / 4, -math.pi / 4)]

class FakeWorld(Node):
    def __init__(self, cells, seed, fusion=False):
        super().__init__("fake_world")
        self.fusion = fusion
        self.rng = np.random.default_rng(seed)
        self.vo = [0.0, 0.0, 0.0]          # VO pose in its own (drifting) frame: x, y, yaw
        self.vo_lost_until = 0.0
        self.next_vo_loss = 40.0
        self.err_max = 0.0
        self.err_sum = 0.0
        self.err_n = 0
        self.true = make_maze(cells, seed, n_rooms=1)
        self.S = self.true.shape[0]
        self.dist = cv2.distanceTransform((~self.true).astype(np.uint8), cv2.DIST_L2, 5) * RES
        self.est = np.full((self.S, self.S), -1, np.int8)
        c = lambda i: (i * P + WALL + (P - WALL) / 2) * RES
        self.x, self.y, self.yaw = c(0), c(0), 0.0
        self.vx = self.vy = self.wz = 0.0
        self.cmd = (0.0, 0.0, 0.0)
        self.cmd_t = 0.0
        far = cells - 1
        self.survivors = [(c(far), c(0)), (c(far // 2), c(far)), (c(far), c(far))][:3]
        self.state = "STANDBY"
        self.state_t = 0.0
        self.collisions = 0
        self.min_wall = 9.0
        self.min_prop = 9.0         # smallest prop-tip-to-wall gap seen in flight (m)
        self.start = (self.x, self.y)
        self.seen_ids = set()

        self.tf = TransformBroadcaster(self)
        st = StaticTransformBroadcaster(self)
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = "base_link", "laser"
        t.transform.rotation.w = 1.0
        tfs = [t]
        if fusion:      # camera is mounted on the body: static base_link -> optical
            t2 = TransformStamped()
            t2.header.stamp = t.header.stamp
            t2.header.frame_id, t2.child_frame_id = "base_link", OPT
            t2.transform.translation.x, t2.transform.translation.z = CAM_X, 0.05
            q = mat_to_quat(np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float))
            t2.transform.rotation.x, t2.transform.rotation.y, t2.transform.rotation.z, t2.transform.rotation.w = q
            tfs.append(t2)
        st.sendTransform(tfs)

        self.create_subscription(TwistStamped, "/nidar/cmd_vel", self.on_cmd, QOS_RELIABLE)
        self.create_subscription(String, "/nidar/flight/cmd", self.on_flight, QOS_RELIABLE)
        self.scan_pub = self.create_publisher(LaserScan, "/scan", QOS_SENSOR)
        self.map_pub = self.create_publisher(OccupancyGrid, "/map", QOS_RELIABLE)
        self.fs_pub = self.create_publisher(String, "/nidar/flight/status", QOS_RELIABLE)
        self.bat_pub = self.create_publisher(BatteryState, "/mavros/battery", QOS_SENSOR)
        self.depth_pub = self.create_publisher(Image, "/camera/aligned_depth_to_color/image_raw", QOS_SENSOR)
        self.info_pub = self.create_publisher(CameraInfo, "/camera/color/camera_info", QOS_SENSOR)
        self.det_pub = self.create_publisher(DetectionArray, "/nidar/detections", QOS_RELIABLE)

        if fusion:
            self.vo_pub = self.create_publisher(Odometry, "/vo/odom", QOS_SENSOR)
            self.vel_pub = self.create_publisher(TwistStamped, "/mavros/local_position/velocity_body", QOS_SENSOR)
            self.imu_pub = self.create_publisher(Imu, "/mavros/imu/data", QOS_SENSOR)
            self.rng_pub = self.create_publisher(Range, "/mavros/distance_sensor/rangefinder_pub", QOS_SENSOR)
            self.tf_buffer = tf2_ros.Buffer()
            self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self, spin_thread=False)
            self.create_timer(1 / 30.0, self.fusion_sensors)
            self.create_timer(0.1, self.fake_slam)
        self.last = self.now()
        self.create_timer(0.02, self.physics)
        self.create_timer(0.1, self.sense)
        self.create_timer(0.1, self.camera)
        self.create_timer(1.0, self.publish_map)
        self.create_timer(0.2, lambda: self.fs_pub.publish(String(data=self.state)))
        self.create_timer(10.0, self.report)
        self.get_logger().info(f"fake world: {cells}x{cells} maze, start=({self.x:.2f},{self.y:.2f}), survivors={self.survivors}")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_cmd(self, m):
        self.cmd = (m.twist.linear.x, m.twist.linear.y, m.twist.angular.z)
        self.cmd_t = self.now()

    def on_flight(self, m):
        c = m.data
        if c == "takeoff" and self.state in ("STANDBY", "LANDED"):
            self.state, self.state_t = "TAKING_OFF", self.now()
        elif c == "land":
            self.state, self.state_t = "LANDING", self.now()

    # ------------------------------------------------------------------ physics
    def physics(self):
        t = self.now()
        dt = t - self.last
        self.last = t
        if self.state == "TAKING_OFF" and t - self.state_t > 2.0:
            self.state = "AIRBORNE"
        if self.state == "LANDING" and t - self.state_t > 1.5:
            self.state = "LANDED"
        flying = self.state == "AIRBORNE"
        cx, cy, cw = self.cmd if (flying and t - self.cmd_t < 0.5) else (0.0, 0.0, 0.0)
        a = min(1.0, dt / 0.25)                                    # velocity response lag
        self.vx += (cx - self.vx) * a
        self.vy += (cy - self.vy) * a
        self.wz += (cw - self.wz) * a
        self.yaw += self.wz * dt
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        nx = self.x + (c * self.vx - s * self.vy) * dt
        ny = self.y + (s * self.vx + c * self.vy) * dt
        ix, iy = int(nx / RES), int(ny / RES)
        moved = (0.0, 0.0)
        if self.prop_clear(nx, ny, self.yaw) < 0.0:      # any prop disk touches a wall
            self.collisions += 1
            self.vx = self.vy = 0.0
        else:
            self.x, self.y = nx, ny
            moved = (self.vx * dt, self.vy * dt)
        if self.fusion:   # drifting VO: 2 % scale error, yaw drift
            self.vo[2] += self.wz * dt * 1.01 + self.rng.normal(0, 0.0005)
            cv, sv = math.cos(self.vo[2]), math.sin(self.vo[2])
            self.vo[0] += 1.02 * (cv * moved[0] - sv * moved[1])
            self.vo[1] += 1.02 * (sv * moved[0] + cv * moved[1])
        ix, iy = int(self.x / RES), int(self.y / RES)
        if flying and 0 <= ix < self.S and 0 <= iy < self.S:
            self.min_wall = min(self.min_wall, float(self.dist[iy, ix]))
            self.min_prop = min(self.min_prop, self.prop_clear(self.x, self.y, self.yaw))
        if self.fusion:
            return
        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id, tf.child_frame_id = "map", "base_link"
        tf.transform.translation.x, tf.transform.translation.y = self.x, self.y
        tf.transform.rotation.z, tf.transform.rotation.w = math.sin(self.yaw / 2), math.cos(self.yaw / 2)
        # camera optical frame
        Rb = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        Rbo = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
        q = mat_to_quat(Rb @ Rbo)
        t2 = TransformStamped()
        t2.header = tf.header
        t2.header.frame_id, t2.child_frame_id = "map", OPT
        t2.transform.translation.x = self.x + CAM_X * c
        t2.transform.translation.y = self.y + CAM_X * s
        t2.transform.translation.z = 0.05
        t2.transform.rotation.x, t2.transform.rotation.y, t2.transform.rotation.z, t2.transform.rotation.w = q
        self.tf.sendTransform([tf, t2])

    # ------------------------------------------------------------ fusion mode
    def fusion_sensors(self):
        t = self.now()
        stamp = self.get_clock().now().to_msg()
        od = Odometry()
        od.header.stamp, od.header.frame_id, od.child_frame_id = stamp, "vo_odom", "base_link"
        if t > self.next_vo_loss:                       # VO loses tracking for 1 s, then restarts
            self.vo_lost_until, self.next_vo_loss = t + 1.0, t + 40.0
        if t < self.vo_lost_until:
            od.pose.covariance[0] = 9999.0
            self.vo = [0.0, 0.0, 0.0]                   # rtabmap restarts at identity
        od.pose.pose.position.x = self.vo[0] + self.rng.normal(0, 0.004)
        od.pose.pose.position.y = self.vo[1] + self.rng.normal(0, 0.004)
        od.pose.pose.position.z = 1.2
        od.pose.pose.orientation.z, od.pose.pose.orientation.w = math.sin(self.vo[2] / 2), math.cos(self.vo[2] / 2)
        self.vo_pub.publish(od)
        tw = TwistStamped()
        tw.header.stamp = stamp
        tw.twist.linear.x = self.vx + self.rng.normal(0, 0.05)
        tw.twist.linear.y = self.vy + self.rng.normal(0, 0.05)
        self.vel_pub.publish(tw)
        imu = Imu()
        imu.header.stamp = stamp
        imu.angular_velocity.z = self.wz + math.radians(0.5) + self.rng.normal(0, 0.01)   # biased gyro
        imu.orientation.w = 1.0
        self.imu_pub.publish(imu)
        r = Range()
        r.header.stamp = stamp
        r.range = 1.2 + self.rng.normal(0, 0.01) if self.rng.random() > 0.03 else 0.25   # spikes
        self.rng_pub.publish(r)

    def fake_slam(self):
        """slam_toolbox stand-in: publish map->odom so that map->base_link = truth (+5 cm noise)."""
        try:
            o = self.tf_buffer.lookup_transform("odom", "base_link", Time())
        except Exception:
            return
        ox, oy = o.transform.translation.x, o.transform.translation.y
        q = o.transform.rotation
        oyaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        if self.state == "AIRBORNE":      # heading drift of the fusion itself (before SLAM correction)
            self.odom_yaw_err = max(getattr(self, "odom_yaw_err", 0.0),
                                    abs((oyaw - self.yaw + math.pi) % (2 * math.pi) - math.pi))
        tx, ty = self.x + self.rng.normal(0, 0.02), self.y + self.rng.normal(0, 0.02)
        tyaw = self.yaw + self.rng.normal(0, 0.005)
        dyaw = tyaw - oyaw
        c, s = math.cos(dyaw), math.sin(dyaw)
        mx, my = tx - (c * ox - s * oy), ty - (s * ox + c * oy)
        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id, tf.child_frame_id = "map", "odom"
        tf.transform.translation.x, tf.transform.translation.y = mx, my
        tf.transform.rotation.z, tf.transform.rotation.w = math.sin(dyaw / 2), math.cos(dyaw / 2)
        self.tf.sendTransform(tf)
        # localisation error the autonomy actually sees (map->base_link vs truth) - before this correction
        try:
            mb = self.tf_buffer.lookup_transform("map", "base_link", Time())
            e = math.hypot(mb.transform.translation.x - self.x, mb.transform.translation.y - self.y)
            if self.state == "AIRBORNE":
                self.err_max = max(self.err_max, e)
                self.err_sum += e
                self.err_n += 1
        except Exception:
            pass

    # ------------------------------------------------------------------ sensors
    def raycast(self, angles, rng=8.0, step=0.025):
        d = np.arange(0.05, rng, step)
        X = self.x + np.cos(angles)[:, None] * d
        Y = self.y + np.sin(angles)[:, None] * d
        ix = np.clip((X / RES).astype(int), 0, self.S - 1)
        iy = np.clip((Y / RES).astype(int), 0, self.S - 1)
        hit = self.true[iy, ix]
        anyhit = hit.any(axis=1)
        first = np.where(anyhit, hit.argmax(axis=1), d.size)
        return d, ix, iy, anyhit, first

    def sense(self):
        n = 360
        world_ang = np.linspace(-math.pi, math.pi, n, endpoint=False)
        d, ix, iy, anyhit, first = self.raycast(world_ang + self.yaw)
        free = np.arange(d.size)[None, :] < first[:, None]
        self.est[iy[free], ix[free]] = 0
        rr = np.nonzero(anyhit)[0]
        self.est[iy[rr, first[rr]], ix[rr, first[rr]]] = 100
        m = LaserScan()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = "laser"
        m.angle_min, m.angle_max, m.angle_increment = -math.pi, math.pi, 2 * math.pi / n
        m.range_min, m.range_max = 0.1, 8.0
        r = np.where(anyhit, d[np.minimum(first, d.size - 1)], np.inf)
        m.ranges = [float(v) for v in r]
        self.scan_pub.publish(m)
        b = BatteryState()
        b.percentage = 0.9
        self.bat_pub.publish(b)

    def publish_map(self):
        m = OccupancyGrid()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = "map"
        m.info.resolution = RES
        m.info.width = m.info.height = self.S
        m.info.origin.orientation.w = 1.0
        m.data = self.est.ravel().tolist()
        self.map_pub.publish(m)

    def visible(self, px, py):
        n = int(math.hypot(px - self.x, py - self.y) / 0.03)
        xs = np.linspace(self.x, px, n)
        ys = np.linspace(self.y, py, n)
        return not self.true[(ys / RES).astype(int), (xs / RES).astype(int)].any()

    def camera(self):
        stamp = self.get_clock().now().to_msg()
        ci = CameraInfo()
        ci.header.stamp, ci.header.frame_id = stamp, OPT
        ci.width, ci.height = 640, 360
        ci.k = [FX, 0.0, CX, 0.0, FY, CY, 0.0, 0.0, 1.0]
        self.info_pub.publish(ci)
        depth = np.full((360, 640), 4000, np.uint16)
        dets = DetectionArray()
        dets.header.stamp, dets.header.frame_id = stamp, OPT
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        for sx, sy in self.survivors:
            dx, dy = sx - self.x, sy - self.y
            fb, lb = c * dx + s * dy - CAM_X, -s * dx + c * dy
            if fb < 0.6 or fb > 3.5 or not self.visible(sx, sy):
                continue
            u = CX + FX * (-lb) / fb
            if not (40 < u < 600):
                continue
            v = CY + FY * 0.1 / fb
            w, h = 0.5 * FX / fb, 0.9 * FY / fb
            x0, x1, y0, y1 = int(max(0, u - w / 2)), int(min(640, u + w / 2)), int(max(0, v - h / 2)), int(min(360, v + h / 2))
            depth[y0:y1, x0:x1] = int(fb * 1000)
            dets.detections.append(Detection(label="person", score=0.9, x_min=float(x0), y_min=float(y0),
                                             x_max=float(x1), y_max=float(y1)))
        im = Image()
        im.header.stamp, im.header.frame_id = stamp, OPT
        im.height, im.width, im.encoding, im.step = 360, 640, "16UC1", 640 * 2
        im.data = depth.tobytes()
        self.depth_pub.publish(im)
        self.det_pub.publish(dets)

    def prop_clear(self, x, y, yaw):
        """Smallest gap between any of the 4 prop disks and a wall (m); < 0 = strike."""
        c, s = math.cos(yaw), math.sin(yaw)
        best = 9.0
        for mx, my in _MOTORS:
            px, py = x + c * mx - s * my, y + s * mx + c * my
            ix, iy = int(px / RES), int(py / RES)
            if not (0 <= ix < self.S and 0 <= iy < self.S):
                return -1.0
            best = min(best, float(self.dist[iy, ix]) - PROP_R)
        return best

    def report(self):
        self.get_logger().info(f"[world] state={self.state} pos=({self.x:.2f},{self.y:.2f}) "
                               f"collisions={self.collisions} min_wall={self.min_wall:.2f}m min_prop_gap={self.min_prop:.3f}m "
                               f"home_dist={math.hypot(self.x - self.start[0], self.y - self.start[1]):.2f}m"
                               + (f" loc_err_mean={self.err_sum / max(1, self.err_n):.3f}m loc_err_max={self.err_max:.3f}m"
                                  f" odom_yaw_drift_max={math.degrees(getattr(self, 'odom_yaw_err', 0.0)):.2f}deg"
                                  if self.fusion else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--fusion", action="store_true")
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = FakeWorld(a.cells, a.seed, a.fusion)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.report()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
