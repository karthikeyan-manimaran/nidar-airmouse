#!/usr/bin/env python3
"""Local navigator: goal -> A* on the SLAM map -> velocity commands (body frame).

Inputs : /map (slam_toolbox), TF map->base_link, /scan, /nidar/depth_front_min
         /nidar/nav/goal (PoseStamped, map frame), /nidar/nav/cmd ("stop"|"spin"|"hold")
Outputs: /nidar/cmd_vel (TwistStamped, FLU body frame), /nidar/nav/status, /nidar/nav/path

status: IDLE MOVING REACHED UNREACHABLE BLOCKED SPINNING SPIN_DONE SLAM_LOST
"""
import math

import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32, String

from .costmap import build_costmap, grid_from_occupancy
from .grid_utils import wrap_pi
from .planner import astar, nearest_traversable, shortcut
from .footprint import Footprint
from .reactive import ReactiveParams, reactive_filter
from .ros_util import (QOS_LATCHED, QOS_RELIABLE, QOS_SENSOR,
                       transform_to_matrix, yaw_from_quat)


class Navigator(Node):
    def __init__(self):
        super().__init__("nidar_navigator")
        d = self.declare_parameter
        d("map_frame", "map")
        d("base_frame", "base_link")
        d("plan_factor", 2)               # slam res 0.05 * 2 = 0.10 m planning grid
        d("r_hard", 0.34)                 # never plan closer than this to a wall (m)
        d("path_min_clear", 0.40)         # shortcutting never cuts closer than this
        d("v_max", 0.55)
        d("v_min_move", 0.12)
        d("accel", 0.5)                   # braking decel used for speed profile (m/s^2)
        d("lookahead", 0.55)
        d("goal_tol", 0.30)
        d("yaw_kp", 1.2)
        d("yaw_rate_max", 0.8)            # rad/s
        d("yaw_snap_deg", 90.0)           # 0 disables; snaps heading to maze axes
        d("spin_rate", 0.8)               # rad/s during scans
        d("replan_period", 0.7)
        d("control_rate", 20.0)
        d("pose_timeout", 0.5)
        d("scan_timeout", 0.5)
        d("depth_timeout", 0.5)
        d("depth_stop_enable", True)
        d("stuck_time", 5.0)
        d("stuck_dist", 0.10)
        d("bubble_radius", 0.44)          # drone bubble (prop circle), see nidar.yaml
        d("bubble_margin", 0.25)          # keep-out margin around it
        d("self_filter", 0.25)            # ignore lidar returns closer than this (own frame)
        d("scan_range_max", 1.5)          # only use returns within this range for reaction

        g = lambda n: self.get_parameter(n).value
        self.map_frame, self.base_frame = g("map_frame"), g("base_frame")
        self.factor = int(g("plan_factor"))
        self.r_hard = g("r_hard")
        self.path_min_clear = g("path_min_clear")
        self.v_max, self.v_min = g("v_max"), g("v_min_move")
        self.accel = g("accel")
        self.lookahead = g("lookahead")
        self.goal_tol = g("goal_tol")
        self.yaw_kp, self.yaw_rate_max = g("yaw_kp"), g("yaw_rate_max")
        self.snap = math.radians(g("yaw_snap_deg"))
        self.spin_rate = g("spin_rate")
        self.replan_period = g("replan_period")
        self.pose_timeout, self.scan_timeout = g("pose_timeout"), g("scan_timeout")
        self.depth_timeout, self.depth_stop = g("depth_timeout"), g("depth_stop_enable")
        self.stuck_time, self.stuck_dist = g("stuck_time"), g("stuck_dist")
        self.scan_range_max = g("scan_range_max")
        self.self_filter = g("self_filter")
        self.fp = Footprint()                     # X500 V2 shape: drop lidar hits on the drone itself
        self.rp = ReactiveParams(r_swept=g("bubble_radius"), stop_margin=g("bubble_margin"),
                                 rep_dist=g("bubble_margin") + 0.10)

        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self, spin_thread=False)

        self.map_msg = None
        self.cm = None                    # CostMap for current map (built lazily)
        self.cm_robot = None
        self.scan_pts = np.zeros((0, 2))
        self.scan_t = 0.0
        self.depth_min = float("inf")
        self.depth_t = 0.0
        self.laser_to_base = None
        self.yaw_ref = 0.0                # launch yaw: maze axes = yaw_ref + k*90deg
        self.snapped_yaw = None

        self.mode = "IDLE"
        self.status = "IDLE"
        self.goal = None
        self.path_w = []                  # world waypoints
        self.last_plan_t = 0.0
        self.spin_accum = 0.0
        self.spin_last_yaw = None
        self.progress_ref = None          # (t, x, y) for stuck detection

        self.create_subscription(OccupancyGrid, "/map", self.on_map, QOS_RELIABLE)
        self.create_subscription(LaserScan, "/scan", self.on_scan, QOS_SENSOR)
        self.create_subscription(Float32, "/nidar/depth_front_min", self.on_depth, QOS_SENSOR)
        self.create_subscription(PoseStamped, "/nidar/nav/goal", self.on_goal, QOS_RELIABLE)
        self.create_subscription(String, "/nidar/nav/cmd", self.on_cmd, QOS_RELIABLE)
        self.create_subscription(PoseStamped, "/nidar/start_pose", self.on_start, QOS_LATCHED)
        self.vel_pub = self.create_publisher(TwistStamped, "/nidar/cmd_vel", QOS_RELIABLE)
        self.status_pub = self.create_publisher(String, "/nidar/nav/status", QOS_RELIABLE)
        self.path_pub = self.create_publisher(Path, "/nidar/nav/path", QOS_RELIABLE)

        self.create_timer(1.0 / g("control_rate"), self.control)
        self.create_timer(0.2, lambda: self.status_pub.publish(String(data=self.status)))
        self.get_logger().info("navigator up")

    # ------------------------------------------------------------ inputs
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_map(self, m: OccupancyGrid):
        self.map_msg = m
        self.cm = None                                   # rebuild on demand

    def on_start(self, m: PoseStamped):
        self.yaw_ref = yaw_from_quat(m.pose.orientation)
        self.snapped_yaw = None

    def on_scan(self, m: LaserScan):
        if self.laser_to_base is None:
            try:
                tf = self.tf_buffer.lookup_transform(self.base_frame, m.header.frame_id, Time())
            except Exception:
                return
            self.laser_to_base = transform_to_matrix(tf)
        r = np.asarray(m.ranges, dtype=np.float32)
        ang = m.angle_min + np.arange(r.size) * m.angle_increment
        ok = np.isfinite(r) & (r > max(m.range_min, self.self_filter)) & (r < self.scan_range_max)
        if not ok.any():
            self.scan_pts = np.zeros((0, 2))
            self.scan_t = self.now()
            return
        p = np.stack([r[ok] * np.cos(ang[ok]), r[ok] * np.sin(ang[ok]), np.zeros(ok.sum()), np.ones(ok.sum())])
        pb = self.laser_to_base @ p
        pts = pb[:2].T
        self.scan_pts = pts[~self.fp.contains(pts[:, 0], pts[:, 1])]
        self.scan_t = self.now()

    def on_depth(self, m: Float32):
        self.depth_min = m.data
        self.depth_t = self.now()

    def on_goal(self, m: PoseStamped):
        self.goal = (m.pose.position.x, m.pose.position.y)
        self.mode = "GOTO"
        self.status = "MOVING"
        self.path_w = []
        self.last_plan_t = 0.0
        self.progress_ref = None

    def on_cmd(self, m: String):
        c = m.data.strip().lower()
        if c == "spin":
            self.mode, self.status = "SPIN", "SPINNING"
            self.spin_accum, self.spin_last_yaw = 0.0, None
        elif c == "stop":
            self.mode, self.status, self.goal, self.path_w = "IDLE", "IDLE", None, []
        elif c == "hold":
            self.mode = "HOLD"

    # ------------------------------------------------------------- helpers
    def get_pose(self):
        try:
            tf = self.tf_buffer.lookup_transform(self.map_frame, self.base_frame, Time())
        except Exception:
            return None
        age = self.now() - (tf.header.stamp.sec + tf.header.stamp.nanosec * 1e-9)
        if age > self.pose_timeout:
            return None
        t = tf.transform.translation
        return t.x, t.y, yaw_from_quat(tf.transform.rotation)

    def costmap(self, robot_xy):
        if self.map_msg is None:
            return None
        if self.cm is None or self.cm_robot is None or \
                math.hypot(robot_xy[0] - self.cm_robot[0], robot_xy[1] - self.cm_robot[1]) > 0.15:
            m = self.map_msg
            gm = grid_from_occupancy(m.data, m.info.width, m.info.height, m.info.resolution,
                                     m.info.origin.position.x, m.info.origin.position.y, self.factor)
            self.cm = build_costmap(gm, r_hard=self.r_hard, robot_xy=robot_xy)
            self.cm_robot = robot_xy
        return self.cm

    def publish_vel(self, vx, vy, wz):
        t = TwistStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = self.base_frame
        t.twist.linear.x, t.twist.linear.y, t.twist.angular.z = float(vx), float(vy), float(wz)
        self.vel_pub.publish(t)

    def obstacle_points(self):
        """Lidar points (+ depth-camera virtual point) in the body frame."""
        now = self.now()
        pts = self.scan_pts if now - self.scan_t < self.scan_timeout else None
        if self.depth_stop and now - self.depth_t < self.depth_timeout and math.isfinite(self.depth_min):
            cam = np.array([[self.depth_min, y] for y in (-0.15, 0.0, 0.15)])
            pts = cam if pts is None else np.vstack([pts, cam])
        return pts

    def snap_yaw(self, desired):
        if self.snap <= 0:
            return desired
        rel = wrap_pi(desired - self.yaw_ref)
        if self.snapped_yaw is not None and abs(wrap_pi(desired - self.snapped_yaw)) < math.radians(60):
            return self.snapped_yaw
        self.snapped_yaw = self.yaw_ref + round(rel / self.snap) * self.snap
        return self.snapped_yaw

    # --------------------------------------------------------- planning
    def replan(self, pose):
        cm = self.costmap(pose[:2])
        if cm is None:
            return False
        gm = cm.gm
        s = nearest_traversable(cm.cost, gm.w2c(pose[0], pose[1]), 6)
        gl = nearest_traversable(cm.cost, gm.w2c(*self.goal), 8)
        if s is None or gl is None:
            return False
        path = astar(cm.cost, s, gl)
        if path is None:
            return False
        path = shortcut(path, cm.cost, cm.dist, gm.res, self.path_min_clear)
        self.path_w = [gm.c2w(*p) for p in path]
        # replace the first waypoint by the true position, last by true goal if reachable
        self.path_w[0] = (pose[0], pose[1])
        self.publish_path()
        return True

    def publish_path(self):
        m = Path()
        m.header.frame_id = self.map_frame
        m.header.stamp = self.get_clock().now().to_msg()
        for x, y in self.path_w:
            ps = PoseStamped()
            ps.header = m.header
            ps.pose.position.x, ps.pose.position.y = x, y
            ps.pose.orientation.w = 1.0
            m.poses.append(ps)
        self.path_pub.publish(m)

    # ----------------------------------------------------------- control
    def control(self):
        pose = self.get_pose()
        if pose is None:
            self.publish_vel(0, 0, 0)
            if self.mode in ("GOTO", "SPIN"):
                self.status = "SLAM_LOST"
            return
        if self.status == "SLAM_LOST":
            self.status = "MOVING" if self.mode == "GOTO" else ("SPINNING" if self.mode == "SPIN" else "IDLE")

        x, y, yaw = pose
        pts = self.obstacle_points()
        cy, sy = math.cos(yaw), math.sin(yaw)

        if self.mode in ("IDLE", "HOLD"):
            vx, vy, _ = reactive_filter((0.0, 0.0), pts, self.rp, self.v_max)
            self.publish_vel(vx, vy, 0.0)
            return

        if self.mode == "SPIN":
            if self.spin_last_yaw is not None:
                self.spin_accum += abs(wrap_pi(yaw - self.spin_last_yaw))
            self.spin_last_yaw = yaw
            if self.spin_accum >= 2 * math.pi * 0.97:
                self.mode, self.status = "IDLE", "SPIN_DONE"
                self.publish_vel(0, 0, 0)
                return
            vx, vy, _ = reactive_filter((0.0, 0.0), pts, self.rp, self.v_max)
            self.publish_vel(vx, vy, self.spin_rate)
            return

        # ---------------- GOTO ----------------
        now = self.now()
        cm = self.costmap((x, y))
        if cm is None:
            self.publish_vel(0, 0, 0)
            return
        if not self.path_w or now - self.last_plan_t > self.replan_period:
            ok = self.replan(pose)
            self.last_plan_t = now
            if not ok:
                self.mode, self.status = "IDLE", "UNREACHABLE"
                self.get_logger().warn("no path to goal")
                self.publish_vel(0, 0, 0)
                return

        dist_goal = math.hypot(self.goal[0] - x, self.goal[1] - y)
        if dist_goal < self.goal_tol:
            self.mode, self.status = "IDLE", "REACHED"
            self.publish_vel(0, 0, 0)
            return

        # stuck detection
        if self.progress_ref is None:
            self.progress_ref = (now, x, y)
        elif now - self.progress_ref[0] > self.stuck_time:
            if math.hypot(x - self.progress_ref[1], y - self.progress_ref[2]) < self.stuck_dist:
                self.mode, self.status = "IDLE", "BLOCKED"
                self.get_logger().warn("no progress -> BLOCKED")
                self.publish_vel(0, 0, 0)
                return
            self.progress_ref = (now, x, y)

        # pure-pursuit target: first path point at >= lookahead from the robot (searching from the closest segment)
        tgt = self.path_w[-1]
        best_i, best_d = 0, 1e9
        for i, (px, py) in enumerate(self.path_w):
            dd = math.hypot(px - x, py - y)
            if dd < best_d:
                best_i, best_d = i, dd
        for (px, py) in self.path_w[best_i:]:
            if math.hypot(px - x, py - y) >= self.lookahead:
                tgt = (px, py)
                break
        else:
            tgt = self.path_w[-1]
        # interpolate along the segment so the target moves smoothly
        dx, dy = tgt[0] - x, tgt[1] - y
        dn = math.hypot(dx, dy)
        if dn < 1e-3:
            self.publish_vel(0, 0, 0)
            return
        heading = math.atan2(dy, dx)

        # speed profile
        v = self.v_max
        v = min(v, math.sqrt(2.0 * self.accel * max(dist_goal - 0.1, 0.0)) + self.v_min)
        r0, c0 = cm.gm.w2c(x, y)
        if cm.gm.in_bounds(r0, c0):
            clr = float(cm.dist[r0, c0])
            v *= float(np.clip((clr - 0.2) / 0.5, 0.45, 1.0))      # slower in tight spots
        # slow for upcoming turns (angle between current and next path direction)
        if best_i + 2 < len(self.path_w):
            a = self.path_w[best_i + 1]
            b = self.path_w[min(best_i + 2, len(self.path_w) - 1)]
            turn = abs(wrap_pi(math.atan2(b[1] - a[1], b[0] - a[0]) - heading))
            if turn > 0.5 and math.hypot(a[0] - x, a[1] - y) < 0.8:
                v *= 0.6

        # yaw: face travel direction (snapped to maze axes), rotate before driving fast
        want_yaw = self.snap_yaw(heading) if dist_goal > 0.5 else (self.snapped_yaw if self.snapped_yaw is not None else yaw)
        yaw_err = wrap_pi(want_yaw - yaw)
        wz = float(np.clip(self.yaw_kp * yaw_err, -self.yaw_rate_max, self.yaw_rate_max))
        v *= float(np.clip(1.0 - abs(yaw_err) / (math.pi / 2), 0.15, 1.0))

        # map-frame desired velocity -> body frame
        vmx, vmy = v * math.cos(heading), v * math.sin(heading)
        vbx = cy * vmx + sy * vmy
        vby = -sy * vmx + cy * vmy

        vbx, vby, info = reactive_filter((vbx, vby), pts, self.rp, self.v_max)
        self.publish_vel(vbx, vby, wz)


def main(args=None):
    rclpy.init(args=args)
    node = Navigator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:            # ExternalShutdownException on SIGTERM; anything else is real
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
