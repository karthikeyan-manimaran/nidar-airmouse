#!/usr/bin/env python3
"""Sensor-fusion node: D455 visual odometry + PX4 optical-flow velocity + gyro +
rangefinder  ->  odom->base_link,  and  SLAM pose -> PX4 (external vision).

          D455 --rtabmap rgbd_odometry--> /vo/odom ----------.
   flow (CAN) -> PX4 EKF2 -> /mavros/local_position/velocity_body -> FusionEKF -> TF odom->base_link
                  Pixhawk IMU -> /mavros/imu/data (yaw rate) ----'       |          /nidar/odom
        rangefinder -> /mavros/distance_sensor/... (AutoQuad filter) ---'
   RPLidar -> /scan_level -> lidar compass (maze walls are axis-aligned) -> absolute yaw
                                (bounds yaw drift, calibrates the gyro bias together with VO)
   RPLidar -> slam_toolbox -> TF map->odom   (removes the drift of everything above)

   vision bridge: TF map->base_link (+ fused height) -> /mavros/vision_pose/pose (30 Hz)
                  PX4 EKF2 fuses it with flow + range + IMU  => stable position hold.

Feedback: the flow velocity read from PX4 has (weakly) seen the vision pose we send.
It is only used to cross-check VO and to bridge VO dropouts, so the loop gain is small.
"""
import json
import math

import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import PoseStamped, TransformStamped, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Imu, LaserScan, Range
from std_msgs.msg import String

from .fusion import FusionEKF, FusionParams
from .lidar_compass import LidarCompass, dominant_axis
from .ros_util import (QOS_RELIABLE, QOS_SENSOR, quat_from_yaw, stamp_to_sec, transform_to_matrix,
                       yaw_from_quat)


class FusionNode(Node):
    def __init__(self):
        super().__init__("nidar_fusion")
        d = self.declare_parameter
        d("vo_topic", "/vo/odom")
        d("vel_topic", "/mavros/local_position/velocity_body")
        d("imu_topic", "/mavros/imu/data")
        d("range_topic", "/mavros/distance_sensor/rangefinder_pub")
        d("px4_pose_topic", "/mavros/local_position/pose")    # height fallback if no range
        d("odom_frame", "odom")
        d("base_frame", "base_link")
        d("map_frame", "map")
        d("rate", 30.0)
        d("send_vision", False)
        d("vision_topic", "/mavros/vision_pose/pose")
        d("vision_rate", 30.0)
        d("map_tf_timeout", 0.4)
        d("use_flow_velocity", True)
        d("r_vo_pos", 0.03)
        d("r_vel", 0.12)
        d("vo_vel_gate", 0.6)
        d("compass_enable", True)               # lidar compass: absolute yaw from axis-aligned maze walls
        d("compass_topic", "/scan_level")
        d("compass_min_strength", 0.55)
        d("compass_gate_deg", 8.0)
        d("compass_noise_deg", 2.0)
        d("compass_max_rate", 0.25)             # rad/s: skip compass while turning fast (scan skew + latency)
        g = lambda n: self.get_parameter(n).value
        self.odom_frame, self.base_frame, self.map_frame = g("odom_frame"), g("base_frame"), g("map_frame")
        self.send_vision = g("send_vision")
        self.map_tf_timeout = g("map_tf_timeout")
        self.use_flow = g("use_flow_velocity")
        self.ekf = FusionEKF(FusionParams(r_vo_pos=g("r_vo_pos"), r_vel=g("r_vel"), vo_vel_gate=g("vo_vel_gate"),
                                          r_compass=math.radians(g("compass_noise_deg"))))
        self.compass = LidarCompass(min_strength=g("compass_min_strength"), gate_deg=g("compass_gate_deg"))
        self.laser_T = None
        self.compass_max_rate = g("compass_max_rate")
        self.last_range_t = -1e9
        self.vision_sent = 0
        self.vision_ok = False

        self.tf_br = tf2_ros.TransformBroadcaster(self)
        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=5.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self, spin_thread=False)

        self.create_subscription(Odometry, g("vo_topic"), self.on_vo, QOS_SENSOR)
        self.create_subscription(TwistStamped, g("vel_topic"), self.on_vel, QOS_SENSOR)
        self.create_subscription(Imu, g("imu_topic"), self.on_imu, QOS_SENSOR)
        self.create_subscription(Range, g("range_topic"), self.on_range, QOS_SENSOR)
        self.create_subscription(PoseStamped, g("px4_pose_topic"), self.on_px4_pose, QOS_SENSOR)
        if g("compass_enable"):
            self.create_subscription(LaserScan, g("compass_topic"), self.on_scan, QOS_SENSOR)
        self.odom_pub = self.create_publisher(Odometry, "/nidar/odom", QOS_SENSOR)
        self.status_pub = self.create_publisher(String, "/nidar/fusion/status", QOS_RELIABLE)
        self.vision_pub = self.create_publisher(PoseStamped, g("vision_topic"), QOS_RELIABLE)

        self.create_timer(1.0 / g("rate"), self.tick)
        if self.send_vision:
            self.create_timer(1.0 / g("vision_rate"), self.send_vision_pose)
        self.create_timer(0.5, self.publish_status)
        self.get_logger().info("fusion up: VO + flow velocity + gyro + rangefinder -> odom; SLAM -> PX4 vision")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # ------------------------------------------------------------ inputs
    def on_vo(self, m: Odometry):
        p = m.pose.pose.position
        self.ekf.update_vo(self.now(), (p.x, p.y, p.z), yaw_from_quat(m.pose.pose.orientation),
                           cov_xx=m.pose.covariance[0], t_meas=stamp_to_sec(m.header.stamp))

    def on_vel(self, m: TwistStamped):
        if self.use_flow:
            v = m.twist.linear
            self.ekf.update_body_velocity(self.now(), (v.x, v.y, v.z))

    def on_imu(self, m: Imu):
        self.ekf.gyro_z = m.angular_velocity.z

    def on_range(self, m: Range):
        if self.ekf.update_range(self.now(), m.range):
            self.last_range_t = self.now()

    def on_scan(self, m: LaserScan):
        """Lidar compass: dominant wall direction -> absolute yaw (mod 90 deg)."""
        if self.laser_T is None:
            try:
                self.laser_T = transform_to_matrix(
                    self.tf_buffer.lookup_transform(self.base_frame, m.header.frame_id, Time()))
            except Exception:
                return
        if self.ekf.gyro_z is not None and abs(self.ekf.gyro_z - self.ekf.gyro_bias) > self.compass_max_rate:
            return                                # a scan taken mid-spin is skewed: gyro carries yaw here
        r = np.asarray(m.ranges, dtype=np.float64)
        a = m.angle_min + np.arange(r.size) * m.angle_increment
        ok = np.isfinite(r) & (r > max(m.range_min, 0.15)) & (r < 8.0)
        if ok.sum() < 60:
            return
        pts = np.stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok]), np.zeros(ok.sum()), np.ones(ok.sum())])
        pb = (self.laser_T @ pts)[:2].T                       # scan order preserved
        theta, strength, _ = dominant_axis(pb)
        y = self.compass.measure(theta, strength, self.ekf.yaw)
        if y is not None:
            self.ekf.update_yaw_absolute(self.now(), y)

    def on_px4_pose(self, m: PoseStamped):
        # height fallback only when no rangefinder topic arrives (EKF2 height = range anyway)
        if self.now() - self.last_range_t > 1.0:
            self.ekf.update_range(self.now(), m.pose.position.z)

    # ----------------------------------------------------------- outputs
    def tick(self):
        t = self.now()
        self.ekf.predict(t)
        x, y, z = self.ekf.pos
        yaw = self.ekf.yaw
        stamp = self.get_clock().now().to_msg()
        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id, tf.child_frame_id = self.odom_frame, self.base_frame
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = x, y, z
        q = quat_from_yaw(yaw)
        (tf.transform.rotation.x, tf.transform.rotation.y,
         tf.transform.rotation.z, tf.transform.rotation.w) = q
        self.tf_br.sendTransform(tf)

        od = Odometry()
        od.header.stamp = stamp
        od.header.frame_id, od.child_frame_id = self.odom_frame, self.base_frame
        od.pose.pose.position.x, od.pose.pose.position.y, od.pose.pose.position.z = x, y, z
        od.pose.pose.orientation = tf.transform.rotation
        vx, vy, vz = self.ekf.vel
        c, s = math.cos(yaw), math.sin(yaw)
        od.twist.twist.linear.x, od.twist.twist.linear.y = c * vx + s * vy, -s * vx + c * vy
        od.twist.twist.linear.z = vz
        self.odom_pub.publish(od)

    def send_vision_pose(self):
        """SLAM-corrected pose -> PX4 EKF2 external vision."""
        self.vision_ok = False
        if not self.ekf.health(self.now())["ok"]:
            return                                   # PX4 falls back to flow-only on EV timeout
        try:
            tf = self.tf_buffer.lookup_transform(self.map_frame, self.base_frame, Time())
        except Exception:
            return
        if self.now() - stamp_to_sec(tf.header.stamp) > self.map_tf_timeout:
            return
        ps = PoseStamped()
        ps.header.stamp = tf.header.stamp
        ps.header.frame_id = self.map_frame
        ps.pose.position.x = tf.transform.translation.x
        ps.pose.position.y = tf.transform.translation.y
        ps.pose.position.z = float(self.ekf.pos[2])
        ps.pose.orientation = tf.transform.rotation
        self.vision_pub.publish(ps)
        self.vision_sent += 1
        self.vision_ok = True

    def publish_status(self):
        h = self.ekf.health(self.now())
        h.update(compass_axis_learnt=self.compass.axis is not None, vision_ok=self.vision_ok, vo_lost=self.ekf.vo_lost_count, vo_rejected=self.ekf.vo_rejects,
                 range_ok=self.now() - self.last_range_t < 1.0, z=round(float(self.ekf.pos[2]), 2))
        self.status_pub.publish(String(data=json.dumps(h)))
        if not h["ok"]:
            self.get_logger().warn("fusion: no VO and no flow velocity - odometry is dead-reckoning",
                                   throttle_duration_sec=2.0)


def main(args=None):
    rclpy.init(args=args)
    node = FusionNode()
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
