#!/usr/bin/env python3
"""/scan (tilted with the drone) + Pixhawk attitude  ->  /scan_level (gravity-levelled).

slam_toolbox and the lidar compass use /scan_level, so walls stay sharp and
straight while the drone pitches/rolls to accelerate, and floor/ceiling hits at
larger tilts are removed instead of becoming phantom walls.
"""
import math

import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Imu, LaserScan

from .footprint import Footprint, filter_scan
from .lidar_compass import level_scan
from .ros_util import QOS_SENSOR, yaw_from_quat


def roll_pitch(q):
    roll = math.atan2(2.0 * (q.w * q.x + q.y * q.z), 1.0 - 2.0 * (q.x * q.x + q.y * q.y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x))))
    return roll, pitch


class ScanLeveler(Node):
    def __init__(self):
        super().__init__("nidar_scan_leveler")
        d = self.declare_parameter
        d("in_topic", "/scan")
        d("out_topic", "/scan_level")
        d("imu_topic", "/mavros/imu/data")
        d("height_topic", "/mavros/local_position/pose")
        d("base_frame", "base_link")
        d("ceiling", 2.44)
        d("imu_timeout", 0.3)
        d("self_filter_footprint", True)   # drop returns that hit the drone itself (X500 V2 shape)
        g = lambda n: self.get_parameter(n).value
        self.base_frame, self.ceiling, self.imu_timeout = g("base_frame"), g("ceiling"), g("imu_timeout")
        self.fp = Footprint() if g("self_filter_footprint") else None
        self.self_hits = 0
        self.rp = None
        self.rp_t = -1e9
        self.height = None
        self.laser_yaw = None
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self, spin_thread=False)
        self.create_subscription(LaserScan, g("in_topic"), self.on_scan, QOS_SENSOR)
        self.create_subscription(Imu, g("imu_topic"), self.on_imu, QOS_SENSOR)
        self.create_subscription(PoseStamped, g("height_topic"), self.on_pose, QOS_SENSOR)
        self.pub = self.create_publisher(LaserScan, g("out_topic"), QOS_SENSOR)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def drop_tf(self):
        if self.tf_listener is not None:
            try:
                self.tf_listener.unregister()
            except Exception:
                pass
            self.tf_listener = None

    def on_imu(self, m: Imu):
        self.rp = roll_pitch(m.orientation)
        self.rp_t = self.now()

    def on_pose(self, m: PoseStamped):
        self.height = m.pose.position.z if m.pose.position.z > 0.3 else None   # on the ground: don't crop

    def on_scan(self, m: LaserScan):
        if self.laser_yaw is None:
            try:
                tf = self.tf_buffer.lookup_transform(self.base_frame, m.header.frame_id, Time())
                self.laser_yaw = yaw_from_quat(tf.transform.rotation)
                self.drop_tf()        # static mount: no need to process ~70 /tf msgs/s any more
            except Exception:
                self.laser_yaw = 0.0 if self.now() > 5.0 else None
                if self.laser_yaw is None:
                    return
                self.drop_tf()
        out = LaserScan()
        out.header = m.header
        out.angle_min, out.angle_max, out.angle_increment = m.angle_min, m.angle_max, m.angle_increment
        out.time_increment, out.scan_time = m.time_increment, m.scan_time
        out.range_min, out.range_max = m.range_min, m.range_max
        r = np.asarray(m.ranges, dtype=np.float64)
        ang = m.angle_min + np.arange(r.size) * m.angle_increment
        if self.fp is not None:                   # the drone's own arms / motors / props in the scan plane
            r, self.self_hits = filter_scan(r, ang, self.fp, lidar_yaw=self.laser_yaw)
        if self.rp is None or self.now() - self.rp_t > self.imu_timeout:
            out.ranges = [float(v) for v in r]    # no attitude: not levelled
        else:
            lv = level_scan(r, ang, self.rp[0], self.rp[1], self.laser_yaw, self.height, self.ceiling)
            out.ranges = [float(v) for v in lv]
        out.intensities = []
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = ScanLeveler()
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
