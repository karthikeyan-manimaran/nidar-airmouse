#!/usr/bin/env python3
"""Lidar -> PX4 Collision Prevention (works in RC Position mode).

Subscribes the levelled, self-filtered scan (/scan_level) and publishes the 72-sector
(5 deg) obstacle picture PX4 expects as OBSTACLE_DISTANCE, via MAVROS' obstacle_distance
plugin (/mavros/obstacle/send).  PX4 then stops / slides the drone before obstacles in
POSITION mode whatever the sticks do (CP_DIST, MPC_POS_MODE 0 or 3 on PX4 1.14 - see
docs/px4_params.txt).

Frames: MAVROS copies the LaserScan array straight into OBSTACLE_DISTANCE; its frame comes from the
plugin parameter /mavros/obstacle mav_frame, which MUST be BODY_FRD (set in config/mavros_px4.yaml -
the MAVROS default GLOBAL makes PX4 read sector 0 as NORTH).  BODY_FRD = angles CLOCKWISE from the
nose, so the conversion is done here:
  laser angle (CCW, laser frame) + lidar mounting yaw -> body FLU angle (CCW from nose)
  -> FRD angle = -FLU angle -> bin = round(FRD / 5 deg) mod 72, keep the nearest return.
A bin with no return is sent as max_distance + 1 cm ("no obstacle", MAVLink convention).
"""
import math

import numpy as np
import rclpy
import tf2_ros
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import LaserScan

from .ros_util import QOS_SENSOR, yaw_from_quat

from .obstacle_bins import BIN_DEG, N_BINS, scan_to_frd_bins


class ObstacleBridge(Node):
    def __init__(self):
        super().__init__("nidar_obstacle_bridge")
        d = self.declare_parameter
        d("scan_topic", "/scan_level")
        d("out_topic", "/mavros/obstacle/send")
        d("base_frame", "base_link")
        d("min_range", 0.20)      # m: closer returns are not trusted (own frame is already filtered)
        d("max_range", 12.0)      # m: indoor - S3 returns beyond this are ignored
        g = lambda n: self.get_parameter(n).value
        self.base_frame, self.rmin, self.rmax = g("base_frame"), g("min_range"), g("max_range")
        self.lidar_yaw = None
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self, spin_thread=False)
        self.pub = self.create_publisher(LaserScan, g("out_topic"), 10)
        self.create_subscription(LaserScan, g("scan_topic"), self.on_scan, QOS_SENSOR)
        self.sent = 0
        self.create_timer(10.0, lambda: self.get_logger().info(f"OBSTACLE_DISTANCE sent: {self.sent} in 10 s",
                                                               throttle_duration_sec=60.0))
        # make sure MAVROS tags the message BODY_FRD (its default GLOBAL = sectors relative to NORTH)
        self.frame_ok = False
        self.param_cli = self.create_client(SetParameters, "/mavros/obstacle/set_parameters")
        self.create_timer(2.0, self.ensure_body_frame)
        self.get_logger().info("lidar -> PX4 collision prevention bridge up")

    def ensure_body_frame(self):
        if self.frame_ok or not self.param_cli.service_is_ready():
            return
        req = SetParameters.Request()
        req.parameters = [Parameter(name="mav_frame", value=ParameterValue(
            type=ParameterType.PARAMETER_STRING, string_value="BODY_FRD"))]
        fut = self.param_cli.call_async(req)

        def done(f):
            try:
                ok = all(r.successful for r in f.result().results)
            except Exception:
                ok = False
            if ok:
                self.frame_ok = True
                self.get_logger().info("MAVROS obstacle frame = BODY_FRD (sectors relative to the nose)")
            else:
                self.get_logger().error("could not set /mavros/obstacle mav_frame=BODY_FRD - PX4 would read the "
                                        "sectors relative to NORTH", throttle_duration_sec=10.0)
        fut.add_done_callback(done)

    def on_scan(self, m: LaserScan):
        if not self.frame_ok:
            return                                 # never send with the wrong (north-relative) frame
        if self.lidar_yaw is None:
            try:
                tf = self.tf_buffer.lookup_transform(self.base_frame, m.header.frame_id, Time())
                self.lidar_yaw = yaw_from_quat(tf.transform.rotation)
                self.get_logger().info(f"lidar mounting yaw {math.degrees(self.lidar_yaw):.0f} deg")
                self.tf_listener.unregister()      # static mount: stop processing /tf
            except Exception:
                return
        a = m.angle_min + np.arange(len(m.ranges)) * m.angle_increment
        bins = scan_to_frd_bins(m.ranges, a, self.lidar_yaw, max(self.rmin, m.range_min), self.rmax)
        out = LaserScan()
        out.header.stamp = m.header.stamp
        out.header.frame_id = self.base_frame
        out.angle_min = 0.0
        out.angle_increment = math.radians(BIN_DEG)
        out.angle_max = math.radians(BIN_DEG * (N_BINS - 1))
        out.range_min, out.range_max = float(self.rmin), float(self.rmax)
        out.ranges = [float(v) for v in bins]
        self.pub.publish(out)
        self.sent += 1


def main(args=None):
    rclpy.init(args=args)
    node = ObstacleBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
