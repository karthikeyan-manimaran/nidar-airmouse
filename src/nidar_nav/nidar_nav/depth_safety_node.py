#!/usr/bin/env python3
"""Forward obstacle check from the D455 depth image.

The 2D lidar only sees one horizontal slice.  Hanging debris, a table edge, a
low beam ... can be inside the drone's volume but outside that slice.  This node
publishes the distance to the nearest depth return that lies inside the drone's
forward "tunnel" (|lateral| < half-width, |vertical| < half-height).
"""
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float32

from .ros_util import QOS_SENSOR, depth_to_metres, image_to_numpy


class DepthSafety(Node):
    def __init__(self):
        super().__init__("nidar_depth_safety")
        self.declare_parameter("depth_topic", "/camera/aligned_depth_to_color/image_raw")
        self.declare_parameter("info_topic", "/camera/color/camera_info")
        self.declare_parameter("half_width", 0.32)       # tunnel half-width (m)
        self.declare_parameter("half_height", 0.30)
        self.declare_parameter("cam_height_offset", 0.0) # camera optical centre above drone centre (m)
        self.declare_parameter("stride", 6)
        self.declare_parameter("zmin", 0.30)
        self.declare_parameter("zmax", 3.0)
        self.declare_parameter("min_pixels", 12)
        g = lambda n: self.get_parameter(n).value
        self.hw, self.hh, self.off = g("half_width"), g("half_height"), g("cam_height_offset")
        self.stride, self.zmin, self.zmax, self.minpix = int(g("stride")), g("zmin"), g("zmax"), int(g("min_pixels"))
        self.K = None
        self.create_subscription(CameraInfo, g("info_topic"), self.on_info, QOS_SENSOR)
        self.create_subscription(Image, g("depth_topic"), self.on_depth, QOS_SENSOR)
        self.pub = self.create_publisher(Float32, "/nidar/depth_front_min", QOS_SENSOR)

    def on_info(self, m: CameraInfo):
        self.K = (m.k[0], m.k[4], m.k[2], m.k[5])

    def on_depth(self, m: Image):
        if self.K is None:
            return
        try:
            z = depth_to_metres(image_to_numpy(m), m.encoding)
        except ValueError:
            return
        s = self.stride
        z = z[::s, ::s]
        fx, fy, cx, cy = self.K
        v, u = np.mgrid[0:z.shape[0], 0:z.shape[1]]
        u, v = u * s, v * s
        X = (u - cx) / fx * z                    # right
        Y = (v - cy) / fy * z + self.off         # down
        ok = (z > self.zmin) & (z < self.zmax) & (np.abs(X) < self.hw) & (np.abs(Y) < self.hh)
        out = Float32()
        if ok.sum() >= self.minpix:
            out.data = float(np.percentile(z[ok], 5))
        else:
            out.data = float("inf")
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = DepthSafety()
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
