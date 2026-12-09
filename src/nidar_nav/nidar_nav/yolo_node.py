#!/usr/bin/env python3
"""Adapter: runs the NIDAR survivor detector (YOLO26s-seg, classes whole_body / head / torso / limb,
models/NIDAR_survivor_FINAL_stageB.pt) on the colour stream and publishes
nidar_msgs/DetectionArray (/nidar/detections).  Boxes only (the README: the whole-body OUTLINE is weak,
the BOX is excellent).  survivor_localizer groups the boxes of a frame into person candidates (a head, the
legs or a torso alone also count - at 1 m height a mannequin is often only partly in view) and confirms a
survivor after >= min_hits frames.

On the Orin export the TensorRT engine ONCE on the Orin itself: scripts/setup_survivor_model.sh
(model_path *.engine is used when it exists, else the .pt).

If you already have a YOLO ROS node, skip this file and just make it publish
nidar_msgs/DetectionArray with header.stamp = the source image stamp.

Needs `pip install ultralytics` (JetPack: use the NVIDIA-built torch wheel), or
point model_path at a TensorRT .engine exported with `yolo export format=engine half=True`.
"""
import os

import rclpy
from nidar_msgs.msg import Detection, DetectionArray
from rclpy.node import Node
from sensor_msgs.msg import Image

from .ros_util import QOS_SENSOR, image_to_numpy


class YoloNode(Node):
    def __init__(self):
        super().__init__("nidar_yolo")
        d = self.declare_parameter
        d("model_path", os.path.expanduser("~/nidar/models/NIDAR_survivor_FINAL_stageB.engine"))
        d("task", "segment")        # the survivor model is a -seg model (TensorRT engines need the task)
        d("image_topic", "/camera/color/image_raw")
        d("conf", 0.35)             # publish all parts; the localizer applies per-class minimums (0.45-0.5)
        d("imgsz", 640)
        d("device", "0")            # "0" = first GPU (Orin), "cpu" for a laptop test
        d("max_rate_hz", 12.0)
        g = lambda n: self.get_parameter(n).value
        from ultralytics import YOLO          # imported late so the rest of the stack runs without it
        path = g("model_path")
        if not os.path.exists(path) and path.endswith(".engine") and os.path.exists(path[:-7] + ".pt"):
            self.get_logger().warn(f"{path} not found - using the .pt (slow; run scripts/setup_survivor_model.sh)")
            path = path[:-7] + ".pt"
        self.model = YOLO(path, task=g("task"))
        self.get_logger().info(f"classes: {self.model.names}")
        self.conf, self.imgsz, self.device = g("conf"), int(g("imgsz")), g("device")
        self.min_dt = 1.0 / g("max_rate_hz")
        self.last = 0.0
        self.pub = self.create_publisher(DetectionArray, "/nidar/detections", 10)
        self.create_subscription(Image, g("image_topic"), self.on_image, QOS_SENSOR)
        self.get_logger().info(f"YOLO model loaded: {path}")

    def on_image(self, m: Image):
        t = self.get_clock().now().nanoseconds * 1e-9
        if t - self.last < self.min_dt:
            return
        self.last = t
        frame = image_to_numpy(m)
        if m.encoding == "rgb8":                 # ultralytics takes numpy images in OpenCV (BGR) order,
            frame = frame[:, :, ::-1].copy()     # like its training data (cv2.imread); bgr8 goes as is
        res = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        out = DetectionArray()
        out.header = m.header
        names = res.names
        for b in res.boxes:
            x0, y0, x1, y1 = b.xyxy[0].tolist()
            out.detections.append(Detection(label=str(names[int(b.cls[0])]), score=float(b.conf[0]),
                                            x_min=x0, y_min=y0, x_max=x1, y_max=y1))
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = YoloNode()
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
