#!/usr/bin/env python3
"""Waveshare IMX219-83 stereo camera on the Orin (2x CSI) -> the same topics as the RealSense driver.

  /camera/color/image_raw                     LEFT camera, rectified (bgr8)     -> yolo_node, GCS video
  /camera/color/camera_info                   its pinhole model (rectified)     -> survivor_localizer
  /camera/aligned_depth_to_color/image_raw    stereo depth (16UC1, mm), aligned pixel for pixel to the
                                              left image                        -> survivor_localizer
  TF camera_link -> camera_color_optical_frame (camera_link comes from sensors.launch.py: mount + tilt)

  /nidar/vo/velocity                          stereo VISUAL ODOMETRY: the drone's true velocity (body
                                              frame, TwistWithCovarianceStamped) -> drift filter in the
                                              explore node (removes optical-flow drift)

The board has no depth processor: SGBM runs here on the CPU at depth_scale (default half resolution),
only while somebody subscribes to the depth topic (survivor_localizer subscribes while YOLO runs).
The two sensors are NOT hardware-synchronised: a depth frame is only computed from a pair grabbed
within max_pair_dt (default 15 ms) - when the drone turns fast that rarely happens, and the localizer
falls back to the floor-plane / lidar range.

Without a calibration file (scripts/calibrate_stereo.py) the left image is published UNrectified
with the datasheet focal length and NO depth: YOLO works, positions come from the floor plane + lidar.

Jetson setup (JetPack 5, once): sudo /opt/nvidia/jetson-io/jetson-io.py -> "Configure for compatible
hardware" -> the dual IMX219 entry for your carrier -> reboot.  Test: ls /dev/video*  (video0 + video1),
gst-launch-1.0 nvarguscamerasrc sensor-id=0 num-buffers=30 ! fakesink.  Image too red: install
Waveshare's camera_overrides.isp (see scripts/setup_stereo_camera.sh).
"""
import os
import re
import threading
import time

import cv2
import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import TransformStamped, TwistWithCovarianceStamped
from rclpy.duration import Duration
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

from .ros_util import QOS_SENSOR, numpy_to_image
from .stereo_depth import StereoCalib, StereoRectifier, check_calib, gst_pipeline, nominal_K
from .stereo_vo import StereoVO


class Grabber:
    """Reads one camera as fast as it delivers; keeps only the newest frame + its arrival time."""

    def __init__(self, cap, name):
        self.cap, self.name = cap, name
        self.frame, self.t, self.n = None, 0.0, 0
        self.lock = threading.Lock()
        self.ok = True
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        fails = 0
        while self.ok:
            ok, f = self.cap.read()
            t = time.monotonic()
            if not ok:
                fails += 1
                if fails > 50:
                    self.ok = False
                time.sleep(0.01)
                continue
            fails = 0
            with self.lock:
                self.frame, self.t, self.n = f, t, self.n + 1

    def latest(self):
        with self.lock:
            return self.frame, self.t, self.n


class StereoCamera(Node):
    def __init__(self):
        super().__init__("nidar_stereo")
        d = self.declare_parameter
        d("source", "csi")                 # csi = nvarguscamerasrc (Jetson); v4l2 = /dev/video<id> (test)
        d("left_id", 0)                    # sensor-id of the LEFT camera (seen from behind, lens forward)
        d("right_id", 1)
        d("capture_width", 1640)           # IMX219 full-FOV 2x2-binned mode (1640x1232 @ 30 fps)
        d("capture_height", 1232)
        d("fps", 30)
        d("width", 640)                    # published size (YOLO runs at 640)
        d("height", 480)
        d("flip_method", 0)                # nvvidconv: 0 none, 2 rotate 180 (camera mounted upside down)
        d("calib_file", os.path.expanduser("~/nidar/config/imx219_stereo.yaml"))
        d("depth", True)
        d("depth_rate_hz", 10.0)
        d("depth_scale", 0.5)              # SGBM on 320x240: ~4x cheaper; 3 m -> ~13 cm depth step
        d("num_disp", 48)                  # at depth_scale 0.5: nearest depth ~0.35 m
        d("max_pair_dt", 0.015)            # s, left/right grab times must be this close for depth
        d("vo", True)                      # stereo visual odometry -> /nidar/vo/velocity
        d("vo_rate_hz", 15.0)
        d("vo_scale", 0.5)                 # VO on 320x240 (corners + LK + PnP: ~10 ms on the Orin)
        d("cam_pitch", 0.524)              # rad, camera tilted down (same value as sensors.launch.py)
        d("frame_id", "camera_color_optical_frame")
        d("parent_frame", "camera_link")
        g = lambda n: self.get_parameter(n).value
        self.g = g
        self.W, self.H = int(g("width")), int(g("height"))
        self.frame_id = g("frame_id")

        self.rect = None
        try:
            calib = StereoCalib.load(g("calib_file"))
            for p in check_calib(calib):
                self.get_logger().warn(f"calibration: {p}")
            self.rect = StereoRectifier(calib, (self.W, self.H), depth_scale=g("depth_scale"),
                                        num_disp=int(g("num_disp")))
            self.K = self.rect.K
            self.get_logger().info(f"calibration {g('calib_file')}: baseline {calib.baseline * 1000:.1f} mm, "
                                   f"rms {calib.rms:.2f} px, fx {self.K[0, 0]:.1f} px -> rectified + depth")
        except (FileNotFoundError, ValueError, cv2.error) as e:
            self.K = nominal_K(self.W, self.H)
            self.get_logger().warn(f"no stereo calibration ({e}) - publishing the LEFT image only "
                                   f"(datasheet fx {self.K[0, 0]:.0f} px), NO depth.  "
                                   f"Run scripts/calibrate_stereo.py")

        caps = []
        for sid in (int(g("left_id")), int(g("right_id"))):
            if g("source") == "csi":
                cap = cv2.VideoCapture(gst_pipeline(sid, int(g("capture_width")), int(g("capture_height")),
                                                    int(g("fps")), self.W, self.H, int(g("flip_method"))),
                                       cv2.CAP_GSTREAMER)
            else:
                cap = cv2.VideoCapture(sid)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.W)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.H)
            if not cap.isOpened():
                gst = re.search(r"GStreamer:\s+YES", cv2.getBuildInformation()) is not None
                raise RuntimeError(
                    f"camera {sid} ({g('source')}) did not open - check the CSI cable, the jetson-io dual "
                    f"IMX219 config, and that no other process uses it"
                    + ("" if gst else ".  THIS OpenCV HAS NO GSTREAMER (pip opencv-python, e.g. pulled in by "
                       "ultralytics): pip3 uninstall opencv-python opencv-python-headless  -> JetPack's cv2 is used"))
            caps.append(cap)
        self.left, self.right = Grabber(caps[0], "left"), Grabber(caps[1], "right")

        self.img_pub = self.create_publisher(Image, "/camera/color/image_raw", QOS_SENSOR)
        self.info_pub = self.create_publisher(CameraInfo, "/camera/color/camera_info", QOS_SENSOR)
        self.depth_pub = self.create_publisher(Image, "/camera/aligned_depth_to_color/image_raw", QOS_SENSOR)
        self.depth_job, self.depth_busy, self.depth_t = None, False, 0.0
        self.n_pub = self.n_depth = self.n_unsync = 0
        self.last_n = -1
        self.dlock = threading.Lock()
        threading.Thread(target=self.depth_worker, daemon=True).start()
        self.vo = None
        if g("vo") and self.rect is not None:
            sc = float(g("vo_scale"))
            Kv = self.K.copy()
            Kv[:2] *= sc
            self.vo = StereoVO(Kv, self.rect.baseline, float(g("cam_pitch")))
            self.vo_pub = self.create_publisher(TwistWithCovarianceStamped, "/nidar/vo/velocity", QOS_SENSOR)
            self.vo_job, self.vo_t, self.n_vo = None, 0.0, 0
            self.vlock = threading.Lock()
            threading.Thread(target=self.vo_worker, daemon=True).start()
        elif g("vo"):
            self.get_logger().warn("visual odometry needs the stereo calibration - off")

        st = TransformStamped()                                     # optical: z forward, x right, y down
        st.header.stamp = self.get_clock().now().to_msg()
        st.header.frame_id, st.child_frame_id = g("parent_frame"), self.frame_id
        st.transform.rotation.x, st.transform.rotation.y = -0.5, 0.5
        st.transform.rotation.z, st.transform.rotation.w = -0.5, 0.5
        self.static = tf2_ros.StaticTransformBroadcaster(self)
        self.static.sendTransform(st)

        self.create_timer(1.0 / float(g("fps")), self.tick)
        self.create_timer(10.0, self.report)
        self.get_logger().info(f"IMX219-83 stereo up: left id {g('left_id')}, right id {g('right_id')}, "
                               f"{self.W}x{self.H} @ {g('fps')} fps")

    def info(self, stamp) -> CameraInfo:
        m = CameraInfo()
        m.header.stamp, m.header.frame_id = stamp, self.frame_id
        m.width, m.height = self.W, self.H
        m.distortion_model = "plumb_bob"
        m.d = [0.0] * 5
        K = self.K
        m.k = [float(v) for v in K.ravel()]
        m.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        m.p = [float(K[0, 0]), 0.0, float(K[0, 2]), 0.0, 0.0, float(K[1, 1]), float(K[1, 2]), 0.0, 0.0, 0.0, 1.0, 0.0]
        return m

    def tick(self):
        lf, lt, ln = self.left.latest()
        if lf is None or ln == self.last_n:
            if not (self.left.ok and self.right.ok):
                self.get_logger().error("a camera stopped delivering frames", throttle_duration_sec=5.0)
            return
        self.last_n = ln
        # stamp = arrival time mapped to ROS time (both clocks advance together)
        stamp = (self.get_clock().now() - Duration(seconds=max(0.0, time.monotonic() - lt))).to_msg()
        rf, rt, _ = self.right.latest()
        if self.rect is not None and rf is not None:
            l, r = self.rect.rectify(lf, rf)
        else:
            l, r = lf, None
        self.img_pub.publish(numpy_to_image(l, "bgr8", stamp, self.frame_id))
        self.info_pub.publish(self.info(stamp))
        self.n_pub += 1
        if (self.vo is not None and r is not None and abs(lt - rt) <= float(self.g("max_pair_dt"))
                and time.monotonic() - self.vo_t >= 1.0 / float(self.g("vo_rate_hz"))):
            with self.vlock:
                self.vo_job, self.vo_t = (l, r, stamp, lt, abs(lt - rt)), time.monotonic()
        if (r is None or not self.g("depth") or self.depth_pub.get_subscription_count() == 0
                or time.monotonic() - self.depth_t < 1.0 / float(self.g("depth_rate_hz"))):
            return
        if abs(lt - rt) > float(self.g("max_pair_dt")):
            self.n_unsync += 1
            return
        with self.dlock:
            if not self.depth_busy:
                self.depth_job, self.depth_t = (l, r, stamp), time.monotonic()

    def depth_worker(self):
        while rclpy.ok():
            with self.dlock:
                job, self.depth_job = self.depth_job, None
                self.depth_busy = job is not None
            if job is None:
                time.sleep(0.005)
                continue
            l, r, stamp = job
            try:
                z = self.rect.depth(l, r)
                mm = np.clip(z * 1000.0, 0, 65535).astype(np.uint16)
                self.depth_pub.publish(numpy_to_image(mm, "16UC1", stamp, self.frame_id))
                self.n_depth += 1
            except Exception as e:
                self.get_logger().error(f"depth failed: {e!r}", throttle_duration_sec=5.0)
            with self.dlock:
                self.depth_busy = False

    def vo_worker(self):
        """Stereo VO on the newest synchronised pair.  The sensors are not hardware-synchronised: while
        the drone turns, the right image is late by dt_pair -> disparity off by fx * yaw_rate * dt_pair
        px -> the velocity is scaled wrong by that / disparity.  The published covariance says so."""
        sc = float(self.g("vo_scale"))
        while rclpy.ok():
            with self.vlock:
                job, self.vo_job = self.vo_job, None
            if job is None:
                time.sleep(0.003)
                continue
            l, r, stamp, lt, dpair = job
            try:
                if sc != 1.0:
                    l = cv2.resize(l, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
                    r = cv2.resize(r, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
                res = self.vo.step(l, r, lt)
            except Exception as e:
                self.get_logger().error(f"VO failed: {e!r}", throttle_duration_sec=5.0)
                continue
            if res is None:
                continue
            v = res.v_body
            m = TwistWithCovarianceStamped()
            m.header.stamp, m.header.frame_id = stamp, "base_link"
            m.twist.twist.linear.x, m.twist.twist.linear.y, m.twist.twist.linear.z = (float(q) for q in v)
            # noise: 3 cm/s + 4 % of speed, more with few inliers, plus the unsynchronised-pair error
            # (relative scale error ~ fx * yaw_rate * dt_pair / ~8 px typical disparity)
            sp = float(np.linalg.norm(v[:2]))
            sync = self.vo.fx * abs(getattr(self.vo, "last_rate", 0.0)) * dpair / 8.0
            sig = 0.03 + 0.04 * sp + sp * sync + 0.5 / max(res.inliers, 1)
            cov = [0.0] * 36
            cov[0] = cov[7] = cov[14] = sig * sig
            m.twist.covariance = cov
            self.vo_pub.publish(m)
            self.n_vo += 1

    def report(self):
        vo = f", VO {self.n_vo / 10:.1f}/s" if self.vo is not None else ""
        self.get_logger().info(f"images {self.n_pub / 10:.1f}/s, depth {self.n_depth / 10:.1f}/s{vo}, "
                               f"unsynced pairs skipped {self.n_unsync}")
        self.n_pub = self.n_depth = self.n_unsync = 0
        if self.vo is not None:
            self.n_vo = 0


def main(args=None):
    rclpy.init(args=args)
    node = StereoCamera()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:
        if rclpy.ok():
            raise
    finally:
        node.left.ok = node.right.ok = False
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
