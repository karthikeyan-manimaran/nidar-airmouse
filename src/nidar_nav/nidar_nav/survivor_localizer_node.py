#!/usr/bin/env python3
"""Turns YOLO 2D detections into survivor positions on the SLAM map.

detection bbox + aligned depth (D455) -> 3D point in camera frame
  -> range cross-checked with the RPLidar on the same bearing (lidar range used when it agrees)
  -> TF -> map frame -> multi-frame tracker -> /nidar/survivors (+ RViz markers).

Requires the RealSense driver to publish depth aligned to colour
(`align_depth.enable:=true`) so colour pixel coords index the depth image directly.
"""
import collections
import math

import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import Point, PoseStamped
from nidar_msgs.msg import DetectionArray, Survivor, SurvivorArray
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from visualization_msgs.msg import Marker, MarkerArray

from .grid_utils import ArenaGrid
from .lidar_refine import refine_range
from .ros_util import (QOS_LATCHED, QOS_RELIABLE, QOS_SENSOR, depth_to_metres, image_to_numpy,
                       stamp_to_sec, transform_to_matrix, yaw_from_quat)
from .survivor_tracker import SurvivorTracker


class SurvivorLocalizer(Node):
    def __init__(self):
        super().__init__("nidar_survivors")
        d = self.declare_parameter
        d("map_frame", "map")
        d("depth_topic", "/camera/aligned_depth_to_color/image_raw")
        d("info_topic", "/camera/color/camera_info")
        d("detections_topic", "/nidar/detections")
        d("target_labels", [""])             # [""] = accept every class your model outputs
        d("min_score", 0.55)
        d("min_hits", 3)
        d("merge_radius", 0.6)
        d("max_survivors", 6)
        d("depth_min", 0.4)
        d("depth_max", 5.0)
        d("roi_frac", 0.4)                   # central fraction of the bbox used for depth
        d("use_lidar", True)                 # refine range with the RPLidar when it agrees with depth
        d("lidar_gate", 0.45)                # m: lidar return must be this close to the depth range
        d("base_frame", "base_link")
        d("cell_size", 1.0)
        d("start_col", 0)
        d("start_row", 0)
        d("start_off_x", 0.5)
        d("start_off_y", 0.5)
        d("grid_yaw_deg", 0.0)
        d("flip_rows", False)

        g = lambda n: self.get_parameter(n).value
        self.map_frame = g("map_frame")
        labels = [l for l in g("target_labels") if l]
        self.labels = set(labels)
        self.min_score = g("min_score")
        self.dmin, self.dmax = g("depth_min"), g("depth_max")
        self.roi = g("roi_frac")
        self.use_lidar, self.lidar_gate = g("use_lidar"), g("lidar_gate")
        self.base_frame = g("base_frame")
        self.scan_xy = None
        self.scan_t = -1e9
        self.laser_T = None
        self.n_lidar = self.n_depth = 0
        self.tracker = SurvivorTracker(merge_radius=g("merge_radius"), min_hits=int(g("min_hits")),
                                       min_score=g("min_score"), max_survivors=int(g("max_survivors")))
        self.grid = ArenaGrid(cell_size=g("cell_size"), start_col=int(g("start_col")),
                              start_row=int(g("start_row")), start_off_x=g("start_off_x"),
                              start_off_y=g("start_off_y"), grid_yaw=math.radians(g("grid_yaw_deg")),
                              flip_rows=g("flip_rows"))
        self.have_origin = False
        self.K = None
        self.depths = collections.deque(maxlen=6)   # (stamp_sec, raw Image msg, frame_id) - converted on use
        self.depth_sub = None                       # only subscribed while a detector publishes
        self.depth_topic = g("depth_topic")
        self.det_topic = g("detections_topic")

        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self, spin_thread=False)

        self.create_subscription(CameraInfo, g("info_topic"), self.on_info, QOS_SENSOR)
        self.create_subscription(DetectionArray, g("detections_topic"), self.on_det, QOS_RELIABLE)
        self.create_subscription(PoseStamped, "/nidar/start_pose", self.on_start, QOS_LATCHED)
        self.create_subscription(LaserScan, "/scan", self.on_scan, QOS_SENSOR)
        self.pub = self.create_publisher(SurvivorArray, "/nidar/survivors", QOS_LATCHED)
        self.mk_pub = self.create_publisher(MarkerArray, "/nidar/survivor_markers", QOS_RELIABLE)
        self.create_timer(1.0, self.housekeeping)
        self.update_depth_sub()
        self.publish()
        self.get_logger().info("survivor localizer up")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_info(self, m: CameraInfo):
        self.K = (m.k[0], m.k[4], m.k[2], m.k[5])          # fx fy cx cy

    def on_depth(self, m: Image):
        # just keep the message; the float conversion happens only for frames that get a detection
        self.depths.append((stamp_to_sec(m.header.stamp), m, m.header.frame_id))

    def update_depth_sub(self):
        """Depth images cost CPU in Python: take them only while YOLO is running."""
        want = self.count_publishers(self.det_topic) > 0
        if want and self.depth_sub is None:
            self.depth_sub = self.create_subscription(Image, self.depth_topic, self.on_depth, QOS_SENSOR)
            self.get_logger().info("detector found -> depth subscription on")
        elif not want and self.depth_sub is not None:
            self.destroy_subscription(self.depth_sub)
            self.depth_sub = None
            self.depths.clear()

    def on_start(self, m: PoseStamped):
        self.grid.set_origin(m.pose.position.x, m.pose.position.y, yaw_from_quat(m.pose.orientation))
        self.have_origin = True
        self.publish()

    def on_scan(self, m: LaserScan):
        if not self.use_lidar:
            return
        if self.laser_T is None:
            try:
                self.laser_T = transform_to_matrix(
                    self.tf_buffer.lookup_transform(self.base_frame, m.header.frame_id, Time()))
            except Exception:
                return
        r = np.asarray(m.ranges, dtype=np.float32)
        a = m.angle_min + np.arange(r.size) * m.angle_increment
        ok = np.isfinite(r) & (r > m.range_min) & (r < min(m.range_max, 8.0))
        pts = np.stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok]), np.zeros(ok.sum()), np.ones(ok.sum())])
        self.scan_xy = (self.laser_T @ pts)[:2].T
        self.scan_t = self.now()

    def housekeeping(self):
        self.update_depth_sub()
        self.tracker.prune(self.now())

    # ------------------------------------------------------------------
    def on_det(self, msg: DetectionArray):
        if self.K is None or not self.depths or not msg.detections:
            return
        t_img = stamp_to_sec(msg.header.stamp)
        ts, dmsg, frame = min(self.depths, key=lambda d: abs(d[0] - t_img))
        if abs(ts - t_img) > 0.3:
            return
        try:
            depth = depth_to_metres(image_to_numpy(dmsg), dmsg.encoding)
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=5.0)
            return
        fx, fy, cx, cy = self.K
        try:
            tf = self.tf_buffer.lookup_transform(self.map_frame, msg.header.frame_id or frame,
                                                 Time.from_msg(msg.header.stamp),
                                                 timeout=Duration(seconds=0.05))
        except Exception:
            try:      # fall back to latest if the exact stamp is not in the buffer
                tf = self.tf_buffer.lookup_transform(self.map_frame, msg.header.frame_id or frame, Time())
            except Exception as e:
                self.get_logger().warn(f"no TF for detection: {e}", throttle_duration_sec=5.0)
                return
        T = transform_to_matrix(tf)
        T_bo = None                                     # base_link <- optical (static)
        if self.use_lidar and self.scan_xy is not None and self.now() - self.scan_t < 0.3:
            try:
                T_bo = transform_to_matrix(self.tf_buffer.lookup_transform(
                    self.base_frame, msg.header.frame_id or frame, Time()))
            except Exception:
                T_bo = None
        H, W = depth.shape[:2]
        changed = False
        for det in msg.detections:
            if det.score < self.min_score or (self.labels and det.label not in self.labels):
                continue
            u0, u1 = sorted((det.x_min, det.x_max))
            v0, v1 = sorted((det.y_min, det.y_max))
            cu, cv_ = (u0 + u1) / 2, (v0 + v1) / 2
            hw, hh = (u1 - u0) * self.roi / 2, (v1 - v0) * self.roi / 2
            a, b = int(max(0, cu - hw)), int(min(W, cu + hw + 1))
            c, e = int(max(0, cv_ - hh)), int(min(H, cv_ + hh + 1))
            if b <= a or e <= c:
                continue
            patch = depth[c:e, a:b]
            valid = patch[(patch > self.dmin) & (patch < self.dmax)]
            if valid.size < 5:
                continue
            z = float(np.median(valid))
            p_cam = np.array([(cu - cx) / fx * z, (cv_ - cy) / fy * z, z, 1.0])
            p_map = T @ p_cam
            if T_bo is not None:
                p_b = T_bo @ p_cam
                o = T_bo[:2, 3]
                bearing = math.atan2(p_b[1] - o[1], p_b[0] - o[0])
                half = max(math.atan2((u1 - u0) * 0.5 * 0.6, fx), math.radians(2.0))
                r_l, _ = refine_range(self.scan_xy, o, bearing, half,
                                      math.hypot(p_b[0] - o[0], p_b[1] - o[1]), gate=self.lidar_gate)
                if r_l is not None:
                    p_b2 = np.array([o[0] + r_l * math.cos(bearing), o[1] + r_l * math.sin(bearing), p_b[2], 1.0])
                    p_map = T @ np.linalg.inv(T_bo) @ p_b2
                    self.n_lidar += 1
                else:
                    self.n_depth += 1
            new = self.tracker.add(float(p_map[0]), float(p_map[1]), float(det.score), self.now())
            if new is not None:
                cell = self.grid.label_of(new.x, new.y) if self.have_origin else "?"
                self.get_logger().info(f"SURVIVOR #{new.id} confirmed at map ({new.x:.2f},{new.y:.2f}) cell {cell}"
                                       f"  [ranges so far: lidar {self.n_lidar}, depth-only {self.n_depth}]")
                changed = True
        if changed:
            self.publish()

    def publish(self):
        arr = SurvivorArray()
        arr.header.stamp = self.get_clock().now().to_msg()
        arr.header.frame_id = self.map_frame
        mk = MarkerArray()
        for tr in self.tracker.confirmed():
            s = Survivor()
            s.id = tr.id
            s.position = Point(x=tr.x, y=tr.y, z=0.0)
            s.grid_cell = self.grid.label_of(tr.x, tr.y) if self.have_origin else "?"
            s.hits = tr.hits
            s.confidence = float(tr.score_max)
            s.confirmed = True
            arr.survivors.append(s)
            for i, (mtype, txt) in enumerate(((Marker.SPHERE, ""), (Marker.TEXT_VIEW_FACING, f"#{tr.id} {s.grid_cell}"))):
                m = Marker()
                m.header = arr.header
                m.ns, m.id, m.type, m.action = "survivors", tr.id * 2 + i, mtype, Marker.ADD
                m.pose.position.x, m.pose.position.y, m.pose.position.z = tr.x, tr.y, 0.3 + 0.4 * i
                m.pose.orientation.w = 1.0
                m.scale.x = m.scale.y = m.scale.z = 0.35 if i == 0 else 0.3
                m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.1, 0.1, 1.0
                m.text = txt
                mk.markers.append(m)
        self.pub.publish(arr)
        self.mk_pub.publish(mk)


def main(args=None):
    rclpy.init(args=args)
    node = SurvivorLocalizer()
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
