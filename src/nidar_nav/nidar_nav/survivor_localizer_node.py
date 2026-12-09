#!/usr/bin/env python3
"""Turns YOLO 2D detections into survivor positions on the SLAM map.

At 1 m flight height the camera often sees only PART of a survivor (competition: mannequins) - a head, the
legs, a torso.  Every class of the team detector counts (whole_body / head / torso / limb, own minimum score
each); the boxes of one frame are grouped into person candidates first (parts inside a whole_body box, or
touching parts), so one mannequin = one candidate whose evidence combines its parts (survivor_tracker.py).

candidate -> range, in this order:
  1. depth aligned to the colour image (IMX219-83 stereo via stereo_camera_node, or a RealSense D455):
     median depth of the central part of a box (torso / whole_body / head / limb)
  2. no / invalid depth: FLOOR PLANE - the bottom edge of a whole_body / limb / torso box is where a sitting
     or lying survivor touches the floor; that pixel's ray meets the floor (camera height + tilt from TF)
  3. only a head in view: head width (~0.17 m) -> range
  -> metric size sanity check (a 'body' 4 cm tall at 3 m is no survivor)
  -> range cross-checked with the RPLidar on the same bearing (lidar range used when it agrees)
  -> TF -> map frame -> multi-frame tracker (min_hits frames + summed evidence) -> /nidar/survivors -> GCS map.
"""
import collections
import math

import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import Point, Pose, PoseArray, PoseStamped
from nidar_msgs.msg import DetectionArray, Survivor, SurvivorArray
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, LaserScan, Range
from visualization_msgs.msg import Marker, MarkerArray

from .grid_utils import ArenaGrid
from .lidar_refine import free_range, refine_range
from .ros_util import (QOS_LATCHED, QOS_RELIABLE, QOS_SENSOR, depth_to_metres, image_to_numpy,
                       stamp_to_sec, transform_to_matrix, yaw_from_quat)
from .survivor_tracker import (DEFAULT_CLASS_MIN, PART_LABELS, PartBox, SurvivorTracker, group_parts,
                               locate_candidate)


class SurvivorLocalizer(Node):
    def __init__(self):
        super().__init__("nidar_survivors")
        d = self.declare_parameter
        d("map_frame", "map")
        d("depth_topic", "/camera/aligned_depth_to_color/image_raw")
        d("info_topic", "/camera/color/camera_info")
        d("detections_topic", "/nidar/detections")
        d("target_labels", list(PART_LABELS))   # classes that are evidence of a survivor ([""] = all)
        d("min_score", 0.5)                  # candidate evidence (parts combined) needed per frame
        for lab, v in DEFAULT_CLASS_MIN.items():
            d(f"min_score_{lab}", v)         # a box of this class below this is ignored
        d("limb_only_factor", 0.8)           # evidence x this when only limbs are seen (chair legs...)
        d("min_evidence", 1.6)               # summed frame evidence before a track is confirmed
        d("check_size", True)                # reject boxes with an impossible metric size
        d("min_hits", 3)
        d("merge_radius", 1.2)               # m: one survivor = one marker; positions from far views
                                             #   are ~0.5-1 m off (Gazebo), close views refine them
        d("max_survivors", 6)
        d("depth_min", 0.4)
        d("depth_max", 5.0)
        d("roi_frac", 0.4)                   # central fraction of the bbox used for depth
        d("use_lidar", True)                 # refine range with the RPLidar when it agrees with depth
        d("lidar_gate", 0.45)                # m: lidar return must be this close to the depth range
        d("behind_margin", 0.3)              # m: drop an estimate this far beyond the lidar's free range
        d("base_frame", "base_link")
        d("use_floor", True)                 # range from the floor plane when there is no depth
        d("floor_z", -0.20)                  # m, floor height in the ODOM frame (PX4 z = 0 is the flight
                                             #    controller on the ground, ~0.2 m above the floor) - only
                                             #    used when there is no rangefinder
        d("odom_frame", "odom")
        # camera height above the floor for the floor cue.  NOT the map-frame z: slam_toolbox is 2D, its
        # map->odom cancels the flight height (camera ~0 m in map -> every floor range ~3x too short).
        # downward rangefinder ([] = off).  MAVROS names it differently by version (Foxy on the drone:
        # distance_sensor/..., Humble: /mavros/rangefinder_pub) - subscribe to both
        d("range_topics", ["/mavros/distance_sensor/rangefinder_pub", "/mavros/rangefinder_pub"])
        d("rng_cam_dz", 0.07)                # m, camera above the rangefinder (gz x500: 0.02 - -0.05)
        d("rng_window", 2.0)                 # s, median of the rangefinder over this (a box below = short)
        d("floor_back", 0.20)                # m, survivor centre = floor contact point + this (away)
        d("depth_max_dt", 0.1)               # s, depth frame must be this close to the image
        d("scan_max_dt", 0.1)                # s, lidar scan used for the range must be this close to it
        d("debug_csv", "")                   # file: every localised observation (offline analysis)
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
        self.class_min = {lab: g(f"min_score_{lab}") for lab in DEFAULT_CLASS_MIN}
        for lab in self.labels - set(self.class_min):
            self.class_min[lab] = self.min_score      # other models: their own classes, plain threshold
        self.limb_only = g("limb_only_factor")
        self.check_size = g("check_size")
        self.n_cue = collections.Counter()
        self.dmin, self.dmax = g("depth_min"), g("depth_max")
        self.roi = g("roi_frac")
        self.use_lidar, self.lidar_gate = g("use_lidar"), g("lidar_gate")
        self.behind_margin, self.n_behind = g("behind_margin"), 0
        self.use_floor, self.floor_z, self.floor_back = g("use_floor"), g("floor_z"), g("floor_back")
        self.depth_max_dt = g("depth_max_dt")
        self.odom_frame, self.rng_cam_dz, self.rng_window = g("odom_frame"), g("rng_cam_dz"), g("rng_window")
        self.rngs = collections.deque(maxlen=200)       # (stamp, range m)
        self.n_hsrc = collections.Counter()
        self.img_h = None
        self.n_floor = 0
        self.base_frame = g("base_frame")
        self.scan_xy = None
        self.scan_t = -1e9
        self.scan_stamp = -1e9
        self.scans = collections.deque(maxlen=30)      # (stamp, xy base frame): ~3 s at 10 Hz
        self.n_tf_drop = 0
        self.g_scan_dt = g("scan_max_dt")
        self.dbg = open(g("debug_csv"), "w") if g("debug_csv") else None
        if self.dbg:
            self.dbg.write("t_img,cue,lidar,cam_x,cam_y,cam_yaw_deg,range,px,py,score,parts,cam_h\n")
        self.laser_T = None
        self.n_lidar = self.n_depth = 0
        self.tracker = SurvivorTracker(merge_radius=g("merge_radius"), min_hits=int(g("min_hits")),
                                       min_score=g("min_score"), max_survivors=int(g("max_survivors")),
                                       min_evidence=g("min_evidence"))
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
        for tp in g("range_topics"):
            if tp:
                self.create_subscription(Range, tp, self.on_range, QOS_SENSOR)
        self.pub = self.create_publisher(SurvivorArray, "/nidar/survivors", QOS_LATCHED)
        self.mk_pub = self.create_publisher(MarkerArray, "/nidar/survivor_markers", QOS_RELIABLE)
        # unconfirmed tracks (seen in < min_hits frames): explore_node turns the camera to them and slows
        # down, so a head / legs glimpsed while flying past stays in view long enough to be confirmed
        self.cand_pub = self.create_publisher(PoseArray, "/nidar/survivor_candidates", QOS_RELIABLE)
        self.create_timer(1.0, self.housekeeping)
        self.update_depth_sub()
        self.publish()
        self.get_logger().info("survivor localizer up")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_range(self, m: Range):
        if m.min_range <= m.range <= m.max_range and math.isfinite(m.range):
            self.rngs.append((self.now(), float(m.range)))     # arrival time: MAVROS stamps may not be sim time

    def camera_height(self, t_img: float, frame: str):
        """Camera height above the floor at t_img: rangefinder median (robust to a box passing below),
        else the odom-frame z (PX4 height) minus floor_z.  None if neither is available."""
        r = [v for t, v in self.rngs if t_img - self.rng_window <= t <= t_img + 0.2]
        if len(r) >= 3:
            self.n_hsrc["rangefinder"] += 1
            return float(np.median(r)) + self.rng_cam_dz
        try:
            tf = self.tf_buffer.lookup_transform(self.odom_frame, frame, Time(seconds=t_img))
            self.n_hsrc["odom"] += 1
            return tf.transform.translation.z - self.floor_z
        except Exception:
            return None

    def on_info(self, m: CameraInfo):
        self.K = (m.k[0], m.k[4], m.k[2], m.k[5])          # fx fy cx cy
        self.img_h = m.height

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
        self.scan_stamp = stamp_to_sec(m.header.stamp)
        self.scans.append((self.scan_stamp, self.scan_xy))

    def housekeeping(self):
        self.update_depth_sub()
        self.tracker.prune(self.now())

    # ------------------------------------------------------------------
    def on_det(self, msg: DetectionArray):
        if self.K is None or not msg.detections or (not self.depths and not self.use_floor):
            return
        t_img = stamp_to_sec(msg.header.stamp)
        depth, frame = None, msg.header.frame_id
        if self.depths:
            ts, dmsg, dframe = min(self.depths, key=lambda d: abs(d[0] - t_img))
            if abs(ts - t_img) <= self.depth_max_dt:
                try:
                    depth, frame = depth_to_metres(image_to_numpy(dmsg), dmsg.encoding), dframe
                except ValueError as e:
                    self.get_logger().error(str(e), throttle_duration_sec=5.0)
        if depth is None and not self.use_floor:
            return
        fx, fy, cx, cy = self.K
        try:
            tf = self.tf_buffer.lookup_transform(self.map_frame, msg.header.frame_id or frame,
                                                 Time.from_msg(msg.header.stamp),
                                                 timeout=Duration(seconds=0.05))
        except Exception as e:
            # no fallback to the LATEST pose: the drone turns in place (0.5 rad/s) and YOLO is ~0.3 s
            # behind - the latest heading puts the survivor 10-20 deg off.  Drop the frame (6 Hz).
            self.n_tf_drop += 1
            self.get_logger().warn(f"no TF at the image time - frame dropped ({self.n_tf_drop}): {e}",
                                   throttle_duration_sec=10.0)
            return
        T = transform_to_matrix(tf)
        # floor plane in the MAP frame: the camera height above the floor, measured, below the camera
        floor_map = None
        if self.use_floor:
            h = self.camera_height(t_img, msg.header.frame_id or frame)
            if h is not None and 0.2 < h < 5.0:
                floor_map = float(T[2, 3]) - h
        T_bo = None                                     # base_link <- optical (static)
        # lidar range only from a scan taken with the image (the latest scan is from where the drone
        # looks NOW - after a turn that is another direction)
        scan_xy = None
        if self.use_lidar and self.scans:
            st, sxy = min(self.scans, key=lambda sc: abs(sc[0] - t_img))
            if abs(st - t_img) < self.g_scan_dt:
                scan_xy = sxy
        if scan_xy is not None:
            try:
                T_bo = transform_to_matrix(self.tf_buffer.lookup_transform(
                    self.base_frame, msg.header.frame_id or frame, Time()))
            except Exception:
                T_bo = None
        if depth is not None:
            H, W = depth.shape[:2]
        else:
            H, W = (self.img_h or int(2 * cy)), int(2 * cx)
        boxes = []
        for det in msg.detections:
            if self.labels and det.label not in self.labels:
                continue
            u0, u1 = sorted((det.x_min, det.x_max))
            v0, v1 = sorted((det.y_min, det.y_max))
            boxes.append(PartBox(det.label, float(det.score), u0, v0, u1, v1))
        labels = sorted(self.labels) if self.labels else sorted({b.label for b in boxes})
        for lab in labels:
            self.class_min.setdefault(lab, self.min_score)
        changed = False
        for cand in group_parts(boxes, self.class_min, labels=labels, limb_only=self.limb_only):
            if cand.score < self.min_score:
                continue
            loc = locate_candidate(cand, T, self.K, W, H, depth=depth,
                                   floor_z=floor_map, floor_back=self.floor_back,
                                   roi=self.roi, dmin=self.dmin, dmax=self.dmax, check_size=self.check_size)
            if loc is None:
                continue
            p_map, p_cam, anchor, cue = loc
            self.n_cue[cue] += 1
            if cue == "floor":
                self.n_floor += 1
            if T_bo is not None:
                p_b = T_bo @ p_cam
                o = T_bo[:2, 3]
                bearing = math.atan2(p_b[1] - o[1], p_b[0] - o[0])
                half = max(math.atan2((anchor.u1 - anchor.u0) * 0.5 * 0.6, fx), math.radians(2.0))
                r_c = math.hypot(p_b[0] - o[0], p_b[1] - o[1])
                fr = free_range(scan_xy, o, bearing)
                if fr is not None and r_c > fr + self.behind_margin:
                    self.n_behind += 1                  # behind a wall the lidar sees: impossible
                    self.get_logger().info(f"survivor estimate {r_c:.2f} m is behind the wall at {fr:.2f} m"
                                           f" - dropped ({self.n_behind})", throttle_duration_sec=5.0)
                    continue
                r_l, _ = refine_range(scan_xy, o, bearing, half, r_c, gate=self.lidar_gate)
                if r_l is not None and fr is not None and r_l > fr + 0.05:
                    r_l = None                          # the wall behind it, not the survivor
                if r_l is not None:
                    p_b2 = np.array([o[0] + r_l * math.cos(bearing), o[1] + r_l * math.sin(bearing), p_b[2], 1.0])
                    p_map = T @ np.linalg.inv(T_bo) @ p_b2
                    self.n_lidar += 1
                else:
                    self.n_depth += 1
            rng = float(np.hypot(p_map[0] - T[0, 3], p_map[1] - T[1, 3]))       # camera -> survivor, m
            if self.dbg:
                fwd = T[:3, 2]                                  # optical z = viewing direction
                self.dbg.write(f"{t_img:.3f},{cue},{int(T_bo is not None and r_l is not None)},{T[0, 3]:.3f},"
                               f"{T[1, 3]:.3f},{math.degrees(math.atan2(fwd[1], fwd[0])):.1f},{rng:.3f},"
                               f"{p_map[0]:.3f},{p_map[1]:.3f},{cand.score:.2f},{'+'.join(sorted(cand.parts))},"
                               f"{(T[2, 3] - floor_map) if floor_map is not None else float('nan'):.3f}\n")
                self.dbg.flush()
            n_before = self.tracker.n_confirmed
            new = self.tracker.add(float(p_map[0]), float(p_map[1]), float(cand.score), self.now(), cand.parts,
                                   rng=rng)
            if self.tracker.n_confirmed < n_before + (new is not None):            # two tracks merged
                changed = True
            if new is not None:
                cell = self.grid.label_of(new.x, new.y) if self.have_origin else "?"
                self.get_logger().info(f"SURVIVOR #{new.id} confirmed at map ({new.x:.2f},{new.y:.2f}) cell {cell}"
                                       f"  seen as {'+'.join(sorted(new.parts))}, {new.hits} frames, "
                                       f"evidence {new.w:.2f}  [ranges: lidar {self.n_lidar}, "
                                       + ", ".join(f"{k} {v}" for k, v in sorted(self.n_cue.items()))
                                       + "; camera height from " + ", ".join(f"{k} {v}" for k, v in
                                                                            sorted(self.n_hsrc.items())) + "]")
                changed = True
        if changed:
            self.publish()
        self.publish_candidates()

    def publish_candidates(self):
        now = self.now()
        pa = PoseArray()
        pa.header.stamp = self.get_clock().now().to_msg()
        pa.header.frame_id = self.map_frame
        for tr in self.tracker.tracks:
            if not tr.confirmed and now - tr.last_t < 1.0:
                ps = Pose()
                ps.position.x, ps.position.y = tr.x, tr.y
                ps.orientation.w = 1.0
                pa.poses.append(ps)
        if pa.poses or self.cand_pub.get_subscription_count():
            self.cand_pub.publish(pa)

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
