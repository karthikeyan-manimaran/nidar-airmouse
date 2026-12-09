#!/usr/bin/env python3
"""Video + scoring of a Gazebo run (started by run_gazebo_sim.sh; stops with Ctrl-C / SIGINT).

Frame (1920 x 1080, one per 0.5 s of simulated time, played at 10 fps = 5x speed):
  left   overhead camera of the whole arena: true track (green), the drone's own estimate (orange, lidar +
         flow fusion), planned path (cyan), mannequins (grey ring -> green when found), survivors reported
         by the stack (red #id), lidar contacts
  right  survivor camera with the YOLO boxes | chase camera | status line
At the end: <out>/nidar_gazebo.mp4 and RESULT lines (flight time, survivors found + position error,
localisation error of the stack vs the truth, closest approach of a prop tip to a wall).
"""
import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import time

import cv2
import sys
import numpy as np
import rclpy
from geometry_msgs.msg import PoseArray, PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from nidar_msgs.msg import DetectionArray, MissionStatus, SurvivorArray
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image
from tf2_msgs.msg import TFMessage

LATCHED = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
RELIABLE = QoSProfile(depth=10, reliability=QoSReliabilityPolicy.RELIABLE)
BOX_H = 0.5                              # clutter box height (make_world.py)
MOTOR, PROP_R = 0.174, 0.14              # gz x500: motors at (+-0.174, +-0.174), prop tips 0.386 m from the centre
COL = {"whole_body": (255, 140, 0), "head": (0, 200, 255), "torso": (255, 0, 200), "limb": (0, 255, 120)}


def to_bgr(m):
    a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
    if m.encoding == "rgb8":
        a = a[:, :, ::-1]
    return np.ascontiguousarray(a[:, :, :3])


def rect_dist(x, y, r):
    dx = max(r[0] - x, 0.0, x - r[2])
    dy = max(r[1] - y, 0.0, y - r[3])
    return math.hypot(dx, dy)


class Recorder(Node):
    def __init__(self, out, truth):
        super().__init__("nidar_sim_recorder")
        self.out, self.T = out, truth
        ov = truth["overview"]
        self.ov_f = (ov["px"] / 2) / math.tan(ov["hfov"] / 2)
        self.start = truth["start"]
        self.img = {"overview": None, "chase": None, "cam": None}
        self.dets, self.det_t = [], -1.0
        self.truth_track, self.est_track = [], []
        self.truth_pose, self.est_pose, self.flow_pose = None, None, None
        self.survivors, self.cands, self.path = [], [], []
        self.status = None
        self.loc_err, self.flow_err, self.min_clear = [], [], 9.0
        self.t_air0 = self.t_air1 = None
        self.writer = None
        self.frames = 0
        sub = self.create_subscription
        sub(Image, "/sim/overview/image", lambda m: self.on_img("overview", m), qos_profile_sensor_data)
        sub(Image, "/sim/chase/image", lambda m: self.on_img("chase", m), qos_profile_sensor_data)
        sub(Image, "/camera/color/image_raw", lambda m: self.on_img("cam", m), qos_profile_sensor_data)
        sub(DetectionArray, "/nidar/detections", self.on_det, 10)
        sub(TFMessage, "/sim/poses", self.on_truth, qos_profile_sensor_data)
        sub(PoseStamped, "/nidar/pose_map", self.on_est, 10)
        sub(PoseStamped, "/mavros/local_position/pose", self.on_flow, qos_profile_sensor_data)
        sub(SurvivorArray, "/nidar/survivors", self.on_surv, LATCHED)
        sub(PoseArray, "/nidar/survivor_candidates", lambda m: setattr(self, "cands",
            [(p.position.x, p.position.y) for p in m.poses]), RELIABLE)
        sub(Path, "/nidar/nav/path", lambda m: setattr(self, "path",
            [(p.pose.position.x, p.pose.position.y) for p in m.poses]), RELIABLE)
        sub(MissionStatus, "/nidar/mission_status", self.on_status, RELIABLE)
        self.slam_map = None
        self.truth_log = None
        self.min_clear_at = None
        sub(OccupancyGrid, "/map", lambda m: setattr(self, "slam_map", m), LATCHED)
        self.create_timer(0.5, self.frame)          # simulated time

    # map frame of the stack = PX4's local origin = the take-off point, axes = world axes
    def m2w(self, x, y):
        return x + self.start[0], y + self.start[1]

    def px(self, x, y, z=0.0):
        ov = self.T["overview"]
        k = self.ov_f / (ov["h"] - z)
        return int(round(ov["px"] / 2 + (x - ov["cx"]) * k)), int(round(ov["px"] / 2 - (y - ov["cy"]) * k))

    def on_img(self, key, m):
        self.img[key] = m

    def on_det(self, m):
        self.dets = [(d.label, d.score, d.x_min, d.y_min, d.x_max, d.y_max) for d in m.detections]
        self.det_t = time.monotonic()

    def on_truth(self, m):
        for tf in m.transforms:
            if tf.child_frame_id.split("::")[-1] == "nidar_x500_0":
                t, q = tf.transform.translation, tf.transform.rotation
                yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                self.truth_pose = (t.x, t.y, t.z, yaw)
                if t.z > 0.5:
                    cy_, sy_ = math.cos(yaw), math.sin(yaw)       # the 4 prop discs at the true pose
                    props = [(t.x + cy_ * mx - sy_ * my, t.y + sy_ * mx + cy_ * my)
                             for mx in (MOTOR, -MOTOR) for my in (MOTOR, -MOTOR)]
                    # clutter boxes are 0.5 m tall: they only count when the props are not above them
                    obst = self.T["walls"][:self.T["n_walls"]] if t.z > BOX_H + 0.15 else self.T["walls"]
                    c = min(rect_dist(px, py, r) for r in obst for px, py in props) - PROP_R
                    if c < self.min_clear:
                        self.min_clear_at = (t.x, t.y, math.degrees(yaw), self.status.state if self.status else "-",
                                             self.get_clock().now().nanoseconds * 1e-9)
                    self.min_clear = min(self.min_clear, c)
                return

    def on_est(self, m):
        self.est_pose = self.m2w(m.pose.position.x, m.pose.position.y)

    def on_flow(self, m):
        self.flow_pose = self.m2w(m.pose.position.x, m.pose.position.y)

    def on_surv(self, m):
        self.survivors = [(s.id, *self.m2w(s.position.x, s.position.y), s.grid_cell) for s in m.survivors]

    def on_status(self, m):
        self.status = m
        now = self.get_clock().now().nanoseconds * 1e-9
        if m.state in ("TAKEOFF", "EXPLORE", "RETURN", "LAND") and self.t_air0 is None:
            self.t_air0 = now
        if m.state in ("DONE", "ABORTED") and self.t_air0 is not None and self.t_air1 is None:
            self.t_air1 = now

    # ------------------------------------------------------------------ frame
    def frame(self):
        if self.img["overview"] is None or self.truth_pose is None:
            return
        tx, ty, tz, _ = self.truth_pose
        if self.truth_log is None:
            self.truth_log = open(os.path.join(self.out, "truth_pose.csv"), "w")
            self.truth_log.write("t,x,y,z,yaw_deg\n")
        self.truth_log.write(f"{self.get_clock().now().nanoseconds * 1e-9:.2f},{tx:.3f},{ty:.3f},{tz:.3f},"
                             f"{math.degrees(self.truth_pose[3]):.1f}\n")
        try:                                            # heartbeat for the run watchdog (sim time, state, truth)
            with open(os.path.join(self.out, "heartbeat.tmp"), "w") as f:
                f.write(f"{self.get_clock().now().nanoseconds * 1e-9:.2f} "
                        f"{self.status.state if self.status else '-'} {tx:.3f} {ty:.3f} {tz:.3f}\n")
            os.replace(os.path.join(self.out, "heartbeat.tmp"), os.path.join(self.out, "heartbeat.txt"))
        except OSError:
            pass
        if tz > 0.3:
            if not self.truth_track or math.dist(self.truth_track[-1], (tx, ty)) > 0.05:
                self.truth_track.append((tx, ty))
            if self.est_pose:
                self.est_track.append(self.est_pose)
                self.loc_err.append(math.dist(self.est_pose, (tx, ty)))
            if self.flow_pose:
                self.flow_err.append(math.dist(self.flow_pose, (tx, ty)))
        canvas = np.full((1080, 1920, 3), 18, np.uint8)
        ov = cv2.resize(to_bgr(self.img["overview"]), (1080, 1080))
        found = self.match()
        for s in self.T["survivors"]:
            p = self.px(s["x"], s["y"])
            ok = s["id"] in found
            cv2.circle(ov, p, 22, (60, 220, 60) if ok else (170, 170, 170), 3, cv2.LINE_AA)
        for c in self.cands:
            cv2.circle(ov, self.px(*self.m2w(*c)), 10, (0, 200, 255), 2, cv2.LINE_AA)
        if len(self.path) > 1:
            pts = np.array([self.px(*self.m2w(*q), 1.0) for q in self.path], np.int32)
            cv2.polylines(ov, [pts], False, (255, 220, 0), 2, cv2.LINE_AA)
        for track, col in ((self.truth_track, (60, 220, 60)), (self.est_track, (0, 140, 255))):
            if len(track) > 1:
                cv2.polylines(ov, [np.array([self.px(x, y, 1.0) for x, y in track], np.int32)], False, col, 2,
                              cv2.LINE_AA)
        for sid, x, y, cell in self.survivors:
            p = self.px(x, y)
            cv2.drawMarker(ov, p, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 22, 3)
            cv2.putText(ov, f"#{sid} {cell}", (p[0] + 14, p[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.circle(ov, self.px(tx, ty, tz), 9, (60, 220, 60), -1, cv2.LINE_AA)
        if self.est_pose:
            cv2.circle(ov, self.px(*self.est_pose, tz), 6, (0, 140, 255), -1, cv2.LINE_AA)
        sp = self.px(*self.start)
        cv2.rectangle(ov, (sp[0] - 18, sp[1] - 18), (sp[0] + 18, sp[1] + 18), (255, 255, 255), 2)
        legend = [("true track", (60, 220, 60)), ("drone's own estimate", (0, 140, 255)),
                  ("planned path", (255, 220, 0)), ("survivor reported", (0, 0, 255)),
                  ("mannequin (green = found)", (170, 170, 170))]
        for i, (t, c) in enumerate(legend):
            cv2.putText(ov, t, (14, 1080 - 18 - 24 * (len(legend) - 1 - i)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2,
                        cv2.LINE_AA)
        canvas[:, :1080] = ov
        if self.img["cam"] is not None:
            cam = to_bgr(self.img["cam"]).copy()
            if time.monotonic() - self.det_t < 1.0:
                for lab, sc, x0, y0, x1, y1 in self.dets:
                    c = COL.get(lab, (255, 255, 255))
                    cv2.rectangle(cam, (int(x0), int(y0)), (int(x1), int(y1)), c, 3)
                    cv2.putText(cam, f"{lab} {sc:.2f}", (int(x0), max(20, int(y0) - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                                0.9, c, 2)
            canvas[0:472, 1080:1920] = cv2.resize(cam, (840, 472))
            cv2.putText(canvas, "survivor camera (30 deg down) + YOLO", (1092, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2)
        if self.img["chase"] is not None:
            ch = cv2.resize(to_bgr(self.img["chase"]), (840, 630))[79:551]
            canvas[476:948, 1080:1920] = ch
            cv2.putText(canvas, "chase camera", (1092, 504), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        st = self.status
        now = self.get_clock().now().nanoseconds * 1e-9
        el = (now - self.t_air0) if self.t_air0 is not None and self.t_air1 is None else \
            ((self.t_air1 - self.t_air0) if self.t_air1 else 0.0)
        l1 = f"t {el / 60:4.1f} min   {st.state if st else '-'}   survivors {len(found)}/{len(self.T['survivors'])}"
        l2 = (f"mapped {st.explored_area_m2:.0f} m2   " if st else "") + \
             (f"own-estimate error {self.loc_err[-1] * 100:.0f} cm" if self.loc_err else "") + \
             (f"   flow only {self.flow_err[-1]:.2f} m" if self.flow_err else "")
        cv2.putText(canvas, l1, (1092, 995), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(canvas, l2, (1092, 1040), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 2)
        cv2.putText(canvas, "NIDAR AirMouse - Gazebo + PX4 SITL", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2)
        if self.writer is None:
            self.raw = os.path.join(self.out, "nidar_gazebo_raw.mp4")
            self.writer = cv2.VideoWriter(self.raw, cv2.VideoWriter_fourcc(*"mp4v"), 10, (1920, 1080))
        self.writer.write(canvas)
        self.frames += 1
        if self.frames % 20 == 0:
            cv2.imwrite(os.path.join(self.out, "last_frame.jpg"), canvas)

    def match(self):
        found = {}
        for sid, x, y, _ in self.survivors:
            best = min(self.T["survivors"], key=lambda s: math.dist((s["x"], s["y"]), (x, y)))
            d = math.dist((best["x"], best["y"]), (x, y))
            if d < 1.0 and (best["id"] not in found or d < found[best["id"]]):
                found[best["id"]] = d
        return found

    def finish(self):
        if self.writer is not None:
            self.writer.release()
            final = os.path.join(self.out, "nidar_gazebo.mp4")
            if shutil.which("ffmpeg"):
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", self.raw, "-c:v", "libx264", "-pix_fmt",
                                "yuv420p", "-crf", "23", final])
                if os.path.exists(final):
                    os.remove(self.raw)
            else:
                os.replace(self.raw, final)
        found = self.match()
        fl = (self.t_air1 or self.get_clock().now().nanoseconds * 1e-9) - (self.t_air0 or 0)
        lines = [f"RESULT flight {fl:.0f} s ({fl / 60:.1f} min) simulated time, final state "
                 f"{self.status.state if self.status else '?'}",
                 f"RESULT survivors found {len(found)}/{len(self.T['survivors'])}: " + ", ".join(
                     f"#{k} ({next(s['pose'] for s in self.T['survivors'] if s['id'] == k)}) {v * 100:.0f} cm"
                     for k, v in sorted(found.items())),
                 f"RESULT reported survivors {len(self.survivors)} (false = {len(self.survivors) - len(found)})"]
        if self.loc_err:
            e = np.array(self.loc_err)
            lines.append(f"RESULT own position estimate vs truth: mean {e.mean() * 100:.1f} cm, 95% "
                         f"{np.percentile(e, 95) * 100:.1f} cm, max {e.max() * 100:.1f} cm")
        if self.flow_err:
            lines.append(f"RESULT PX4 flow-only position vs truth: max {max(self.flow_err):.2f} m")
        if self.truth_pose:
            lines.append(f"RESULT landed {math.dist(self.truth_pose[:2], self.start):.2f} m from the take-off point; "
                         f"closest prop tip to a wall {self.min_clear * 100:.1f} cm"
                         + (" at ({:.2f}, {:.2f}) heading {:.0f} deg, {} t={:.0f} s".format(*self.min_clear_at)
                            if self.min_clear_at else ""))
        if self.slam_map is not None:                   # drone's map vs the arena it flew in
            i = self.slam_map.info
            np.savez_compressed(os.path.join(self.out, "slam_map.npz"),
                                grid=np.asarray(self.slam_map.data, np.int8).reshape(i.height, i.width),
                                res=i.resolution, ox=i.origin.position.x, oy=i.origin.position.y)
            np.save(os.path.join(self.out, "truth_track.npy"), np.asarray(self.truth_track))
            try:
                sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
                from compare_map import compare
                lines += compare(self.out, self.T, self.truth_track)
            except Exception as e:                       # never lose the other results
                lines.append(f"RESULT map comparison failed: {e!r}")
        for ln in lines:
            print(ln, flush=True)
        open(os.path.join(self.out, "result.txt"), "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--truth", required=True)
    args, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = Recorder(args.out, json.load(open(args.truth)))
    stop = []
    signal.signal(signal.SIGINT, lambda *a: stop.append(1))
    signal.signal(signal.SIGTERM, lambda *a: stop.append(1))
    while rclpy.ok() and not stop:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.finish()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
