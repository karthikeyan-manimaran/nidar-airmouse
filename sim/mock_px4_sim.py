#!/usr/bin/env python3
"""Closed-loop WORST-CASE simulator for explore_node (no Gazebo: the exact topics MAVROS / the lidar /
slam_toolbox / YOLO+localizer would produce).  See sim/run_sim.sh.

World (1 cm truth grid):
  arena:  sim/arena.py - e.g. 15 x 15 m, 42 rooms of 2 x 2 m, 1 m corridors and doors, walls 1 cm
  maze:   random maze of 1.0 m corridors + 2 x 2 m rooms (the earlier test)
  survivors in rooms: half UPRIGHT (head/shoulders in the lidar plane -> 0.2 m lidar circle), half lying
  flat (camera only); clutter boxes 0.4 x 0.4 m (lidar sees them, they are no survivors)
Lidar:  1600 beams, raycast on the truth, 6 m, +-5 mm noise, landing legs at 0.25 m
SLAM:   0.05 m hit/miss map (occupied if hits > 25 % of visits: thin walls erode like in karto);
        map->odom like slam_toolbox: only updated after 0.5 m / 0.5 rad of motion, +-2 cm / 0.6 deg noise
PX4:    OFFBOARD position setpoints, first-order tracking, ~3 cm gusts.  Its position comes from OPTICAL
        FLOW (--drift realistic): 4 % flow scale error, random-walk velocity bias (<= 4 cm/s) and a
        heading error of the whole estimate wandering up to ~5 deg -> metres of drift over a flight.
        --drift simple: the old linear 0.45 m drift.  --drift none.
VO:     /nidar/vo/velocity = true body velocity + 3 cm/s + 4 % noise at 15 Hz, with 1-2 s dropouts
        (stereo visual odometry of the IMX219; --no-vo to switch off)
Scores: + localisation error of the node's fused pose (/nidar/pose_map) against the truth.
Camera: IMX219-83 left camera, 70 deg, sees a survivor (line of sight) at 1.0 .. 3.0 m; after 5 frames
        the "YOLO + localizer" publishes it on /nidar/survivors with ~8 cm position error
Scores: prop-tip clearance to the TRUE walls every step, map coverage, rooms looked into by the camera
        (>= 80 % of the room floor in view once), survivors found, landing error.

    python3 sim/mock_px4_sim.py arena [--size 15] [--seed 3] [--survivors 6] [--clutter 4] [--wall-cm 1]
    python3 sim/mock_px4_sim.py maze  [--n 5] [--rooms 2] [--seed 14] [--survivors 4] [--wall-cm 1]
    env REC=/path/rec.pkl  -> recording for sim/render_video.py
"""
import argparse
import math
import os
import pickle
import sys
import time

import cv2
import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import Point, Pose, PoseArray, PoseStamped, TransformStamped, TwistWithCovarianceStamped
from mavros_msgs.msg import EstimatorStatus, PositionTarget, State
from mavros_msgs.srv import SetMode
from nav_msgs.msg import OccupancyGrid, Path
from nidar_msgs.msg import MissionStatus, Survivor, SurvivorArray
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from rclpy.qos import qos_profile_sensor_data as Q
from sensor_msgs.msg import LaserScan
from visualization_msgs.msg import MarkerArray

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arena import make_arena  # noqa: E402

QOS_LATCHED = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE,
                         durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
ap = argparse.ArgumentParser()
ap.add_argument("world", choices=["arena", "maze"])
ap.add_argument("--size", type=float, default=15.0)
ap.add_argument("--n", type=int, default=5)
ap.add_argument("--rooms", type=int, default=2)
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--survivors", type=int, default=6)
ap.add_argument("--clutter", type=int, default=4)
ap.add_argument("--wall-cm", type=int, default=1)
ap.add_argument("--max-time", type=float, default=1900.0)
ap.add_argument("--drift", choices=["realistic", "simple", "none"], default="realistic")
ap.add_argument("--no-vo", action="store_true")
ap.add_argument("--p-det", type=float, default=0.5,
                help="YOLO (10 Hz) per-frame chance to detect a survivor in view (partial views of mannequins)")
ap.add_argument("--slam-tf", choices=["sparse", "perfect", "off"], default="sparse")
ap.add_argument("--cam-pitch", type=float, default=30.0, help="camera tilt down (deg); VFOV 50")
A = ap.parse_args()
REC = os.environ.get("REC")
T, MR, TIP = 0.01, 0.05, 0.377
W_CM = A.wall_cm
ROOMS = []


def make_maze(N, n_rooms, seed):
    P = 100 + W_CM
    rng = np.random.default_rng(seed)
    S = N * P + W_CM
    g = np.ones((S, S), bool)
    for j in range(N):
        for i in range(N):
            g[j * P + W_CM:(j + 1) * P, i * P + W_CM:(i + 1) * P] = False
    seen, stack = {(0, 0)}, [(0, 0)]
    while stack:
        i, j = stack[-1]
        nb = [(i + a, j + b) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))
              if 0 <= i + a < N and 0 <= j + b < N and (i + a, j + b) not in seen]
        if not nb:
            stack.pop()
            continue
        k, l = nb[rng.integers(len(nb))]
        if i != k:
            x0 = max(i, k) * P
            g[j * P + W_CM:(j + 1) * P, x0:x0 + W_CM] = False
        else:
            y0 = max(j, l) * P
            g[y0:y0 + W_CM, i * P + W_CM:(i + 1) * P] = False
        seen.add((k, l))
        stack.append((k, l))
    for _ in range(n_rooms):
        i, j = rng.integers(0, N - 1, 2)
        g[j * P + W_CM:(j + 2) * P, i * P + W_CM:(i + 2) * P] = False
    return g, ((W_CM + 50) * T, (W_CM + 50) * T)


if A.world == "arena":
    OCC, ROOMS, START, INFO = make_arena(A.size, wall=W_CM / 100.0, seed=A.seed)
    WORLD = (f"{A.size:g} x {A.size:g} m arena, {INFO['n_rooms']} rooms 2 x 2 m, 1 m corridors, "
             f"walls {W_CM} cm")
else:
    OCC, START = make_maze(A.n, A.rooms, A.seed)
    INFO = {}
    WORLD = f"{A.n} x {A.n} maze, 1.0 m corridors, walls {W_CM} cm"
S = OCC.shape[0]
_r = np.random.default_rng(A.seed + 100)

# survivors (half upright) and clutter, inside rooms
SURV, UPRIGHT, CLUTTER = [], [], []
if ROOMS:
    order = _r.permutation(len(ROOMS))
    k = 0
    for i in range(A.survivors):
        rm = ROOMS[order[k]]; k += 1
        up = i < A.survivors // 2
        m = 0.75 if up else 0.35
        SURV.append((float(_r.uniform(rm.x0 + m, rm.x1 - m)), float(_r.uniform(rm.y0 + m, rm.y1 - m))))
        UPRIGHT.append(up)
    for i in range(A.clutter):
        rm = ROOMS[order[k]]; k += 1
        CLUTTER.append((float(_r.uniform(rm.x0 + 0.6, rm.x1 - 0.6)), float(_r.uniform(rm.y0 + 0.6, rm.y1 - 0.6))))
    for cx, cy in CLUTTER:                     # boxes are real obstacles
        OCC[int((cy - 0.2) / T):int((cy + 0.2) / T), int((cx - 0.2) / T):int((cx + 0.2) / T)] = True
SURF = cv2.distanceTransform((~OCC).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * T - T / 2
if not ROOMS:
    n_up = A.survivors // 2
    for i in range(A.survivors):
        free = np.argwhere(SURF > (0.70 if i < n_up else 0.25))
        for _ in range(5000):
            yy, xx = free[_r.integers(len(free))] * T
            if math.dist((xx, yy), START) > 1.5 and all(math.dist((xx, yy), q) > 1.0 for q in SURV):
                SURV.append((float(xx), float(yy))); UPRIGHT.append(i < n_up); break
OCC_L = OCC.copy()                             # what the lidar hits: walls + boxes + upright survivors
for (sx, sy), up in zip(SURV, UPRIGHT):
    if up:
        r0 = int(0.2 / T)
        yy, xx = np.mgrid[-r0:r0 + 1, -r0:r0 + 1]
        disk = xx ** 2 + yy ** 2 <= r0 ** 2
        cy, cx = int(sy / T), int(sx / T)
        OCC_L[cy - r0:cy + r0 + 1, cx - r0:cx + r0 + 1] |= disk
MS = int(math.ceil(S * T / MR)) + 2
LEGS = [math.radians(a) for a in (40, 140, -140, -40)]
CAM_HALF = math.radians(35.0)
# nearest floor point in the image: camera 1.2 m above the floor (1.0 m flight + 0.2), lower image edge
# at tilt + VFOV/2 below the horizon (IMX219-83: VFOV 50)
CAM_MIN, CAM_MAX = 1.2 / math.tan(math.radians(A.cam_pitch + 25.0)), 3.0
CR = 0.10                                      # room-coverage grid (m)
NC = int(math.ceil(S * T / CR))


class Sim(Node):
    def __init__(self):
        super().__init__("mock_px4_sim")
        self.mode, self.armed, self.t_land = "POSCTL", False, None
        self.tx, self.ty, self.z, self.yaw = START[0], START[1], 0.0, math.pi / 2
        self.drift, self.gust = (0.0, 0.0), np.zeros(2)
        # PX4's optical-flow estimate ("odom"): its own position + heading, drifting away from the truth
        self.ox, self.oy, self.psi = self.tx, self.ty, 0.0
        self.fscale, self.fbias = 1.04, np.zeros(2)
        self.slam_T, self.slam_at = (0.0, 0.0, 0.0), None              # held map->odom (slam_toolbox)
        self.vo_acc, self.vo_gap, self.vo_next = np.zeros(2), 0.0, 0.0
        self.est, self.loc_err, self.raw_err, self.psi_max = None, [], [], 0.0
        self.sp = None
        self.t0 = time.time()
        self.t_off, self.ev = None, []
        self.hits = np.zeros((MS, MS), np.int32)
        self.miss = np.zeros((MS, MS), np.int32)
        self.min_tip, self.path_len, self.k = 9.0, 0.0, 0
        self.surv_frames = [0] * len(SURV)
        self.surv_dets = [[] for _ in SURV]          # detection times (localizer: 3 frames within 15 s)
        self.cam_seen = np.zeros((NC, NC), bool)
        self.rng = np.random.default_rng(A.seed)
        self.create_subscription(PositionTarget, "/mavros/setpoint_raw/local", lambda m: setattr(self, "sp", m), 10)
        self.create_service(SetMode, "/mavros/set_mode", self.set_mode)
        self.st = self.create_publisher(State, "/mavros/state", Q)
        self.ps = self.create_publisher(PoseStamped, "/mavros/local_position/pose", Q)
        self.es = self.create_publisher(EstimatorStatus, "/mavros/estimator_status", Q)
        self.sc = self.create_publisher(LaserScan, "/scan", Q)
        self.mp = self.create_publisher(OccupancyGrid, "/map", QOS_LATCHED)
        self.sv_pub = self.create_publisher(SurvivorArray, "/nidar/survivors", QOS_LATCHED)
        self.cand_pub = self.create_publisher(PoseArray, "/nidar/survivor_candidates", 10)
        self.tfb = tf2_ros.TransformBroadcaster(self)
        self.vo_pub = self.create_publisher(TwistWithCovarianceStamped, "/nidar/vo/velocity", Q)
        self.create_subscription(PoseStamped, "/nidar/pose_map", self.on_est, 10)
        self.rec, self.path, self.status, self.scan_pts, self.contacts = [], [], ("", ""), None, []
        self.reported, self.order, self.grid, self.grid_k = {}, [], None, -1
        self.create_subscription(Path, "/nidar/nav/path",
                                 lambda m: setattr(self, "path", [(p.pose.position.x, p.pose.position.y) for p in m.poses]), 10)
        self.create_subscription(MissionStatus, "/nidar/mission_status",
                                 lambda m: setattr(self, "status", (m.state, m.detail)), 10)
        self.create_subscription(MarkerArray, "/nidar/lidar_contacts", lambda m: setattr(
            self, "contacts", [(k.pose.position.x, k.pose.position.y, k.ns, k.text) for k in m.markers]), 10)
        self.create_timer(0.05, self.tick)
        print(f"world: {WORLD}; start {START}; survivors {len(SURV)} (upright {sum(UPRIGHT)}), clutter {len(CLUTTER)}",
              flush=True)

    def on_est(self, m):
        self.est = (m.pose.position.x, m.pose.position.y)

    def true_T(self):
        """map->odom that maps PX4's (odom) pose exactly onto the truth: map = R(a) odom + t."""
        a = -self.psi
        c, s_ = math.cos(a), math.sin(a)
        return self.tx - (c * self.ox - s_ * self.oy), self.ty - (s_ * self.ox + c * self.oy), a

    def set_mode(self, req, res):
        self.mode = req.custom_mode
        self.ev.append((round(time.time() - self.t0, 1), req.custom_mode))
        res.mode_sent = True
        return res

    def publish_survivors(self):
        arr = SurvivorArray()
        arr.header.frame_id, arr.header.stamp = "map", self.get_clock().now().to_msg()
        for n_, i in enumerate(self.order, 1):
            x, y = self.reported[i]
            s_ = Survivor()
            s_.id, s_.position = n_, Point(x=float(x), y=float(y), z=0.0)
            s_.grid_cell = self.room_of(*SURV[i]) or "?"
            s_.hits, s_.confidence, s_.confirmed = 5, 0.7, True
            arr.survivors.append(s_)
        self.sv_pub.publish(arr)

    @staticmethod
    def room_of(x, y):
        for r in ROOMS:
            if r.x0 <= x < r.x1 and r.y0 <= y < r.y1:
                return r.label
        return ""

    def scan(self):
        n = 1600
        ang = np.linspace(-math.pi, math.pi, n, endpoint=False)
        world = ang + math.pi + self.yaw                              # lidar_yaw = pi
        d = np.arange(0.05, 6.0, 0.005)
        X = self.tx + np.cos(world)[:, None] * d
        Y = self.ty + np.sin(world)[:, None] * d
        ix = np.clip((X / T).astype(np.int32), 0, S - 1)
        iy = np.clip((Y / T).astype(np.int32), 0, S - 1)
        hit = OCC_L[iy, ix]
        anyhit = hit.any(axis=1)
        first = np.where(anyhit, hit.argmax(axis=1), d.size - 1)
        r = np.where(anyhit, d[first] + self.rng.normal(0, 0.005, n), np.inf)
        body = np.mod(ang + 2 * math.pi, 2 * math.pi) - math.pi
        for lg in LEGS:
            m = np.abs(np.mod(body - lg + math.pi, 2 * math.pi) - math.pi) < math.radians(1.5)
            r[m] = np.minimum(r[m], 0.25)
        rr = np.where(anyhit, d[first], 6.0)
        steps = np.arange(0.05, 6.0, MR / 2)
        Xm = self.tx + np.cos(world)[:, None] * steps
        Ym = self.ty + np.sin(world)[:, None] * steps
        before = steps[None, :] < (rr[:, None] - 0.03)
        ci = (Xm[before] / MR).astype(np.int32)
        cj = (Ym[before] / MR).astype(np.int32)
        ok = (ci >= 0) & (ci < MS) & (cj >= 0) & (cj < MS)
        np.add.at(self.miss, (cj[ok], ci[ok]), 1)
        hx = ((self.tx + np.cos(world[anyhit]) * rr[anyhit]) / MR).astype(np.int32)
        hy = ((self.ty + np.sin(world[anyhit]) * rr[anyhit]) / MR).astype(np.int32)
        np.add.at(self.hits, (hy, hx), 1)
        return ang, r

    def camera(self):
        """What the camera sees (truth): survivors (frames in view) + floor coverage for the room score."""
        for i, (sx, sy) in enumerate(SURV):
            d = math.dist((sx, sy), (self.tx, self.ty))
            b = math.atan2(sy - self.ty, sx - self.tx) - self.yaw
            if CAM_MIN < d < CAM_MAX and abs(math.atan2(math.sin(b), math.cos(b))) < CAM_HALF:
                f = np.linspace(0, 1, int(d / 0.005))
                if not OCC[((self.ty + (sy - self.ty) * f) / T).astype(int),
                           ((self.tx + (sx - self.tx) * f) / T).astype(int)].any():
                    self.surv_frames[i] += 1
                    # YOLO at 10 Hz sees (part of) it with chance p_det; the localizer confirms after 3
                    # detections within 15 s and publishes a candidate before that
                    if self.k % 2 == 0 and i not in self.reported and self.rng.random() < A.p_det:
                        now = time.time()
                        self.surv_dets[i] = [t for t in self.surv_dets[i] if now - t < 15.0] + [now]
                        e = self.rng.normal(0, 0.08, 2)
                        if len(self.surv_dets[i]) >= 3:
                            self.reported[i] = (sx + e[0], sy + e[1])
                            self.order.append(i)
                            self.publish_survivors()
                        else:
                            pa = PoseArray()
                            pa.header.frame_id, pa.header.stamp = "map", self.get_clock().now().to_msg()
                            ps = Pose()
                            ps.position.x, ps.position.y = float(sx + e[0]), float(sy + e[1])
                            pa.poses.append(ps)
                            self.cand_pub.publish(pa)
        if self.k % 10 == 0:                                                   # floor coverage, 2 Hz
            a = self.yaw + np.linspace(-CAM_HALF, CAM_HALF, 71)
            d = np.arange(0.05, CAM_MAX, 0.02)
            X = self.tx + np.cos(a)[:, None] * d
            Y = self.ty + np.sin(a)[:, None] * d
            ix = np.clip((X / T).astype(np.int32), 0, S - 1)
            iy = np.clip((Y / T).astype(np.int32), 0, S - 1)
            blocked = np.maximum.accumulate(OCC[iy, ix], axis=1)
            vis = ~blocked & (d[None, :] >= CAM_MIN)
            self.cam_seen[(Y[vis] / CR).astype(int).clip(0, NC - 1), (X[vis] / CR).astype(int).clip(0, NC - 1)] = True

    def rooms_seen(self, frac=0.8):
        out = []
        for r in ROOMS:
            a, b = int((r.y0 + 0.15) / CR), int((r.y1 - 0.15) / CR)
            c, d = int((r.x0 + 0.15) / CR), int((r.x1 - 0.15) / CR)
            out.append(float(self.cam_seen[a:b, c:d].mean()) >= frac)
        return out

    def tick(self):
        t = time.time() - self.t0
        self.k += 1
        if 8.0 < t < 8.1 and self.mode == "POSCTL":
            self.mode, self.armed, self.t_off = "OFFBOARD", True, t
            self.ev.append((8.0, "armed + OFFBOARD (pilot)"))
        dtk = 0.05
        flying = self.t_off is not None and self.z > 0.05
        if A.drift == "simple" and self.t_off is not None:
            dt_ = t - self.t_off
            dx, dy = 0.012 * dt_, -0.008 * dt_
            m = math.hypot(dx, dy)
            if m > 0.45:
                dx, dy = dx * 0.45 / m, dy * 0.45 / m
            self.drift = (dx, dy)
        if A.drift == "realistic" and flying:                          # flow bias / heading error wander
            self.fbias = np.clip(self.fbias + self.rng.normal(0, 0.003, 2) * math.sqrt(dtk), -0.04, 0.04)
            self.psi = float(np.clip(self.psi + 0.0015 * math.sin(2 * math.pi * (t - self.t_off) / 240.0) * dtk
                                     + self.rng.normal(0, 0.002) * math.sqrt(dtk), -0.09, 0.09))
        if self.mode == "OFFBOARD" and self.sp is not None:
            self.gust = 0.9 * self.gust + self.rng.normal(0, 0.004, 2)
            if A.drift == "realistic":
                # PX4 drives ITS estimate (odom) to the setpoint; the truth moves by what the flow really saw
                vx = 0.10 * (self.sp.position.x - self.ox) + self.gust[0] * 0.3
                vy = 0.10 * (self.sp.position.y - self.oy) + self.gust[1] * 0.3
                d = np.array([vx, vy]) - (self.fbias * dtk if flying else 0.0)
                c, s_ = math.cos(-self.psi), math.sin(-self.psi)
                sc = self.fscale if flying else 1.0
                dtx, dty = (c * d[0] - s_ * d[1]) / sc, (s_ * d[0] + c * d[1]) / sc
                self.ox, self.oy = self.ox + vx, self.oy + vy
                ntx, nty = self.tx + dtx, self.ty + dty
            else:
                ox, oy = self.tx + self.drift[0], self.ty + self.drift[1]
                nx = ox + 0.10 * (self.sp.position.x - ox) + self.gust[0] * 0.3
                ny = oy + 0.10 * (self.sp.position.y - oy) + self.gust[1] * 0.3
                ntx, nty = nx - self.drift[0], ny - self.drift[1]
            self.vo_acc += (ntx - self.tx, nty - self.ty)
            self.path_len += math.hypot(ntx - self.tx, nty - self.ty)
            self.tx, self.ty = ntx, nty
            self.z += 0.10 * (self.sp.position.z - self.z)
            yo = self.yaw + self.psi                                   # PX4 controls ITS heading
            yo += 0.12 * math.atan2(math.sin(self.sp.yaw - yo), math.cos(self.sp.yaw - yo))
            self.yaw = yo - self.psi
        if self.mode == "AUTO.LAND":
            self.z = max(0.0, self.z - 0.03)
            if self.z <= 0.01:
                if self.armed:
                    self.t_land = t
                self.armed = False
        tip = float(SURF[int(self.ty / T), int(self.tx / T)]) - TIP
        if self.z > 0.5 and self.k % 2 == 0:
            self.camera()
        if self.z > 0.2:
            self.min_tip = min(self.min_tip, tip)
        if A.drift == "realistic":
            ox, oy, oyaw = self.ox, self.oy, self.yaw + self.psi
            self.drift = (ox - self.tx, oy - self.ty)
        else:
            ox, oy, oyaw = self.tx + self.drift[0], self.ty + self.drift[1], self.yaw
            self.ox, self.oy = ox, oy
        self.psi_max = max(self.psi_max, abs(self.psi))
        stamp = self.get_clock().now().to_msg()
        if self.z > 0.5 and self.est is not None and self.k % 4 == 0:      # localisation error, 5 Hz
            self.loc_err.append(math.dist(self.est, (self.tx, self.ty)))
            self.raw_err.append(math.hypot(*self.drift))
        s = State()
        s.connected, s.armed, s.mode = True, self.armed, self.mode
        self.st.publish(s)
        p = PoseStamped()
        p.header.stamp = stamp
        p.pose.position.x, p.pose.position.y, p.pose.position.z = ox, oy, self.z
        p.pose.orientation.z, p.pose.orientation.w = math.sin(oyaw / 2), math.cos(oyaw / 2)
        self.ps.publish(p)
        e = EstimatorStatus()
        e.pos_horiz_rel_status_flag = e.velocity_horiz_status_flag = True
        self.es.publish(e)
        Tt = self.true_T()
        if A.slam_tf == "perfect" or self.slam_at is None:
            self.slam_T, self.slam_at = Tt, (self.tx, self.ty, self.yaw)
        elif A.slam_tf == "sparse":                 # slam_toolbox: a new correction after 0.5 m / 0.5 rad
            if (math.dist(self.slam_at[:2], (self.tx, self.ty)) > 0.5
                    or abs(math.atan2(math.sin(self.yaw - self.slam_at[2]), math.cos(self.yaw - self.slam_at[2]))) > 0.5):
                e = self.rng.normal(0, 0.02, 2)
                self.slam_T = (Tt[0] + e[0], Tt[1] + e[1], Tt[2] + self.rng.normal(0, 0.01))
                self.slam_at = (self.tx, self.ty, self.yaw)
        if A.slam_tf != "off" or self.k < 5:
            m = TransformStamped()
            m.header.stamp = stamp
            m.header.frame_id, m.child_frame_id = "map", "odom"
            m.transform.translation.x, m.transform.translation.y = self.slam_T[0], self.slam_T[1]
            m.transform.rotation.z, m.transform.rotation.w = math.sin(self.slam_T[2] / 2), math.cos(self.slam_T[2] / 2)
            self.tfb.sendTransform(m)
        if not A.no_vo and self.k % 3 == 0:          # stereo VO, ~15 Hz (here 6.7 Hz ticks of 3)
            dtv = 0.15
            v = self.vo_acc / dtv
            self.vo_acc = np.zeros(2)
            if t > self.vo_next and self.rng.random() < 0.10 * dtv:       # ~10 % of seconds start a gap
                self.vo_gap = t + self.rng.uniform(1.0, 2.0)
            if t > self.vo_gap and self.z > 0.3:
                c, s_ = math.cos(self.yaw), math.sin(self.yaw)
                vb = np.array([c * v[0] + s_ * v[1], -s_ * v[0] + c * v[1]])
                sig = 0.03 + 0.04 * float(np.hypot(*vb))
                vb = vb + self.rng.normal(0, sig, 2)
                mv = TwistWithCovarianceStamped()
                mv.header.stamp, mv.header.frame_id = stamp, "base_link"
                mv.twist.twist.linear.x, mv.twist.twist.linear.y = float(vb[0]), float(vb[1])
                cov = [0.0] * 36
                cov[0] = cov[7] = cov[14] = sig * sig
                mv.twist.covariance = cov
                self.vo_pub.publish(mv)
        if self.k % 2 == 0:
            ang, r = self.scan()
            sc = LaserScan()
            sc.header.stamp, sc.header.frame_id = stamp, "laser"
            sc.angle_min, sc.angle_increment, sc.angle_max = -math.pi, 2 * math.pi / ang.size, math.pi
            sc.range_min, sc.range_max = 0.15, 40.0
            sc.ranges = [float(v) for v in r]
            self.sc.publish(sc)
            ok = np.isfinite(r) & (r > 0.3)
            wa = ang[ok][::4] + math.pi + self.yaw
            self.scan_pts = np.stack([self.tx + r[ok][::4] * np.cos(wa), self.ty + r[ok][::4] * np.sin(wa)], 1).astype(np.float32)
        if self.k % 16 == 0:
            tot = self.hits + self.miss
            grid = np.full((MS, MS), -1, np.int8)
            grid[tot > 0] = 0
            grid[(tot > 0) & (self.hits > 0.25 * tot)] = 100
            g = OccupancyGrid()
            g.header.stamp, g.header.frame_id = stamp, "map"
            g.info.resolution, g.info.width, g.info.height = MR, MS, MS
            g.info.origin.orientation.w = 1.0
            g.data = grid.ravel().tolist()
            self.mp.publish(g)
            self.grid = grid
            self.grid_k += 1
        if REC and self.k % 5 == 0:
            self.rec.append(dict(t=t, x=self.tx, y=self.ty, z=self.z, yaw=self.yaw, tip=tip, mode=self.mode,
                                 path=list(self.path), status=self.status, scan=self.scan_pts,
                                 seen=[c >= 5 for c in self.surv_frames], drift=self.drift,
                                 loc_err=self.loc_err[-1] if self.loc_err else None,
                                 grid=self.grid if self.k % 40 == 0 else None,        # map every 2 s
                                 contacts=list(self.contacts),
                                 reported=[(n_ + 1, self.reported[i]) for n_, i in enumerate(self.order)],
                                 rooms=self.rooms_seen() if (ROOMS and self.k % 40 == 0) else None))
        if t > A.max_time or (not self.armed and t > 10):
            self.finish(t)

    def finish(self, t):
        if REC:
            pickle.dump(dict(rec=self.rec, occ=OCC, T=T, MR=MR, surv=SURV, upright=UPRIGHT, clutter=CLUTTER,
                             start=START, W=W_CM, world=WORLD,
                             rooms=[(r.label, r.x0, r.y0, r.x1, r.y1) for r in ROOMS]), open(REC, "wb"))
        lab = cv2.connectedComponents((~OCC).astype(np.uint8), connectivity=4)[1]
        comp = lab == lab[int(START[1] / T), int(START[0] / T)]
        compm = cv2.resize(comp.astype(np.uint8), (MS - 2, MS - 2), interpolation=cv2.INTER_NEAREST) > 0
        g = (self.grid if self.grid is not None else np.full((MS, MS), -1))[:MS - 2, :MS - 2]
        frac = ((g >= 0) & compm).sum() / max(1, compm.sum())
        rs = self.rooms_seen()
        err = [math.dist(self.reported[i], SURV[i]) for i in self.order]
        print("events:", self.ev)
        if self.t_off is not None:
            ft = (self.t_land or t) - self.t_off
            print(f"FLIGHT TIME {ft:.0f} s ({ft / 60:.1f} min) take-off -> {'landed' if self.t_land else 'STILL FLYING'}")
        print(f"RESULT {WORLD}, seed {A.seed}: t={t:.0f}s mapped {frac:.1%}, flown {self.path_len:.1f} m, "
              f"landed {math.dist((self.tx, self.ty), START):.2f} m from take-off, "
              f"MIN PROP-TIP CLEARANCE {self.min_tip * 100:.1f} cm {'** CRASH **' if self.min_tip <= 0 else ''}")
        if self.loc_err:
            le, re_ = np.array(self.loc_err), np.array(self.raw_err)
            print(f"LOCALISATION (drift {A.drift}, VO {'off' if A.no_vo else 'on'}, SLAM TF {A.slam_tf}): "
                  f"PX4 flow estimate off by up to {re_.max():.2f} m, heading up to {math.degrees(self.psi_max):.1f} deg; "
                  f"FUSED map pose error mean {le.mean() * 100:.1f} cm, 95% {np.percentile(le, 95) * 100:.1f} cm, "
                  f"max {le.max() * 100:.1f} cm")
        if ROOMS:
            print(f"ROOMS looked into by the camera (>= 80 % of the floor): {sum(rs)}/{len(rs)}; not: "
                  f"{[r.label for r, ok in zip(ROOMS, rs) if not ok]}")
        print(f"SURVIVORS found: {len(self.order)}/{len(SURV)} "
              f"(upright = lidar-visible: {UPRIGHT}); in rooms {[self.room_of(*SURV[i]) for i in range(len(SURV))]}; "
              f"position error {', '.join(f'{e:.2f}' for e in err)} m")
        print(f"LIDAR CONTACTS: {[(c[3], c[2]) for c in self.contacts]} (clutter boxes: {len(CLUTTER)})", flush=True)
        raise SystemExit


rclpy.init()
node = Sim()
try:
    rclpy.spin(node)
except SystemExit:
    pass
