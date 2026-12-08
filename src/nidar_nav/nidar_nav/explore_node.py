#!/usr/bin/env python3
"""AUTONOMOUS EXPLORATION - no goal given: take off, find everything, come home, land on the pad.

Built for the NIDAR maze: partition walls 1 cm .. thick, corridors down to 1.0 m (X500 V2 prop tips
0.377 m from the centre -> 0.12 m each side), side rooms with survivors sitting / lying on the floor.

WHAT is explored (explorer.py), replanned every second in a background thread:
  * lidar frontiers: known-free space next to unknown space on the live SLAM map (0.05 m grid);
  * camera coverage: known-free space the camera has not looked at (a room the lidar mapped from its
    door is NOT done until the camera looked in) - viewpoint with line of sight, turn, hold look_hold s;
  * cheapest goal first; blocked / no progress / unobservable goals are retired;
  * nothing left inside the geofence (or explore_time / battery) -> RETURN home on the map.
HOW it flies:
  * paths keep >= r_hard (0.42 m) from walls and run on the corridor centre line (soft cost);
    obstacles = SLAM map + every lidar hit of the last 30 s (thin walls that SLAM erodes stay solid);
  * carrot LOCKED to the path, speed limited by bubble braking (same 0.42 m radius as the planner) and
    by how narrow it is; a small sideways safety-net push when a wall gets within 0.12 m of the 0.44 bubble;
  * PX4 OFFBOARD position setpoints on the optical-flow position; lidar SLAM (map->odom) removes the
    flow drift (rate-limited), the plan lives in the map frame;
  * self-mask learned on the ground (legs / cables), so walls stay visible down to 0.15 m in flight.
LANDING ON THE TAKE-OFF PAD (2 ft x 2 ft): RETURN on the map -> ALIGN over the take-off point until the
lidar/SLAM error < land_tol (5 cm) for land_hold s -> DESCEND in OFFBOARD holding that map point ->
AUTO.LAND for the last 0.2 m.

Pilot procedure (RC: CH6 up = Position, down = Offboard), via ~/nidar/scripts/explore.sh:
  1. wait for READY (MAVROS + flow + lidar + SLAM map),  2. arm in POSITION,  3. flip CH6 DOWN.
  Take over any time: CH6 UP -> the node stops commanding at once.
Automatic abort -> AUTO.LAND: flow invalid, lidar lost, map/SLAM lost, too high, outside geofence,
tracking error, heading not followed, time-out.  Log: ~/explore_<time>.csv
"""
import csv
import math
import os
import threading
import time

import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import PoseStamped, TransformStamped
from mavros_msgs.msg import EstimatorStatus, PositionTarget, State
from mavros_msgs.srv import CommandBool, SetMode
from nav_msgs.msg import OccupancyGrid, Path
from nidar_msgs.msg import MissionStatus
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import BatteryState, LaserScan, Range

from .explorer import ExploreParams, Explorer
from .footprint import Footprint
from .reactive import ReactiveParams, reactive_filter
from .ros_util import QOS_LATCHED, QOS_RELIABLE, yaw_from_quat

MASK_POS_YAW = 8 | 16 | 32 | 64 | 128 | 256 | 2048
STATE_NAME = {"PREFLIGHT": "IDLE", "CLIMB": "TAKEOFF", "EXPLORE": "EXPLORE", "RETURN": "RETURN",
              "ALIGN": "LAND", "DESCEND": "LAND", "LANDING": "LAND", "DONE": "DONE"}


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def T_apply(T, x, y):
    dx, dy, a = T
    return dx + math.cos(a) * x - math.sin(a) * y, dy + math.sin(a) * x + math.cos(a) * y


def T_inv(T, x, y):
    dx, dy, a = T
    x, y = x - dx, y - dy
    return math.cos(a) * x + math.sin(a) * y, -math.sin(a) * x + math.cos(a) * y


class Poly:
    """Polyline with arc-length access (map frame)."""
    def __init__(self, pts):
        self.p = np.asarray(pts, dtype=np.float64)
        seg = np.diff(self.p, axis=0)
        self.L = np.hypot(seg[:, 0], seg[:, 1])
        self.cum = np.concatenate([[0.0], np.cumsum(self.L)])
        self.total = float(self.cum[-1])

    def at(self, s):
        s = min(max(s, 0.0), self.total)
        i = min(int(np.searchsorted(self.cum, s, side="right")) - 1, len(self.L) - 1)
        t = (s - self.cum[i]) / self.L[i] if self.L[i] > 1e-9 else 0.0
        return tuple(self.p[i] + t * (self.p[i + 1] - self.p[i]))

    def heading(self, s0, s1):
        a, b = self.at(s0), self.at(s1)
        return math.atan2(b[1] - a[1], b[0] - a[0])

    def project(self, q, s_lo, s_hi):
        """Closest point to q on the part of the path between arc lengths s_lo..s_hi -> (s, distance)."""
        i0 = max(0, int(np.searchsorted(self.cum, max(s_lo, 0.0), side="right")) - 1)
        i1 = min(len(self.L), int(np.searchsorted(self.cum, s_hi, side="right")))
        a, b = self.p[i0:i1], self.p[i0 + 1:i1 + 1]
        if len(a) == 0:
            return self.total, math.dist(q, self.p[-1])
        ab = b - a
        L2 = np.maximum((ab ** 2).sum(1), 1e-12)
        t = np.clip(((np.asarray(q) - a) * ab).sum(1) / L2, 0.0, 1.0)
        c = a + ab * t[:, None]
        d = np.hypot(c[:, 0] - q[0], c[:, 1] - q[1])
        k = int(np.argmin(d))
        return float(self.cum[i0 + k] + t[k] * self.L[i0 + k]), float(d[k])


class Explore(Node):
    def __init__(self):
        super().__init__("nidar_explore")
        d = self.declare_parameter
        d("alt", 1.0)               # m above take-off
        d("speed", 0.30)            # m/s cruise
        d("climb_speed", 0.3)
        d("yaw_rate", 0.5)          # rad/s
        d("face_travel", True)      # turn the nose along the path (camera looks where it flies)
        d("turn_first", 35.0)       # deg: heading error above this -> turn in place before moving
        d("explore_time", 300.0)    # s of exploring, then return home
        d("timeout", 480.0)         # s whole flight -> land wherever it is
        d("geofence", 8.0)          # m radius around take-off that may be explored
        d("r_hard", 0.42)           # m, drone centre -> wall surface, HARD minimum for planning AND braking
                                    #    (prop tips 0.377 + 4 cm).  1.0 m corridors are passable; paths run
                                    #    on the centre line (soft cost), 0.5 m from both walls
        d("path_clear", 0.60)       # m, straightened segments keep this (or what the grid path had)
        d("narrow_speed", 0.35)     # speed factor when the nearest wall is ~at the bubble (1 m corridor)
        d("min_frontier", 8)        # cells (0.05 m) = 0.4 m of frontier
        d("replan_period", 1.0)     # s
        d("goal_timeout", 15.0)     # s without getting >= progress_min closer -> blacklist goal
        d("progress_min", 0.25)     # m
        d("done_confirm", 3)        # consecutive 'no frontier' plans before declaring done
        d("return_home", True)      # False: land where exploration ends
        d("land_tol", 0.05)         # m, precision landing: lidar/SLAM position error over the take-off point
        d("land_hold", 2.0)         # s  ... held this long before descending
        d("land_rate", 0.25)        # m/s descent in OFFBOARD (holding the map position)
        d("land_handover", 0.20)    # m above take-off height: AUTO.LAND for the last bit
        d("battery_return", 0.30)   # fraction left -> return (if PX4 reports a percentage)
        d("max_err", 0.6)
        d("max_alt", 1.6)
        d("max_yaw_err", 60.0)
        d("climb_timeout", 12.0)
        d("map_timeout", 10.0)      # s without a SLAM map update in flight -> hold; 3x -> land
        d("auto_arm", False)
        # camera coverage: every reachable free place must be SEEN by the camera (survivors on the floor)
        d("coverage", True)         # False: lidar frontiers only
        d("camera_fov_deg", 87.0)   # D455 colour HFOV
        d("camera_yaw", 0.0)        # rad, camera direction in the body frame (0 = nose)
        d("camera_range", 3.0)      # m, YOLO reliably finds a lying / sitting person this far
        d("camera_min", 0.5)        # m, nearer than this the camera does not see the floor
        d("look_hold", 1.5)         # s, at a camera goal: hold the view this long (YOLO frames)
        # obstacle avoidance (same as the square test)
        d("scan_topic", "/scan")
        d("lidar_yaw", math.pi)
        d("self_filter", 0.40)      # m, ONLY used if no self-mask could be learned on the ground
        d("self_mask_max", 0.45)    # m, on the ground: returns closer than this = the drone itself (legs,
                                    #    cables) -> those bearings are masked up to that range in flight;
                                    #    every other bearing keeps returns down to 0.15 m (a wall 2 cm
                                    #    from the props in a 1 m corridor must stay visible)
        d("obstacle_memory", 30.0)  # s, lidar hits kept (map frame) and added to every plan: a 1 cm
                                    #    wall / wall end that SLAM erodes away stays an obstacle
        d("r_swept", 0.44)
        d("stop_margin", 0.25)
        d("rep_dist", 0.12)         # m, safety-net push starts this close to the bubble (in a 1.0 m corridor
                                    #    both walls are 0.06 m from it - symmetric, no net push)
        d("rep_speed", 0.15)
        d("blocked_timeout", 8.0)   # s blocked -> give this goal up, take another frontier
        d("leash", 0.35)
        d("avoid_min_alt", 0.30)
        d("max_push", 0.20)         # m, repulsion may move the carrot this far off the planned path
        # SLAM drift correction
        d("drift_rate", 0.10)       # m/s the correction may move the plan
        d("drift_yaw_rate", 0.035)  # rad/s (2 deg/s)
        d("drift_jump", 0.50)       # m: sudden SLAM change larger than this is ignored ...
        d("drift_jump_accept", 3.0) # s ... unless SLAM keeps it this long (then follow it, rate-limited)
        g = lambda n: self.get_parameter(n).value
        self.g = g
        self.alt, self.v, self.vz, self.yaw_rate = g("alt"), g("speed"), g("climb_speed"), g("yaw_rate")
        self.face, self.turn_first = g("face_travel"), math.radians(g("turn_first"))
        self.explore_time, self.timeout, self.fence = g("explore_time"), g("timeout"), g("geofence")
        self.max_err, self.max_alt, self.max_yaw_err = g("max_err"), g("max_alt"), math.radians(g("max_yaw_err"))
        self.lidar_yaw, self.self_filter = g("lidar_yaw"), g("self_filter")
        self.leash, self.max_push, self.avoid_min_alt = g("leash"), g("max_push"), g("avoid_min_alt")
        self.rp = ReactiveParams(r_swept=g("r_swept"), stop_margin=g("stop_margin"),
                                 rep_dist=g("rep_dist"), rep_speed=g("rep_speed"))
        # braking uses the SAME hard radius as the planner (else it refuses paths the planner made);
        # the 0.44 m bubble (r_swept) drives the safety-net push
        self.rp_brake = ReactiveParams(r_swept=g("r_hard"), stop_margin=g("stop_margin"), rep_speed=0.0)
        self.rp_rep = ReactiveParams(r_swept=g("r_swept"), rep_dist=g("rep_dist"), rep_speed=g("rep_speed"))
        self.ex = Explorer(ExploreParams(r_hard=g("r_hard"), path_clear=g("path_clear"),
                                         min_frontier=int(g("min_frontier")), geofence=self.fence))
        self.fp = Footprint()

        # TF: PX4 position -> odom->base_link for SLAM; base_link->laser static
        self.tf_buf = tf2_ros.Buffer()
        self.tf_lis = tf2_ros.TransformListener(self.tf_buf, self, spin_thread=False)
        self.tf_pub = tf2_ros.TransformBroadcaster(self)
        st = TransformStamped()
        st.header.frame_id, st.child_frame_id = "base_link", "laser"
        st.transform.translation.z = 0.08
        st.transform.rotation.z, st.transform.rotation.w = math.sin(self.lidar_yaw / 2), math.cos(self.lidar_yaw / 2)
        st.header.stamp = self.get_clock().now().to_msg()
        self.static_pub = tf2_ros.StaticTransformBroadcaster(self)
        self.static_pub.sendTransform(st)

        self.state, self.pose, self.pose_t = State(), None, 0.0
        self.est, self.rng, self.rng_t, self.batt = None, None, 0.0, None
        self.pts, self.scan_t, self.near = None, 0.0, None
        self.mask_acc, self.mask_n, self.mask = np.zeros(180), 0, None   # self-mask (2 deg bins)
        self.mem, self.mem_t = [], 0.0                                  # obstacle memory [(t, pts_map)]
        self.poly, self.s, self.s_new = None, 0.0, False                # path being flown
        self.off = (0.0, 0.0)                                           # safety-net offset (PX4 frame)
        self.cov, self.cov_o, self.cov_t = None, (0.0, 0.0), 0.0        # camera coverage grid (map frame)
        self.cur_look, self.look = None, None                           # camera goal look-at / active look
        self.map, self.map_t = None, 0.0
        q = qos_profile_sensor_data
        self.create_subscription(State, "/mavros/state", lambda m: setattr(self, "state", m), q)
        self.create_subscription(PoseStamped, "/mavros/local_position/pose", self.on_pose, q)
        self.create_subscription(EstimatorStatus, "/mavros/estimator_status", lambda m: setattr(self, "est", m), q)
        self.create_subscription(Range, "/mavros/distance_sensor/rangefinder_pub", self.on_rng, q)
        self.create_subscription(BatteryState, "/mavros/battery", lambda m: setattr(self, "batt", m), q)
        self.create_subscription(LaserScan, g("scan_topic"), self.on_scan, q)
        map_qos = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE,
                             durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, "/map", self.on_map, map_qos)
        self.sp_pub = self.create_publisher(PositionTarget, "/mavros/setpoint_raw/local", 10)
        self.status_pub = self.create_publisher(MissionStatus, "/nidar/mission_status", QOS_RELIABLE)
        self.path_pub = self.create_publisher(Path, "/nidar/nav/path", QOS_RELIABLE)
        self.goal_pub = self.create_publisher(PoseStamped, "/nidar/nav/goal", QOS_RELIABLE)
        self.start_pub = self.create_publisher(PoseStamped, "/nidar/start_pose", QOS_LATCHED)
        self.mode_cli = self.create_client(SetMode, "/mavros/set_mode")
        self.arm_cli = self.create_client(CommandBool, "/mavros/cmd/arming")

        self.phase, self.t_phase, self.t0 = "PREFLIGHT", self.now(), None
        self.home = None              # PX4 frame (x, y, z, yaw) at OFFBOARD
        self.home_map = None          # take-off point in the map frame
        self.T = None                 # map->odom as applied (rate-limited copy of SLAM's)
        self.jump_since = None
        self.sp, self.yaw_sp, self.yaw_bad_since = None, None, None
        self.path, self.pi = [], 1    # current path (map frame) and index of the vertex we head for
        self.hold_map = None          # map-frame point to hold when there is no path
        self.min_clear, self.limited, self.blocked_since = float("inf"), False, None
        self.lock = threading.Lock()
        self.planning, self.plan_res, self.last_plan_t = False, None, 0.0
        self.done_count, self.nostart_since, self.goal_best, self.goal_t = 0, None, None, 0.0
        self.align_ok_t = None
        self.n_frontiers, self.explored, self.goals_done, self.goals_failed = 0, 0.0, 0, 0
        self.n_cam, self.unseen = 0, 0.0
        self.log_rows, self.last_check, self.last_status = [], 0.0, 0.0
        self.create_timer(0.05, self.tick)

    # ----------------------------------------------------------------- inputs
    @staticmethod
    def now():
        return time.monotonic()

    def on_pose(self, m):
        p = m.pose.position
        self.pose = (p.x, p.y, p.z, yaw_from_quat(m.pose.orientation))
        self.pose_t = self.now()
        t = TransformStamped()
        t.header.stamp = m.header.stamp
        t.header.frame_id, t.child_frame_id = "odom", "base_link"
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = p.x, p.y, p.z
        t.transform.rotation = m.pose.orientation
        self.tf_pub.sendTransform(t)

    def on_rng(self, m):
        self.rng, self.rng_t = m.range, self.now()

    def on_map(self, m):
        self.map, self.map_t = m, self.now()

    def on_scan(self, m: LaserScan):
        r = np.asarray(m.ranges, dtype=np.float64)
        a = m.angle_min + np.arange(r.size) * m.angle_increment + self.lidar_yaw
        ok = np.isfinite(r) & (r > max(0.15, m.range_min)) & (r < min(8.0, m.range_max))
        b = ((np.mod(a, 2 * math.pi)) / (2 * math.pi) * 180).astype(int) % 180
        if self.phase == "PREFLIGHT" and not self.state.armed:     # learn what the drone sees of itself
            near = ok & (r < self.g("self_mask_max"))
            np.maximum.at(self.mask_acc, b[near], r[near])
            self.mask_n += 1
            if self.mask_n >= 20:
                mk = np.maximum(self.mask_acc, np.maximum(np.roll(self.mask_acc, 1), np.roll(self.mask_acc, -1)))
                self.mask = np.where(mk > 0, mk + 0.03, 0.0)
        if self.mask is not None:
            ok &= r > self.mask[b]
        else:
            ok &= r > self.self_filter                               # fallback: blanket radius
        pts = np.stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])], axis=1)
        self.pts = pts[~self.fp.contains(pts[:, 0], pts[:, 1])]
        self.remember()
        self.cover(r, a, ok)
        if len(self.pts):
            i = int(np.argmin(np.hypot(self.pts[:, 0], self.pts[:, 1])))
            self.near = (float(np.hypot(*self.pts[i])), math.degrees(math.atan2(self.pts[i, 1], self.pts[i, 0])))
        else:
            self.near = None
        self.scan_t = self.now()

    def remember(self):
        """Obstacle memory: lidar hits (< 6 m) in the map frame, 3 per second, kept `obstacle_memory` s."""
        now = self.now()
        if self.T is None or self.pose is None or self.home is None or now - self.mem_t < 0.33:
            return
        if self.pose[2] - self.home[2] < self.avoid_min_alt:        # on / near the floor: legs, floor
            return
        self.mem_t = now
        p = self.pts[np.hypot(self.pts[:, 0], self.pts[:, 1]) < 6.0]
        x, y, _, yaw = self.pose
        rx, ry = self.to_map(x, y)
        c, s_ = math.cos(yaw + self.T[2]), math.sin(yaw + self.T[2])
        pm = np.stack([rx + c * p[:, 0] - s_ * p[:, 1], ry + s_ * p[:, 0] + c * p[:, 1]], axis=1)
        pm = np.unique(np.round(pm / 0.02) * 0.02, axis=0)          # 2 cm dedup
        keep = self.g("obstacle_memory")
        self.mem = [(t, q) for t, q in self.mem if now - t < keep] + [(now, pm)]

    def cover(self, r, a, ok):
        """Camera coverage from the lidar: inside the camera FOV every lidar beam shows how far the camera
        can see before a wall; mark those cells (camera_min .. camera_range) as seen, 5 times a second."""
        now = self.now()
        if self.cov is None or self.T is None or self.pose is None or now - self.cov_t < 0.2:
            return
        if self.pose[2] - self.home[2] < 0.4:
            return
        self.cov_t = now
        g = self.g
        rel = np.mod(a - g("camera_yaw") + math.pi, 2 * math.pi) - math.pi
        sel = np.abs(rel) < math.radians(g("camera_fov_deg")) / 2
        if not sel.any():
            return
        crange = g("camera_range")
        L = np.where(ok, np.minimum(r, crange), crange)[sel]
        x, y, _, yaw = self.pose
        rx, ry = self.to_map(x, y)
        ang = a[sel] + yaw + self.T[2]
        d = np.arange(g("camera_min"), crange, 0.05)
        vis = d[None, :] < L[:, None]
        X = (rx + np.cos(ang)[:, None] * d)[vis]
        Y = (ry + np.sin(ang)[:, None] * d)[vis]
        ix = np.floor((X - self.cov_o[0]) / 0.05).astype(np.int64)
        iy = np.floor((Y - self.cov_o[1]) / 0.05).astype(np.int64)
        k = (ix >= 0) & (ix < self.cov.shape[1]) & (iy >= 0) & (iy < self.cov.shape[0])
        self.cov[iy[k], ix[k]] = True

    def scan_ok(self, max_age=0.5):
        return self.pts is not None and self.now() - self.scan_t < max_age

    def flow_ok(self):
        e = self.est
        return (e is not None and e.pos_horiz_rel_status_flag and e.velocity_horiz_status_flag
                and self.pose is not None and self.now() - self.pose_t < 0.5)

    def map_ok(self, max_age=None):
        return self.map is not None and self.now() - self.map_t < (max_age or self.g("map_timeout"))

    def slam_T(self):
        try:
            tf = self.tf_buf.lookup_transform("map", "odom", Time())
        except Exception:
            return None
        q = tf.transform.rotation
        return (tf.transform.translation.x, tf.transform.translation.y,
                math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    def update_T(self, dt):
        """Follow SLAM's map->odom (the flow drift) at a bounded rate; ignore short glitches."""
        Ts = self.slam_T()
        if Ts is None:
            return
        if self.T is None:
            self.T = Ts
            return
        ex, ey, ea = Ts[0] - self.T[0], Ts[1] - self.T[1], wrap(Ts[2] - self.T[2])
        e = math.hypot(ex, ey)
        if e > self.g("drift_jump") or abs(ea) > math.radians(15):
            if self.jump_since is None:
                self.jump_since = self.now()
                self.get_logger().warn(f"SLAM correction jumped {e:.2f} m / {math.degrees(ea):.0f} deg - holding off")
            if self.now() - self.jump_since < self.g("drift_jump_accept"):
                return
        else:
            self.jump_since = None
        step = min(e, self.g("drift_rate") * dt)
        k = step / e if e > 1e-6 else 0.0
        ya = max(-self.g("drift_yaw_rate") * dt, min(self.g("drift_yaw_rate") * dt, ea))
        self.T = (self.T[0] + ex * k, self.T[1] + ey * k, self.T[2] + ya)

    def to_map(self, x, y):
        return T_apply(self.T, x, y)

    def to_px4(self, x, y):
        return T_inv(self.T, x, y)

    # ---------------------------------------------------------------- planning (thread)
    def request_plan(self, kind):
        if self.planning or self.map is None or self.T is None or self.pose is None:
            return
        m = self.map
        x, y, _, yaw = self.pose
        rx, ry = self.to_map(x, y)
        ryaw = yaw + self.T[2]
        obs = []
        if self.scan_ok() and len(self.pts):                       # live lidar -> map frame obstacles
            p = self.pts[np.hypot(self.pts[:, 0], self.pts[:, 1]) < 6.0]
            c, s_ = math.cos(ryaw), math.sin(ryaw)
            obs.append(np.stack([rx + c * p[:, 0] - s_ * p[:, 1], ry + s_ * p[:, 0] + c * p[:, 1]], axis=1))
        obs += [q for _, q in self.mem]                             # + remembered hits (thin walls)
        obs = np.concatenate(obs) if obs else None
        seen = (self.cov.copy(), self.cov_o[0], self.cov_o[1], 0.05) if self.cov is not None else None
        self.planning, self.last_plan_t = True, self.now()

        def work():
            try:
                i = m.info
                gm = self.ex.grid(np.asarray(m.data, dtype=np.int8), i.width, i.height, i.resolution, i.origin.position.x, i.origin.position.y)
                t0 = time.monotonic()
                if kind == "explore":
                    res = self.ex.plan(gm, (rx, ry), ryaw, obs, seen)
                else:
                    res = self.ex.plan_to(gm, (rx, ry), self.home_map[:2], obs)
                res.kind, res.ms = kind, (time.monotonic() - t0) * 1000
                dbg = os.environ.get("NIDAR_EXPLORE_DEBUG")
                if dbg:                                             # offline analysis of every plan
                    np.savez_compressed(os.path.join(dbg, f"plan_{time.monotonic():.2f}.npz"),
                                        occ=gm.occ, free=gm.free, unk=gm.unk, res=gm.res, ox=gm.ox, oy=gm.oy,
                                        robot=(rx, ry), path=np.asarray(res.path), status=res.status,
                                        obs=obs if obs is not None else np.zeros((0, 2)))
            except Exception as e:                       # never let a planner bug kill the flight loop
                self.get_logger().error(f"planner error: {e!r}")
                res = None
            with self.lock:
                self.plan_res, self.planning = res, False
        threading.Thread(target=work, daemon=True).start()

    def take_plan(self):
        with self.lock:
            res, self.plan_res = self.plan_res, None
        return res

    def set_path(self, path):
        self.path, self.pi = list(path), 1
        self.poly = Poly(self.path) if len(self.path) >= 2 else None
        self.s, self.s_new = 0.0, self.poly is not None
        msg = Path()
        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in self.path:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x, ps.pose.position.y = float(x), float(y)
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self.path_pub.publish(msg)
        if self.path:
            gp = PoseStamped()
            gp.header = msg.header
            gp.pose.position.x, gp.pose.position.y = float(self.path[-1][0]), float(self.path[-1][1])
            gp.pose.orientation.w = 1.0
            self.goal_pub.publish(gp)

    def clear_path(self):
        if self.path:
            self.hold_map = self.to_map(self.sp[0] - self.off[0], self.sp[1] - self.off[1])
        self.set_path([])

    # ---------------------------------------------------------------- motion
    def avoid_ok(self):
        return self.pose[2] - self.home[2] >= self.avoid_min_alt and self.scan_ok()

    def to_body(self, vx, vy):
        c, s = math.cos(self.pose[3]), math.sin(self.pose[3])
        return c * vx + s * vy, -s * vx + c * vy

    def to_world(self, bx, by):
        c, s = math.cos(self.pose[3]), math.sin(self.pose[3])
        return c * bx - s * by, s * bx + c * by

    def brake(self, ux, uy, spd, horizon):
        """Allowed speed along the world direction (ux, uy): the bubble must not touch anything
        within `horizon` (stops stop_margin before it).  Updates min_clear / limited."""
        if not self.avoid_ok():
            self.limited = False
            if self.pose[2] - self.home[2] < self.avoid_min_alt:
                self.min_clear = float("inf")
            return spd if self.scan_ok() or self.pose[2] - self.home[2] < self.avoid_min_alt else 0.0
        bx, by = self.to_body(ux * spd, uy * spd)
        sx, sy, info = reactive_filter((bx, by), self.pts, self.rp_brake, vmax=spd, horizon=horizon)
        self.min_clear, self.limited = info["min_clear"], info["limited"]
        return math.hypot(sx, sy)

    def repel(self, dt, ux=0.0, uy=0.0):
        """Safety net: walls closer than rep_dist to the bubble push the carrot sideways (offset that
        relaxes back to the path).  Never pushes backwards along the path direction (ux, uy)."""
        rx = ry = 0.0
        if self.avoid_ok():
            bx, by, info = reactive_filter((0.0, 0.0), self.pts, self.rp_rep, vmax=self.rp_rep.rep_speed)
            rx, ry = self.to_world(bx, by)
            self.min_clear = min(self.min_clear, info["min_clear"]) if self.limited else info["min_clear"]
            along = rx * ux + ry * uy
            if along < 0:
                rx, ry = rx - along * ux, ry - along * uy
        ox, oy = self.off[0] * 0.97 + rx * dt, self.off[1] * 0.97 + ry * dt
        o = math.hypot(ox, oy)
        if o > self.max_push:
            ox, oy = ox * self.max_push / o, oy * self.max_push / o
        self.off = (ox, oy)

    def turn_towards(self, yaw_goal, dt):
        dyaw = wrap(yaw_goal - self.yaw_sp)
        self.yaw_sp = wrap(self.yaw_sp + max(-self.yaw_rate * dt, min(self.yaw_rate * dt, dyaw)))
        return abs(wrap(yaw_goal - self.pose[3]))

    def hold(self, dt):
        """No path: hold the map-fixed point (+ safety-net offset)."""
        if self.hold_map is None:
            self.hold_map = self.to_map(self.sp[0] - self.off[0], self.sp[1] - self.off[1])
        self.limited = False
        self.repel(dt)
        hx, hy = self.to_px4(*self.hold_map)
        self.sp = (hx + self.off[0], hy + self.off[1], self.sp[2])

    def follow(self, dt):
        """Carrot LOCKED to the planned path (the centre line in a corridor): it slides along the path
        at a speed the bubble braking allows, plus the small safety-net offset.
        Returns 'moving' | 'blocked' | 'arrived'."""
        if self.poly is None:
            self.hold(dt)
            return "arrived"
        P, x, y = self.poly, self.pose[0], self.pose[1]
        if self.s_new:                                              # new plan: start where the carrot is
            base = self.to_map(self.sp[0] - self.off[0], self.sp[1] - self.off[1])
            self.s, self.s_new = P.project(base, 0.0, 1.0)[0], False
        self.hold_map = None
        rem = P.total - self.s
        ex, ey = self.to_px4(*P.at(P.total))
        if rem < 0.02 and math.hypot(x - ex, y - ey) < 0.15:
            self.repel(dt)
            self.sp = (ex + self.off[0], ey + self.off[1], self.sp[2])
            return "arrived"
        spd = self.v
        if math.isfinite(self.min_clear):                           # narrow: walls near the bubble
            spd *= max(self.g("narrow_speed"), min(1.0, (self.min_clear - 0.02) / 0.30))
        if abs(wrap(P.heading(self.s + 0.3, self.s + 0.6) - P.heading(self.s, self.s + 0.3))) > self.turn_first:
            spd = min(spd, 0.10)                                    # corner ahead
        spd = min(spd, max(0.04, rem / 0.6))                        # slow into the goal
        if self.face:
            hx, hy = self.to_px4(*P.at(self.s + 0.4))
            if math.hypot(hx - x, hy - y) > 0.15:
                if self.turn_towards(math.atan2(hy - y, hx - x), dt) > self.turn_first and rem > 0.3:
                    spd = 0.0                                       # turn in place first
        bx, by = self.to_px4(*P.at(self.s))
        nx, ny = self.to_px4(*P.at(self.s + 0.05))
        ux, uy = nx - bx, ny - by
        n = math.hypot(ux, uy)
        ux, uy = (ux / n, uy / n) if n > 1e-6 else (0.0, 0.0)
        lag = math.hypot(bx - x, by - y)
        if lag > self.leash:                                        # drone behind: let it catch up
            spd = 0.0
        blocked = False
        if spd > 0 and n > 1e-6:
            allowed = self.brake(ux, uy, spd, horizon=min(lag + 0.15, rem + lag + 0.03))
            blocked = allowed < 0.01 and self.limited
            self.s = min(P.total, self.s + allowed * dt)
        else:
            self.limited = False
        self.repel(dt, ux, uy)
        bx, by = self.to_px4(*P.at(self.s))
        self.sp = (bx + self.off[0], by + self.off[1], self.sp[2])
        return "blocked" if blocked else "moving"

    # ---------------------------------------------------------------- helpers
    def set_mode(self, mode):
        if self.mode_cli.service_is_ready():
            self.mode_cli.call_async(SetMode.Request(custom_mode=mode))

    def send(self, x, y, z, yaw):
        m = PositionTarget()
        m.header.stamp = self.get_clock().now().to_msg()
        m.coordinate_frame = PositionTarget.FRAME_LOCAL_NED
        m.type_mask = MASK_POS_YAW
        m.position.x, m.position.y, m.position.z = float(x), float(y), float(z)
        m.yaw = float(wrap(yaw))
        self.sp_pub.publish(m)

    def goto(self, phase, why=""):
        self.get_logger().info(f"--> {phase}" + (f"  ({why})" if why else ""))
        self.phase, self.t_phase = phase, self.now()
        self.blocked_since = None

    def abort(self, why):
        self.get_logger().error(f"ABORT: {why} -> AUTO.LAND")
        self.detail = f"ABORT: {why}"
        self.set_mode("AUTO.LAND")
        self.goto("LANDING")

    def land(self, why):
        self.get_logger().info(f"{why} -> AUTO.LAND")
        self.detail = why
        self.set_mode("AUTO.LAND")
        self.goto("LANDING")

    def battery_low(self):
        b = self.batt
        return b is not None and 0.0 < b.percentage < self.g("battery_return")

    def begin_return(self, why):
        self.get_logger().info(f"{why}")
        self.detail = why
        self.clear_path()
        if not self.g("return_home"):
            return self.land(why)
        self.ex.goal = None
        self.goal_best, self.goal_t = None, self.now()
        self.goto("RETURN", why)
        self.request_plan("home")

    # ------------------------------------------------------------------- loop
    def tick(self):
        now = self.now()
        st, pose = self.state, self.pose
        dt = 0.05
        self.update_T(dt)
        if now - self.last_status > 0.5:
            self.last_status = now
            self.publish_status()

        if self.phase == "PREFLIGHT":
            if now - self.last_check > 2.0:
                self.last_check = now
                self.preflight_report()
            if pose is not None:
                self.send(pose[0], pose[1], pose[2], pose[3])
            self.preview(now)
            if st.connected and st.armed and st.mode == "OFFBOARD":
                self.start_flight()
            elif self.auto_arm_ok(st, now):
                self.set_mode("OFFBOARD")
                if self.arm_cli.service_is_ready():
                    self.arm_cli.call_async(CommandBool.Request(value=True))
            return

        if self.phase in ("LANDING", "DONE"):
            if self.phase == "LANDING" and not st.armed:
                self.goto("DONE")
                self.finish()
            return

        if st.mode != "OFFBOARD":
            self.get_logger().warn(f"pilot took over (mode {st.mode}) - script stops commanding")
            self.detail = f"pilot took over ({st.mode})"
            self.goto("DONE")
            return self.finish()
        if not st.armed:
            self.goto("DONE")
            return self.finish()
        if not self.flow_ok():
            return self.abort("flow position not valid")
        x, y, z, yaw = pose
        z0 = self.home[2]
        el = now - self.t0
        if el > self.timeout:
            return self.abort("time-out")
        if not self.scan_ok(3.0):
            return self.abort("lidar lost")
        if z - z0 > self.max_alt:
            return self.abort(f"too high ({z - z0:.2f} m)")
        if not self.map_ok(3 * self.g("map_timeout")):
            return self.abort("SLAM map lost")
        mx, my = self.to_map(x, y)
        if math.hypot(mx - self.home_map[0], my - self.home_map[1]) > self.fence + 1.0:
            return self.abort("outside the geofence")
        yerr = abs(wrap(self.yaw_sp - yaw))
        if yerr > self.max_yaw_err and z - z0 > 0.25:
            if self.yaw_bad_since is None:
                self.yaw_bad_since = now
            elif now - self.yaw_bad_since > 2.0:
                return self.abort(f"heading off by {math.degrees(yerr):.0f} deg")
        else:
            self.yaw_bad_since = None
        err = math.dist((x, y, z), self.sp)
        if err > self.max_err and self.phase != "CLIMB":
            return self.abort(f"tracking error {err:.2f} m")

        tz = z0 + self.alt
        if self.phase == "CLIMB":
            self.hold(dt)
            self.sp = (self.sp[0], self.sp[1], min(tz, self.sp[2] + self.vz * dt))
            if now - self.t_phase > self.g("climb_timeout") and z < tz - 0.2:
                return self.abort(f"climb too slow ({z - z0:.2f} m)")
            if self.sp[2] >= tz and abs(z - tz) < 0.15:
                self.goto("EXPLORE", "at altitude, exploring")
                self.goal_t = now
                self.request_plan("explore")
        elif self.phase == "EXPLORE":
            self.step_explore(now, dt, el)
        elif self.phase == "RETURN":
            self.step_return(now, dt)
        elif self.phase in ("ALIGN", "DESCEND"):
            self.step_precland(now, dt)
        if self.phase in ("LANDING", "DONE"):
            return
        self.sp = (self.sp[0], self.sp[1], self.sp[2] if self.phase in ("CLIMB", "DESCEND") else tz)
        self.send(self.sp[0], self.sp[1], self.sp[2], self.yaw_sp)
        gx, gy = self.path[-1] if self.path else ("", "")
        self.log_rows.append((round(el, 2), self.phase, *(round(v, 3) for v in self.sp),
                              round(x, 3), round(y, 3), round(z, 3), round(math.degrees(yaw), 1),
                              round(math.degrees(self.yaw_sp), 1), round(err, 3), round(mx, 3), round(my, 3),
                              round(self.T[0], 3), round(self.T[1], 3), round(math.degrees(self.T[2]), 2),
                              round(self.min_clear, 2) if math.isfinite(self.min_clear) else "", int(self.limited),
                              "" if gx == "" else round(gx, 2), "" if gy == "" else round(gy, 2),
                              self.n_frontiers, round(self.explored, 1),
                              "" if self.near is None else round(self.near[0], 2)))

    def step_explore(self, now, dt, el):
        if el > self.explore_time:
            return self.begin_return(f"exploration time ({self.explore_time:.0f} s) used up - returning home")
        if self.battery_low():
            return self.begin_return("battery low - returning home")
        if self.look is not None:                                   # camera goal reached: look into it
            (lx, ly), t0 = self.look
            self.hold(dt)
            x, y = self.pose[0], self.pose[1]
            px, py = self.to_px4(lx, ly)
            herr = self.turn_towards(math.atan2(py - y, px - x), dt)
            if herr > math.radians(10):
                self.look = ((lx, ly), now)                         # hold time counts once facing it
            elif now - t0 > self.g("look_hold") or now - self.t_phase > 600:
                self.look = None
                self.take_plan()
                self.request_plan("explore")
            return
        res = self.take_plan()
        if res is not None and res.kind == "explore":
            self.n_frontiers, self.explored = res.n_frontiers, res.explored_m2
            if res.status == "GOAL" and any(math.dist(res.goal, b) < self.ex.p.blacklist_radius
                                            for b in self.ex.blacklist):
                res = None                                          # planned before that goal was given up
        if res is not None and res.kind == "explore":
            if res.status == "GOAL":
                self.done_count, self.nostart_since = 0, None
                new_goal = self.goal_best is None or math.dist(res.goal, self.goal_best[0]) > 0.5
                if new_goal:
                    self.goals_done += 1
                    self.goal_best, self.goal_t = (res.goal, res.length), now
                    self.get_logger().info(f"{'CAMERA' if res.look_at else 'frontier'} goal "
                                           f"({res.goal[0]:.2f}, {res.goal[1]:.2f}) map, "
                                           f"path {res.length:.1f} m, {res.n_frontiers} frontiers, "
                                           f"{res.explored_m2:.0f} m2 mapped, plan {res.ms:.0f} ms")
                elif res.length < self.goal_best[1] - self.g("progress_min"):
                    self.goal_best, self.goal_t = (res.goal, res.length), now
                self.set_path(res.path)
                self.cur_look = res.look_at
                self.n_cam, self.unseen = res.n_cam, res.unseen_m2
            elif res.status == "DONE":
                self.clear_path()
                self.done_count += 1
                if self.done_count >= int(self.g("done_confirm")):
                    return self.begin_return(f"exploration complete: everything reachable mapped by the lidar "
                                             f"and seen by the camera, {res.explored_m2:.0f} m2")
            else:                                                   # NO_START: drone not on free map
                self.clear_path()
                if self.nostart_since is None:
                    self.nostart_since = now
                    self.get_logger().warn("drone not on known-free map cells - holding")
                elif now - self.nostart_since > 10.0:
                    return self.begin_return("cannot plan from here for 10 s")
        if now - self.last_plan_t > self.g("replan_period"):
            if self.map_ok():
                self.request_plan("explore")
        if not self.map_ok():                                       # map stale: hold, don't fly blind
            self.clear_path()
        out = self.follow(dt)
        if out == "arrived" and self.path:
            self.ex.give_up(self.path[-1])                          # reached: never pick this spot again
            if self.cur_look is not None:                           # camera goal: turn and look first
                self.look, self.cur_look = (self.cur_look, now), None
                self.clear_path()
                return
            self.goal_best, self.goal_t = None, now
            self.clear_path()
            self.request_plan("explore")
        self.check_blocked(out, now)
        if self.goal_best is not None and now - self.goal_t > self.g("goal_timeout"):
            self.give_up(f"no progress towards {self.goal_best[0][0]:.1f},{self.goal_best[0][1]:.1f} "
                         f"for {self.g('goal_timeout'):.0f} s")

    def check_blocked(self, out, now):
        if out == "blocked":
            self.unblocked_since = None
            if self.blocked_since is None:
                self.blocked_since = now
                self.get_logger().warn(f"obstacle on the path (clearance {self.min_clear:.2f} m) - holding")
            elif now - self.blocked_since > self.g("blocked_timeout"):
                if self.phase == "RETURN":                         # never land off the pad: wait, replan
                    self.get_logger().warn("way home blocked - holding and replanning")
                    self.blocked_since = now
                    self.clear_path()
                    self.request_plan("home")
                    return
                self.give_up("path blocked")
        elif self.blocked_since is not None:                        # clear for 2 s -> really moving again
            if getattr(self, "unblocked_since", None) is None:
                self.unblocked_since = now
            elif now - self.unblocked_since > 2.0:
                self.blocked_since = self.unblocked_since = None

    def give_up(self, why):
        g = self.goal_best[0] if self.goal_best else self.ex.goal
        self.get_logger().warn(f"giving up goal {g}: {why} - choosing another frontier")
        self.ex.give_up(g)
        self.goals_failed += 1
        self.goal_best, self.goal_t, self.blocked_since = None, self.now(), None
        self.clear_path()
        self.request_plan("explore")

    def step_return(self, now, dt):
        res = self.take_plan()
        if res is not None and res.kind == "home":
            if res.status == "GOAL":
                self.nostart_since = None
                self.set_path(res.path)
                if self.goal_best is None or res.length < self.goal_best[1] - self.g("progress_min"):
                    self.goal_best, self.goal_t = (res.goal, res.length), now
                elif now - self.goal_t > 6 * self.g("goal_timeout"):
                    return self.land(f"no progress towards home for {6 * self.g('goal_timeout'):.0f} s - landing here")
            elif self.nostart_since is None:
                self.nostart_since = now
            if self.nostart_since is not None and now - self.nostart_since > 10.0:
                return self.land("no path home - landing here")
        if now - self.last_plan_t > 2.0 * self.g("replan_period") and self.map_ok():
            self.request_plan("home")
        out = self.follow(dt)
        mx, my = self.to_map(self.pose[0], self.pose[1])
        if out == "arrived" and math.hypot(mx - self.home_map[0], my - self.home_map[1]) < 0.30:
            self.clear_path()
            self.hold_map, self.align_ok_t = self.home_map, None
            self.get_logger().info(f"over the take-off point (map error "
                                   f"{math.hypot(mx - self.home_map[0], my - self.home_map[1]):.2f} m) - "
                                   f"{self.explored:.0f} m2 explored, {self.goals_done} frontier goals")
            return self.goto("ALIGN", "precision landing: lining up on the take-off pad with lidar SLAM")
        self.check_blocked(out, now)
        if now - self.t_phase > 300.0:
            return self.land("return took too long - landing here")

    def step_precland(self, now, dt):
        """ALIGN: hold the take-off point in the SLAM map frame (the lidar removes the flow drift) until the
        error is < land_tol for land_hold s AND the applied drift correction has caught up with SLAM.
        DESCEND: come down in OFFBOARD still holding that map point; AUTO.LAND for the last land_handover m."""
        x, y, z, _ = self.pose
        mx, my = self.to_map(x, y)
        e = math.hypot(mx - self.home_map[0], my - self.home_map[1])
        self.hold_map = self.home_map
        if self.phase == "ALIGN":
            self.hold(dt)
            Ts = self.slam_T()
            lag = math.hypot(Ts[0] - self.T[0], Ts[1] - self.T[1]) if Ts is not None else 0.0
            if e < self.g("land_tol") and lag < 0.02:
                if self.align_ok_t is None:
                    self.align_ok_t = now
                elif now - self.align_ok_t > self.g("land_hold"):
                    self.get_logger().info(f"aligned: {e * 100:.1f} cm from the take-off point - descending")
                    return self.goto("DESCEND")
            else:
                self.align_ok_t = None
            if now - self.t_phase > 25.0 and e < 0.12:
                self.get_logger().warn(f"alignment slow ({e * 100:.1f} cm) - descending anyway")
                return self.goto("DESCEND")
            if now - self.t_phase > 60.0:
                return self.land(f"could not line up ({e * 100:.0f} cm off) - landing")
        else:
            hx, hy = self.to_px4(*self.home_map)
            self.sp = (hx, hy, max(self.home[2], self.sp[2] - self.g("land_rate") * dt))
            if z - self.home[2] < self.g("land_handover"):
                return self.land(f"precision landing: {e * 100:.1f} cm from the take-off point at "
                                 f"{z - self.home[2]:.2f} m")

    # ---------------------------------------------------------------- start / status / end
    def auto_arm_ok(self, st, now):
        return (self.g("auto_arm") and st.connected and self.flow_ok() and self.T is not None
                and self.map_ok() and now - self.t_phase > 3.0)

    def preview(self, now):
        """On the ground: plan every 2 s and show goal + path on the GCS (nothing is flown)."""
        res = self.take_plan()
        if res is not None and res.kind == "explore":
            self.n_frontiers, self.explored = res.n_frontiers, res.explored_m2
            self.set_path(res.path if res.status == "GOAL" else [])
        if self.T is not None and self.pose is not None and self.map_ok() and now - self.last_plan_t > 2.0:
            self.ex.home = self.to_map(self.pose[0], self.pose[1])     # geofence around where it stands
            self.request_plan("explore")

    def start_flight(self):
        x, y, z, yaw = self.pose
        self.home = (x, y, z, yaw)
        self.sp, self.yaw_sp, self.t0 = (x, y, z), yaw, self.now()
        self.detail = ""
        if self.T is None or self.map is None:
            self.get_logger().error("no SLAM map yet - cannot explore")
            self.t0 = self.now()
            return self.land("no SLAM map - not taking off")
        self.home_map = self.to_map(x, y)
        self.ex.home, self.ex.goal = self.home_map, None
        if self.g("coverage"):
            R = self.fence + 1.0
            n = int(math.ceil(2 * R / 0.05))
            self.cov, self.cov_o = np.zeros((n, n), bool), (self.home_map[0] - R, self.home_map[1] - R)
        self.take_plan()                                            # drop any preview plan
        self.set_path([])
        self.hold_map = self.home_map
        sp = PoseStamped()
        sp.header.frame_id = "map"
        sp.header.stamp = self.get_clock().now().to_msg()
        sp.pose.position.x, sp.pose.position.y = float(self.home_map[0]), float(self.home_map[1])
        hy = yaw + self.T[2]
        sp.pose.orientation.z, sp.pose.orientation.w = math.sin(hy / 2), math.cos(hy / 2)
        self.start_pub.publish(sp)
        if self.mask is not None:
            nb = int((self.mask > 0).sum())
            self.get_logger().info(f"self-mask: {nb} of 180 bearings (2 deg) masked up to "
                                   f"{self.mask.max():.2f} m (legs/cables seen on the ground)")
            if nb > 60:
                self.get_logger().warn("self-mask is large - something stood next to the drone at take-off?")
        else:
            self.get_logger().warn(f"no self-mask learned - using a blanket {self.self_filter:.2f} m filter")
        self.get_logger().info(f"OFFBOARD + armed: home map ({self.home_map[0]:.2f}, {self.home_map[1]:.2f}), "
                               f"geofence {self.fence:.1f} m, explore {self.explore_time:.0f} s")
        self.goto("CLIMB")

    def publish_status(self):
        m = MissionStatus()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = "map"
        m.state = STATE_NAME.get(self.phase, self.phase)
        det = getattr(self, "detail", "")
        if self.phase in ("EXPLORE", "RETURN"):
            det = (f"{'returning home' if self.phase == 'RETURN' else 'exploring'}: {self.goals_done} goals, "
                   f"{self.goals_failed} given up, camera: {self.unseen:.1f} m2 unseen in {self.n_cam} places"
                   + (f" | {det}" if det else ""))
        elif self.phase == "PREFLIGHT":
            det = "waiting: arm in POSITION, then CH6 -> OFFBOARD"
        m.detail = det
        m.elapsed_s = float(self.now() - self.t0) if self.t0 else 0.0
        m.time_limit_s = float(self.explore_time)
        m.battery_pct = float(self.batt.percentage * 100) if self.batt is not None and self.batt.percentage > 0 else -1.0
        m.explored_area_m2 = float(self.explored)
        m.frontiers_remaining = int(min(self.n_frontiers, 65535))
        m.slam_ok = self.T is not None and self.map_ok()
        if self.pose is not None and self.T is not None:
            mx, my = self.to_map(self.pose[0], self.pose[1])
            m.drone_position.x, m.drone_position.y, m.drone_position.z = mx, my, self.pose[2]
        m.drone_cell = "-"
        self.status_pub.publish(m)

    def preflight_report(self):
        st, e = self.state, self.est
        items = [("MAVROS link to PX4", st.connected),
                 ("local position stream", self.pose is not None and self.now() - self.pose_t < 0.5),
                 ("flow: horizontal position valid", bool(e and e.pos_horiz_rel_status_flag)),
                 ("flow: horizontal velocity valid", bool(e and e.velocity_horiz_status_flag)),
                 ("lidar", self.scan_ok(1.0)),
                 ("SLAM map", self.map_ok()),
                 ("SLAM map->odom", self.T is not None)]
        line = "  ".join(f"[{'OK' if ok else '--'}] {n}" for n, ok in items)
        ready = all(ok for _, ok in items)
        self.get_logger().info(f"PRE-FLIGHT {line}  | mode {st.mode} armed {st.armed}")
        if ready:
            self.get_logger().info("READY: arm in POSITION mode, then flip CH6 to OFFBOARD")
        else:
            self.get_logger().warn("NOT READY - do NOT switch to Offboard")

    def finish(self):
        if self.log_rows:
            path = os.path.expanduser(time.strftime("~/explore_%Y%m%d_%H%M%S.csv"))
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t", "phase", "sp_x", "sp_y", "sp_z", "x", "y", "z", "yaw_deg", "yaw_sp_deg", "err",
                            "map_x", "map_y", "T_x", "T_y", "T_yaw_deg", "min_clear", "braking",
                            "goal_x", "goal_y", "frontiers", "explored_m2", "near_m"])
                w.writerows(self.log_rows)
            self.get_logger().info(f"log: {path}")
        self.get_logger().info(f"explored {self.explored:.0f} m2, {self.goals_done} frontier goals, "
                               f"{self.goals_failed} given up")
        self.publish_status()
        raise SystemExit


def main(args=None):
    rclpy.init(args=args)
    node = Explore()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
