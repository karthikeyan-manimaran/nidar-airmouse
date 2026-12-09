#!/usr/bin/env python3
"""AUTONOMOUS EXPLORATION - no goal given: take off, find everything, come home, land on the pad.

Built for the NIDAR maze: partition walls 1 cm .. thick, corridors down to 1.0 m (X500 V2 prop tips
0.377 m from the centre -> 0.12 m each side), side rooms with survivors sitting / lying on the floor.

WHAT is explored (explorer.py), replanned every second in a background thread:
  * lidar frontiers: known-free space next to unknown space on the live SLAM map (0.05 m grid);
  * camera coverage: known-free space the camera has not looked at (a room the lidar mapped from its
    door is NOT done until the camera looked in) - viewpoint with line of sight, turn, hold look_hold s;
  * lidar contacts: the lidar sees 360 deg, the camera ~70 deg - free-standing person-sized objects in
    the scan (also BEHIND the drone) make the drone turn / fly so the camera looks at them (YOLO decides;
    the lidar only says where to look).  Every contact and survivor is drawn on the GCS map;
  * cheapest goal first (contacts before frontiers); blocked / no progress / unobservable goals retired;
  * nothing left inside the geofence (or explore_time / battery) -> RETURN home on the map.
HOW it flies:
  * paths keep >= plan_r_hard (0.38 m) from the SLAM map's walls (drawn a few cm too thick) and run on
    the corridor centre line (soft cost); obstacles = SLAM map + every lidar hit of the last 30 s (thin
    walls that SLAM erodes stay solid);
  * carrot LOCKED to the path, speed limited by bubble braking (r_hard 0.42 m on the LIVE lidar) and
    by how narrow it is; a small sideways safety-net push when a wall gets within 0.12 m of the 0.44 bubble;
  * the heading only changes with room to turn (turn_clear 0.55 m: a turn sweeps the props round the full
    0.377 m circle and the yaw itself drifts the flow position) - never in a 1.0 m corridor, there it
    flies on with its heading (only squaring up to the walls, slowly);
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
Report: ~/explore_<time>_map.png (map with survivors #1.. and lidar contacts) + _survivors.csv
"""
import collections
import csv
import json
import math
import os
import threading
import time

import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import PoseArray, PoseStamped, TransformStamped, TwistWithCovarianceStamped
from mavros_msgs.msg import EstimatorStatus, PositionTarget, State
from mavros_msgs.srv import CommandBool, SetMode
from nav_msgs.msg import OccupancyGrid, Path
from nidar_msgs.msg import MissionStatus, SurvivorArray
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from std_msgs.msg import String
from sensor_msgs.msg import BatteryState, LaserScan, Range
from visualization_msgs.msg import Marker, MarkerArray

from .drift_filter import DriftFilter
from .explorer import ExploreParams, Explorer
from .footprint import Footprint
from .scan_match import LikelihoodField, match_scan
from .lidar_people import BlobParams, ContactTracker, find_blobs, structure_extent
from .report import write_report
from .reactive import ReactiveParams, reactive_filter
from .ros_util import QOS_LATCHED, QOS_RELIABLE, QOS_SENSOR, yaw_from_quat

MASK_POS_YAW = 8 | 16 | 32 | 64 | 128 | 256 | 2048
STATE_NAME = {"PREFLIGHT": "IDLE", "CLIMB": "TAKEOFF", "EXPLORE": "EXPLORE", "RETURN": "RETURN",
              "ALIGN": "LAND", "DESCEND": "LAND", "LANDING": "LAND", "DONE": "DONE"}


def local_wall_dir(pts, min_pts=10):
    """Direction of the walls in a set of lidar points (body frame, in beam order), modulo 90 deg ->
    rad in (-pi/4, pi/4] (turn by it to square the X frame up to the walls), or None (no clear direction).
    Point pairs 10-30 cm apart along the scan (closer pairs are all lidar noise) -> segment angles ->
    length-weighted circular mean of 4 x angle (a maze and the X frame both repeat every 90 deg)."""
    if pts is None or len(pts) < min_pts:
        return None
    P = np.asarray(pts, dtype=np.float64)
    segs = [P[k:] - P[:-k] for k in (2, 4, 8, 16, 32, 64, 128) if k < len(P)]
    seg = np.concatenate(segs)
    L = np.hypot(seg[:, 0], seg[:, 1])
    ok = (L > 0.10) & (L < 0.30)
    if ok.sum() < min_pts:
        return None
    a = 4.0 * np.arctan2(seg[ok, 1], seg[ok, 0])
    w = L[ok]
    C, S = float((w * np.cos(a)).sum()), float((w * np.sin(a)).sum())
    if math.hypot(C, S) < 0.5 * float(w.sum()):                    # walls in no single direction
        return None
    return math.atan2(S, C) / 4.0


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
        self._sim_time = bool(self.get_parameter("use_sim_time").value)
        d = self.declare_parameter
        d("alt", 1.0)               # m above take-off
        d("speed", 0.50)            # m/s cruise (open space; corridors: x narrow_speed)
        d("climb_speed", 0.3)
        d("yaw_rate", 0.5)          # rad/s (faster smears the 10 Hz lidar sweep for SLAM, and every turn
                                    #   drifts the optical-flow position - Gazebo runs 1 + 5 hit walls in turns)
        d("face_travel", True)      # turn the nose (camera) along the path - it looks into every room it
                                    #   flies into.  Turns happen only STOPPED (turn in place, then fly), only
                                    #   with turn_clear of room (never in a 1 m corridor - there the heading is
                                    #   held), and only for heading changes > face_deadband.  False: heading
                                    #   held while flying, turns only at camera goals / contacts / candidates
        d("face_deadband", 20.0)    # deg: path heading changes smaller than this keep the current heading
        d("turn_first", 35.0)       # deg: heading error above this -> turn in place before moving
        d("turn_clear", 0.55)       # m: the heading only changes while no lidar return is closer than this
                                    #   to the drone centre.  A turn sweeps the prop tips round the full
                                    #   0.377 m circle (flying aligned needs 0.304 m sideways) and the yaw
                                    #   itself drifts the optical-flow position ~0.1 m (Gazebo run 5): in a
                                    #   1.0 m corridor the drone never turns, it keeps its heading and
                                    #   flies on (the 360 deg lidar guards every direction).
                                    #   Without room to turn it only squares up to the nearby walls (the X
                                    #   frame's smallest sideways reach) - that turn always shrinks the reach
        d("turn_hyst", 0.05)        # m: a turn under way pauses only below turn_clear - turn_hyst
        d("explore_time", 300.0)    # s of exploring, then return home
        d("timeout", 480.0)         # s whole flight -> land wherever it is.  Exploring stops in time to
                                    #   get home before it: return estimate below
        d("return_speed", 0.15)     # m/s, average on the way home (corridors, corners) for that estimate:
                                    #   measured 0.16 (Gazebo run 21, stops at corners / squares up); 0.30
                                    #   ran out of time during the precision landing
        d("land_time", 40.0)        # s, precision landing (align on the pad + descend), added to it
        d("time_reserve", 30.0)     # s kept spare: landed at least this long before `timeout`
        d("geofence", 8.0)          # m radius around take-off that may be explored
        d("r_hard", 0.42)           # m, drone centre -> wall surface (LIVE lidar), HARD minimum for braking
                                    #    (prop tips 0.377 + 4 cm).  1.0 m corridors are passable; paths run
                                    #    on the centre line (soft cost), 0.5 m from both walls
        d("plan_r_hard", 0.34)      # m, the limit on the SLAM MAP (+ live / remembered lidar hits) for
                                    #    planning.  The drone flies corridors with its heading held, squared
                                    #    up to the walls: props reach 0.30 m sideways (+4 cm).  With 0.38 a
                                    #    0.99 m corridor kept a ~13 cm free band - a few cm of wall error
                                    #    closed it (Gazebo run 11: 9 frontiers + the way home 'unreachable').
                                    #    Braking (X-frame shape, r_hard margin) and turn_clear stay the
                                    #    hard limits on the real walls
        d("path_clear", 0.60)       # m, straightened segments keep this (or what the grid path had)
        d("narrow_speed", 0.70)     # speed factor when the nearest wall is ~at the bubble (1 m corridor)
        d("min_frontier", 8)        # cells (0.05 m) = 0.4 m of frontier
        d("replan_period", 0.5)     # s
        d("goal_timeout", 15.0)     # s without getting >= progress_min closer -> blacklist goal
        d("progress_min", 0.25)     # m
        d("done_confirm", 3)        # consecutive 'no frontier' plans before declaring done
        d("done_overrides", 4)      # map-only plans may override a live 'done' this often without new area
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
        d("camera_fov_deg", 70.0)   # horizontal FOV: Waveshare IMX219-83 stereo (left camera, 1640x1232
                                    #   full-FOV mode) ~70 deg (datasheet 73); RealSense D455 colour: 87
        d("camera_vfov_deg", 50.0)  # vertical FOV (IMX219-83 datasheet: 50; D455: 58)
        d("camera_pitch_deg", 30.0) # camera tilted DOWN by this much on its mount (0 = level).  Level at
                                    #   1 m: the floor is only in view from 2.6 m; 20 deg: from 1.2 m;
                                    #   30 deg: from 0.84 m - a 2 x 2 m room is seen from its door
        d("cover_margin_deg", 6.0)  # deg, the image edges do not count as seen (a person cut by the image
                                    #     edge is not reliably detected)
        d("cam_min_area", 0.10)     # m2, smaller unseen patches are ignored
        d("camera_yaw", 0.0)        # rad, camera direction in the body frame (0 = nose)
        d("camera_range", 3.0)      # m, YOLO reliably finds a lying / sitting person this far
        d("camera_min", -1.0)       # m, nearest floor point in view; -1 = from height, tilt and VFOV
        d("look_hold", 0.8)         # s, at a camera goal: hold the view this long (YOLO frames)
        d("gaze", True)             # turn the camera to the most unseen floor in view (360 deg lidar keeps
                                    #   the avoidance) - while hovering (waiting for a plan)
        d("gaze_fly", False)        # ... and while flying too.  Off: in flight only a partly seen survivor
                                    #   candidate turns the camera; unseen floor gets stop-and-look camera
                                    #   goals instead (far fewer turns: run 5 swung 0->150->0->-160 deg)
        d("square_min", 8.0)        # deg: squaring up to nearby walls (no room to turn) only beyond this
        d("gaze_min_area", 0.15)    # m2 unseen in a direction before the camera turns to it
        # lidar contacts: the lidar sees 360 deg, the camera ~70 deg.  Free-standing person-sized objects
        # in the scan (behind / beside the drone too) are CONTACTS: the drone turns (or flies to a
        # viewpoint) so the camera looks at each one; YOLO decides if it is a survivor
        d("contacts", True)
        d("contact_range", 2.5)     # m, the camera checks a contact from at most this far
        d("contact_check_s", 1.0)   # s in view (inner FOV, line of sight) = checked
        d("contact_max_looks", 2)   # manoeuvres per contact before it is reported as 'no view possible'
        d("survivor_merge", 0.8)    # m, a camera survivor this close to a contact = that contact
        # survivor candidates (camera saw a head / legs / torso in 1-2 frames, not yet confirmed): keep the
        # camera on it and slow down until the localizer confirms it (needs min_hits frames)
        d("candidate_look", True)
        d("candidate_hold_s", 3.0)  # s at most per candidate (a false alarm must not stall the mission)
        d("candidate_range", 4.0)   # m
        d("candidate_speed", 0.20)  # m/s while looking at a candidate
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
        d("motor_xy", 0.177)        # m: X500 V2 motors at (+-0.177, +-0.177) (500 mm wheelbase), 10" props:
        d("prop_r", 0.127)          #   braking / safety net use this X-frame shape (props reach 0.30 m
        d("hub_r", 0.15)            #   sideways when squared up), grown by the margin r_hard / r_swept
                                    #   have over the 0.377 m prop-tip circle.  0 = plain circle
        d("stop_margin", 0.25)
        d("rep_dist", 0.12)         # m, safety-net push starts this close to the bubble (in a 1.0 m corridor
                                    #    both walls are 0.06 m from it - symmetric, no net push)
        d("rep_speed", 0.15)
        d("blocked_timeout", 8.0)   # s blocked -> give this goal up, take another frontier
        d("leash", 0.35)
        d("square_hold", 15.0)      # deg: no room to turn and the X frame this far off square -> stop and
                                    #   square up first (rotated 35 deg it reaches 0.37 m sideways, not 0.30:
                                    #   prop touched a 1 m corridor wall, run 20)
        d("corner_leash", 0.08)     # m: before a path corner the carrot waits until the drone is this close
                                    #   (0.35 m of lag cut a corridor->door corner by 0.2 m: prop 0.9 cm, run 18)
        d("avoid_min_alt", 0.30)
        d("max_push", 0.20)         # m, repulsion may move the carrot this far off the planned path
        # flow-drift removal: SENSOR FUSION of lidar + camera + SLAM (drift_filter.py).  PX4 flies on optical
        # flow + gyro; that drifts (flow scale / bias, heading).  Every lidar scan is matched to the SLAM map
        # (10 Hz, pose + covariance), stereo visual odometry gives the true velocity, slam_toolbox's
        # map->odom is a weak extra -> Kalman filter -> the correction T used for every setpoint / plan
        d("fusion", True)           # False: follow slam_toolbox's map->odom only (old behaviour)
        d("vo_topic", "/nidar/vo/velocity")
        d("match_rate", 10.0)       # Hz, scan-to-map matches
        # SLAM drift correction
        d("ev_yaw", True)           # send PX4 the lidar-corrected heading (PX4 yaw + drift-filter yaw) as
                                    #   external vision -> with EKF2_EV_CTRL=8 (yaw only) and the
                                    #   magnetometer off PX4's heading never drifts.  Gyro-only it drifted
                                    #   13 deg in 11 min (Gazebo run 10) and slam_toolbox, seeded with that
                                    #   heading, inserted rotated scans.  Position = PX4's own (neutral)
        d("drift_rate", 0.25)       # m/s the applied correction may move (smooth setpoints)
        d("drift_yaw_rate", 0.09)   # rad/s (5 deg/s)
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
        shape = dict(motor_xy=g("motor_xy"), prop_r=g("prop_r"), hub_r=g("hub_r"))
        self.rp = ReactiveParams(r_swept=g("r_swept"), stop_margin=g("stop_margin"),
                                 rep_dist=g("rep_dist"), rep_speed=g("rep_speed"), **shape)
        # braking: r_hard on the live lidar (the planner's plan_r_hard is on the map, whose walls are drawn
        # thicker - a path centred in a real 1.0 m corridor keeps 0.49 m); the 0.44 m bubble (r_swept)
        # drives the safety-net push
        self.rp_brake = ReactiveParams(r_swept=g("r_hard"), stop_margin=g("stop_margin"), rep_speed=0.0, **shape)
        self.rp_rep = ReactiveParams(r_swept=g("r_swept"), rep_dist=g("rep_dist"), rep_speed=g("rep_speed"),
                                     **shape)
        # camera: nearest floor point fully in the image (survivor sits on the floor)
        crange = g("camera_range")
        if g("camera_min") > 0:
            self.cam_min = g("camera_min")
        else:
            lower = math.radians(g("camera_pitch_deg") + g("camera_vfov_deg") / 2)
            cam_h = g("alt") + 0.2                                  # camera ~0.2 m above PX4's z=0 (landed)
            self.cam_min = cam_h / math.tan(lower) if lower < math.radians(89) else 0.3
        self.cam_min = min(max(self.cam_min, 0.3), crange - 0.8)
        view_min = max(0.7, self.cam_min)
        view_max = max(view_min + 0.6, min(2.2, crange - 0.3))
        cview_max = max(self.cam_min + 0.8, min(2.2, g("contact_range")))
        self.ex = Explorer(ExploreParams(r_hard=g("plan_r_hard"), path_clear=g("path_clear"),
                                         view_turn=g("turn_clear") + 0.05,
                                         min_frontier=int(g("min_frontier")), geofence=self.fence,
                                         cam_min_area=g("cam_min_area"), cam_view_min=view_min,
                                         cam_view_max=view_max, contact_view_min=self.cam_min,
                                         contact_view_max=cview_max))
        self.ex.clock = self.now
        self.contacts = ContactTracker()
        self.blob_p = BlobParams()
        self.blob_t, self.occ_cache = 0.0, (None, None)
        self.survivors, self.look_contact, self.cur_contact, self.last_scan = [], None, None, None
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
        self.pose_hist = []                     # (stamp s, x, y, unwrapped yaw) - PX4 frame
        self.tick_t, self.stall, self.stall_t, self.n_stall = 0.0, 0.0, 0.0, 0
        self.df = DriftFilter()                 # lidar + camera + SLAM -> flow-drift correction
        self.field, self.match_t, self.slam_last = (None, None), 0.0, None
        self.n_match = self.n_match_fail = 0
        self.scan_pose, self.pts_odom = None, None   # pose at the scan, scan hits in the PX4 frame
        self.mask_buf, self.mask_n, self.mask = collections.deque(maxlen=100), 0, None   # self-mask (2 deg bins)
        self.clear_r = None                     # nearest lidar return (m, robust) - room to turn?
        self.wall_dir = None                    # nearby walls' direction in the body frame (mod 90 deg)
        self.turn_allowed, self.turn_frozen, self.align_sign = False, False, 1.0
        self.mem, self.mem_t = [], 0.0                                  # obstacle memory [(t, pts_map)]
        self.poly, self.s, self.s_new = None, 0.0, False                # path being flown
        self.off = (0.0, 0.0)                                           # safety-net offset (PX4 frame)
        self.cov, self.cov_o, self.cov_t = None, (0.0, 0.0), 0.0        # camera coverage grid (map frame)
        self.cur_look, self.look = None, None                           # camera goal look-at / active look
        self.gaze = None                                                # (map yaw, time) camera gaze
        self.gaze_cand = False                                          # gaze is on a survivor candidate
        self.face_goal = None                                           # heading the nose turns to (PX4 frame)
        self.cands, self.cands_t = [], -1e9                             # survivor candidates (map xy)
        self.attn = []                                                  # [x, y, first look t] per candidate
        self.attn_t = -1e9                                              # last time a candidate held the gaze
        self.look_t0 = 0.0                                              # when the active look started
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
        self.create_subscription(SurvivorArray, "/nidar/survivors", self.on_survivors, QOS_LATCHED)
        self.create_subscription(PoseArray, "/nidar/survivor_candidates", self.on_candidates, QOS_RELIABLE)
        self.contact_pub = self.create_publisher(MarkerArray, "/nidar/lidar_contacts", QOS_RELIABLE)
        self.create_subscription(TwistWithCovarianceStamped, g("vo_topic"), self.on_vo, QOS_SENSOR)
        self.pose_map_pub = self.create_publisher(PoseStamped, "/nidar/pose_map", 10)
        self.fusion_pub = self.create_publisher(String, "/nidar/fusion/status", QOS_RELIABLE)
        self.sp_pub = self.create_publisher(PositionTarget, "/mavros/setpoint_raw/local", 10)
        self.ev_pub = self.create_publisher(PoseStamped, "/mavros/vision_pose/pose", 10)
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
        # 'done' is confirmed on the SLAM map ALONE: a live scan placed with a transient drift error (flow
        # misses a jolt, fusion catches up ~1 s later) can close a 1 m corridor for one plan.  Overrides
        # that gain no explored area are capped.
        self.want_map_only, self.n_override, self.override_m2 = False, 0, -1.0
        self.align_ok_t = None
        self.n_frontiers, self.explored, self.goals_done, self.goals_failed = 0, 0.0, 0, 0
        self.n_cam, self.unseen = 0, 0.0
        self.log_rows, self.last_check, self.last_status = [], 0.0, 0.0
        self.create_timer(0.05, self.tick)

    # ----------------------------------------------------------------- inputs
    def now(self):
        """Mission clock (s).  Real flight: monotonic wall clock.  Simulation (use_sim_time): the simulator's
        clock, so speeds, timeouts and the flight-time limit stay right when Gazebo runs slower than real time."""
        if self._sim_time:
            return self.get_clock().now().nanoseconds * 1e-9
        return time.monotonic()

    def on_pose(self, m):
        p = m.pose.position
        self.pose = (p.x, p.y, p.z, yaw_from_quat(m.pose.orientation))
        self.pose_msg = m
        self.pose_t = self.now()
        st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        h = self.pose_hist
        if not h or st > h[-1][0]:
            if h:                                                   # unwrapped yaw for interpolation
                yu = h[-1][3] + wrap(self.pose[3] - h[-1][3])
            else:
                yu = self.pose[3]
            h.append((st, p.x, p.y, yu))
            if len(h) > 200:
                del h[:len(h) - 200]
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
            smax = self.g("self_mask_max")
            mins, far = np.full(180, np.inf), np.zeros(180)
            np.minimum.at(mins, b[ok], r[ok])                       # nearest return per bin
            near = ok & (r < smax)
            np.maximum.at(far, b[near], r[near])                    # farthest return of the drone itself
            self.mask_buf.append((mins, far))
            self.mask_n += 1
            if self.mask_n >= 20:
                # the drone itself is near in (nearly) every scan; a wall just beyond self_mask_max (take-off
                # pad in a 1 m corridor: walls 0.5 m away) only dips under it in a few noisy beams -> a
                # median test, so such a wall is NOT masked (it would vanish from the avoidance in flight)
                own = np.median(np.asarray([m for m, _ in self.mask_buf]), axis=0) < smax - 0.03
                acc = np.where(own, np.asarray([f for _, f in self.mask_buf]).max(axis=0), 0.0)
                mk = np.maximum(acc, np.maximum(np.roll(acc, 1), np.roll(acc, -1)))
                self.mask = np.where(mk > 0, mk + 0.03, 0.0)
        if self.mask is not None:
            ok &= r > self.mask[b]
        else:
            ok &= r > self.self_filter                               # fallback: blanket radius
        pts = np.stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])], axis=1)
        body = ~self.fp.contains(pts[:, 0], pts[:, 1])
        self.pts = pts[body]
        dd = np.hypot(self.pts[:, 0], self.pts[:, 1])
        self.clear_r = float(np.partition(dd, 3)[3]) if dd.size >= 4 else float("inf")   # 4th nearest: a
                                                                    # single noisy beam does not stop a turn
        self.wall_dir = local_wall_dir(self.pts[dd < 1.2])
        self.place_scan(m, r, a, ok, body)
        self.lidar_fix()
        self.remember()
        self.last_scan = (r, a, ok)
        self.cover(r, a, ok)
        self.detect_contacts(r, a, ok)
        if len(self.pts):
            i = int(np.argmin(np.hypot(self.pts[:, 0], self.pts[:, 1])))
            self.near = (float(np.hypot(*self.pts[i])), math.degrees(math.atan2(self.pts[i, 1], self.pts[i, 0])))
        else:
            self.near = None
        self.scan_t = self.now()

    def place_scan(self, m, r, a, ok, body):
        """Hits in the PX4 (odom) frame, every beam with the drone pose AT ITS OWN TIME (interpolated
        pose history; LaserScan.time_increment spreads the beams over the sweep).  With the newest pose
        instead, a drone turning at 1 rad/s puts a wall 2 m away 10 cm off -> corridors open and close
        from plan to plan.  scan_pose = pose at the middle of the sweep (coverage, contacts)."""
        h = self.pose_hist
        st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        n = r.size
        ti = m.time_increment if 0.0 < m.time_increment * n < 0.3 else 0.0
        if self.pose is None:
            self.scan_pose, self.pts_odom = None, None
            return
        if len(h) < 2 or not (h[0][0] - 0.05 <= st <= h[-1][0] + 0.2):  # no usable history: newest pose
            x, y, _, yaw = self.pose
            self.scan_pose = self.pose
            c, s_ = math.cos(yaw), math.sin(yaw)
            p = self.pts
            self.pts_odom = np.stack([x + c * p[:, 0] - s_ * p[:, 1], y + s_ * p[:, 0] + c * p[:, 1]], axis=1)
            return
        H = np.asarray(h)
        tb = st + np.arange(n)[ok][body] * ti
        bx, by, byaw = (np.interp(tb, H[:, 0], H[:, k]) for k in (1, 2, 3))
        tm = st + 0.5 * n * ti
        self.scan_pose = (float(np.interp(tm, H[:, 0], H[:, 1])), float(np.interp(tm, H[:, 0], H[:, 2])),
                          self.pose[2], wrap(float(np.interp(tm, H[:, 0], H[:, 3]))))
        rr, aa = r[ok][body], a[ok][body]
        self.pts_odom = np.stack([bx + rr * np.cos(aa + byaw), by + rr * np.sin(aa + byaw)], axis=1)

    # ------------------------------------------------------------ drift fusion
    def lidar_fix(self):
        """Match the current scan to the SLAM map -> map pose of the drone -> drift filter."""
        now = self.now()
        if (not self.g("fusion") or self.map is None or self.scan_pose is None or self.pts_odom is None
                or now - self.match_t < 1.0 / self.g("match_rate")):
            return
        if not (self.df.ready or self.T is not None):
            return
        self.match_t = now
        m = self.map
        if self.field[0] is not m:
            i = m.info
            occ = np.asarray(m.data, dtype=np.int8).reshape(i.height, i.width) >= 65
            self.field = (m, LikelihoodField(occ, i.resolution, i.origin.position.x, i.origin.position.y)
                          if occ.sum() >= 50 else None)
        field = self.field[1]
        if field is None:
            return
        x, y, _, yaw = self.scan_pose
        c, s_ = math.cos(yaw), math.sin(yaw)
        d = self.pts_odom - np.array([x, y])
        body = np.stack([c * d[:, 0] + s_ * d[:, 1], -s_ * d[:, 0] + c * d[:, 1]], axis=1)
        guess = (self.df.predicted_map_pose((x, y, yaw)) if self.df.ready
                 else (*T_apply(self.T, x, y), yaw + self.T[2]))
        res = match_scan(field, body, guess)
        if res.ok:
            self.n_match += 1
            self.df.update_map_pose(now, (x, y, yaw), res.pose, res.cov)
        else:
            self.n_match_fail += 1

    def on_vo(self, m: TwistWithCovarianceStamped):
        """Stereo visual odometry (true body velocity) vs PX4's flow velocity -> drift rate."""
        if not self.g("fusion") or not self.df.ready or len(self.pose_hist) < 3 or self.pose is None:
            return
        h = self.pose_hist
        t1 = h[-1][0]
        j = len(h) - 2
        while j > 0 and t1 - h[j][0] < 0.15:
            j -= 1
        dt = t1 - h[j][0]
        if dt < 0.03:
            return
        v_odom = ((h[-1][1] - h[j][1]) / dt, (h[-1][2] - h[j][2]) / dt)
        v = m.twist.twist.linear
        sig = math.sqrt(max(m.twist.covariance[0], 1e-6))
        self.df.update_velocity(self.now(), v_odom, self.pose[3], (v.x, v.y), sigma=sig)

    def scan_in_map(self, max_r=6.0):
        """Current scan hits (< max_r from the drone) in the map frame."""
        if self.pts_odom is None or self.T is None or self.scan_pose is None:
            return np.zeros((0, 2))
        p = self.pts_odom
        p = p[np.hypot(p[:, 0] - self.scan_pose[0], p[:, 1] - self.scan_pose[1]) < max_r]
        c, s_ = math.cos(self.T[2]), math.sin(self.T[2])
        return np.stack([self.T[0] + c * p[:, 0] - s_ * p[:, 1], self.T[1] + s_ * p[:, 0] + c * p[:, 1]], axis=1)

    def remember(self):
        """Obstacle memory: lidar hits (< 6 m) in the map frame, 3 per second, kept `obstacle_memory` s."""
        now = self.now()
        if self.T is None or self.pose is None or self.home is None or now - self.mem_t < 0.33:
            return
        if self.pose[2] - self.home[2] < self.avoid_min_alt:        # on / near the floor: legs, floor
            return
        self.mem_t = now
        pm = self.scan_in_map()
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
        sel = np.abs(rel) < math.radians(g("camera_fov_deg") / 2 - g("cover_margin_deg"))
        if not sel.any():
            return
        crange = g("camera_range")
        L = np.where(ok, np.minimum(r, crange), crange)[sel]
        x, y, _, yaw = self.scan_pose or self.pose
        rx, ry = self.to_map(x, y)
        ang = a[sel] + yaw + self.T[2]
        d = np.arange(self.cam_min, crange, 0.05)
        vis = d[None, :] < L[:, None]
        X = (rx + np.cos(ang)[:, None] * d)[vis]
        Y = (ry + np.sin(ang)[:, None] * d)[vis]
        ix = np.floor((X - self.cov_o[0]) / 0.05).astype(np.int64)
        iy = np.floor((Y - self.cov_o[1]) / 0.05).astype(np.int64)
        k = (ix >= 0) & (ix < self.cov.shape[1]) & (iy >= 0) & (iy < self.cov.shape[0])
        self.cov[iy[k], ix[k]] = True
        self.check_contacts(r, a, ok, (rx, ry), yaw + self.T[2])
        self.update_gaze(r, a, ok, rx, ry, yaw + self.T[2], now)

    def update_gaze(self, r, a, ok, rx, ry, myaw, now):
        """Where should the camera look while flying?  Every lidar beam (360 deg) shows how far the
        camera could see the floor in that direction; count the floor cells there the camera has NOT
        seen yet, sum them over a camera-FOV window for every 10 deg heading -> best heading (map frame).
        Small turns preferred, the current gaze kept unless another heading is clearly better."""
        g = self.g
        if not g("gaze") or self.phase != "EXPLORE":
            self.gaze = None
            return
        tgt = self.candidate_target(rx, ry, now)
        self.gaze_cand = tgt is not None
        if tgt is not None:                                               # a partly seen survivor first
            self.gaze = (wrap(math.atan2(tgt[1] - ry, tgt[0] - rx) - g("camera_yaw")), now)
            self.attn_t = now
            return
        crange = g("camera_range")
        n = r.size
        idx = np.unique(np.linspace(0, n - 1, min(n, 360)).astype(np.int64))
        rr, aa, oo = r[idx], a[idx], ok[idx]
        L = np.where(oo, np.minimum(rr, crange), crange) - 0.10
        d = np.arange(self.cam_min, crange, 0.05)
        ang = aa + myaw
        X = rx + np.cos(ang)[:, None] * d
        Y = ry + np.sin(ang)[:, None] * d
        ix = np.floor((X - self.cov_o[0]) / 0.05).astype(np.int64)
        iy = np.floor((Y - self.cov_o[1]) / 0.05).astype(np.int64)
        H, W = self.cov.shape
        inside = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        inside &= (X - self.home_map[0]) ** 2 + (Y - self.home_map[1]) ** 2 <= self.fence ** 2
        uns = (d[None, :] < L[:, None]) & inside & ~self.cov[iy.clip(0, H - 1), ix.clip(0, W - 1)]
        # a beam at range d covers an arc ~ d * dtheta wide: weight by range -> area (m2)
        dth = 2 * math.pi / len(idx)
        area = (uns * (d[None, :] * dth * 0.05)).sum(axis=1)
        cand = np.radians(np.arange(-180.0, 180.0, 10.0))                 # camera heading, body frame
        half = math.radians(g("camera_fov_deg") / 2 - g("cover_margin_deg"))
        rel = np.abs(np.mod(aa[None, :] - cand[:, None] + math.pi, 2 * math.pi) - math.pi)
        score = (rel < half).astype(np.float64) @ area                    # m2 unseen per heading
        cam = g("camera_yaw")
        turn = np.abs(np.mod(cand - cam + math.pi, 2 * math.pi) - math.pi)
        value = score - 0.05 * turn                                       # 0.05 m2 per rad of turn
        k = int(np.argmax(value))
        if self.gaze is not None and now - self.gaze[1] < 1.0:            # hysteresis: keep the current
            prev = np.mod(self.gaze[0] - myaw + cam + math.pi, 2 * math.pi) - math.pi
            j = int(np.argmin(np.abs(np.mod(cand - prev + math.pi, 2 * math.pi) - math.pi)))
            if score[j] >= g("gaze_min_area") and value[j] >= 0.7 * value[k]:
                k = j
        if score[k] < g("gaze_min_area"):
            self.gaze = None
            return
        self.gaze = (wrap(myaw + cand[k] - cam), now)                    # drone yaw, map frame

    def on_candidates(self, m):
        self.cands = [(ps.position.x, ps.position.y) for ps in m.poses]
        self.cands_t = self.now()

    def candidate_target(self, rx, ry, now):
        """Nearest fresh survivor candidate worth a look (not a confirmed survivor, in range, not already
        looked at for candidate_hold_s), else None."""
        g = self.g
        if not g("candidate_look") or not self.cands or now - self.cands_t > 1.0:
            return None
        self.attn = [a for a in self.attn if now - a[2] < 30.0]
        best = None
        for c in self.cands:
            dist = math.hypot(c[0] - rx, c[1] - ry)
            if dist > g("candidate_range") or any(
                    math.hypot(sv["x"] - c[0], sv["y"] - c[1]) < g("survivor_merge") for sv in self.survivors):
                continue
            a = next((a for a in self.attn if math.hypot(a[0] - c[0], a[1] - c[1]) < 0.6), None)
            if a is None:
                a = [c[0], c[1], now]
                self.attn.append(a)
                self.get_logger().info(f"survivor candidate at map ({c[0]:.2f}, {c[1]:.2f}), {dist:.1f} m: "
                                       "camera on it until confirmed")
            if now - a[2] > g("candidate_hold_s"):
                continue
            if best is None or dist < best[0]:
                best = (dist, c)
        return None if best is None else best[1]

    def gaze_yaw(self):
        """Gaze heading in PX4's frame, or None."""
        if self.gaze is None or self.phase != "EXPLORE" or self.T is None or self.now() - self.gaze[1] > 1.0:
            return None
        return wrap(self.gaze[0] - self.T[2])

    def unseen_near(self, xy, rad=0.5):
        """Fraction of the SLAM-free floor within rad of xy that the camera has not seen."""
        if self.cov is None or self.map is None:
            return 1.0
        i = self.map.info
        free = np.asarray(self.map.data, dtype=np.int8).reshape(i.height, i.width)
        xs = np.arange(xy[0] - rad, xy[0] + rad, 0.05) + 0.025
        ys = np.arange(xy[1] - rad, xy[1] + rad, 0.05) + 0.025
        X, Y = np.meshgrid(xs, ys)
        m = (X - xy[0]) ** 2 + (Y - xy[1]) ** 2 <= rad * rad
        X, Y = X[m], Y[m]
        fc = np.floor((X - i.origin.position.x) / i.resolution).astype(np.int64)
        fr = np.floor((Y - i.origin.position.y) / i.resolution).astype(np.int64)
        okm = (fc >= 0) & (fc < i.width) & (fr >= 0) & (fr < i.height)
        isfree = np.zeros(X.shape, bool)
        isfree[okm] = free[fr[okm], fc[okm]] == 0
        if not isfree.any():
            return 0.0
        cx = np.floor((X - self.cov_o[0]) / 0.05).astype(np.int64)
        cy = np.floor((Y - self.cov_o[1]) / 0.05).astype(np.int64)
        H, W = self.cov.shape
        okc = (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)
        seen = np.zeros(X.shape, bool)
        seen[okc] = self.cov[cy[okc], cx[okc]]
        return float((isfree & ~seen).sum()) / float(isfree.sum())

    # ------------------------------------------------------------ lidar contacts
    def occ_grid(self):
        """SLAM map as a bool occupancy grid (cached per map message)."""
        m = self.map
        if m is None:
            return None
        if self.occ_cache[0] is not m:
            i = m.info
            occ = np.asarray(m.data, dtype=np.int8).reshape(i.height, i.width) >= 65
            self.occ_cache = (m, (occ, i.resolution, i.origin.position.x, i.origin.position.y))
        return self.occ_cache[1]

    def detect_contacts(self, r, a, ok):
        """Free-standing person-sized blobs in the scan (360 deg) -> contacts the camera must check."""
        now = self.now()
        if (not self.g("contacts") or self.cov is None or self.phase != "EXPLORE" or self.T is None
                or self.pose is None or now - self.blob_t < 0.2):           # (no camera: nothing to check)
            return
        self.blob_t = now
        blobs = find_blobs(r, a, ok, self.blob_p)
        if not blobs:
            self.contacts.add([], now)
            return
        x, y, _, yaw = self.scan_pose or self.pose
        rx, ry = self.to_map(x, y)
        c, s_ = math.cos(yaw + self.T[2]), math.sin(yaw + self.T[2])
        bm = [(rx + c * bx - s_ * by, ry + s_ * bx + c * by, w) for bx, by, w in blobs]
        bm = [b for b in bm if math.dist(b[:2], self.home_map) <= self.fence]
        for ct in self.contacts.add(bm, now):
            grid = self.occ_grid()
            mem = np.concatenate([q for _, q in self.mem]) if self.mem else None
            ext = structure_extent(*grid, (ct.x, ct.y), extra=mem) if grid is not None else 0.0
            if self.contacts.promote(ct, ext):
                self.get_logger().info(f"lidar contact L{ct.id} at map ({ct.x:.2f}, {ct.y:.2f}), "
                                       f"{ct.width:.2f} m wide - the camera will look at it")
                self.match_survivors()

    def contact_visible(self, ct, r, a, ok, robot, ryaw):
        """(distance, bearing in the body frame, line of sight) of a contact from the drone now."""
        dx, dy = ct.x - robot[0], ct.y - robot[1]
        dist = math.hypot(dx, dy)
        b = wrap(math.atan2(dy, dx) - ryaw)
        near = ok & (np.abs(np.mod(a - b + math.pi, 2 * math.pi) - math.pi) < math.radians(3.0))
        los = (not near.any()) or float(r[near].min()) > dist - 0.45
        return dist, b, los

    def check_contacts(self, r, a, ok, robot, ryaw):
        """Called with every coverage update (5 Hz): contacts in the inner camera FOV, in range and in
        line of sight accumulate 'seen' time -> checked."""
        pend = self.contacts.pending()
        if not pend:
            return
        half = math.radians(self.g("camera_fov_deg") / 2 - self.g("cover_margin_deg"))
        for ct in pend:
            dist, b, los = self.contact_visible(ct, r, a, ok, robot, ryaw)
            rel = wrap(b - self.g("camera_yaw"))
            if abs(rel) < half and 0.8 * self.cam_min <= dist <= self.g("contact_range") and los:
                ct.seen_s += 0.2
                if ct.seen_s >= self.g("contact_check_s"):
                    ct.state = "checked"
                    self.match_survivors()
                    self.get_logger().info(f"lidar contact L{ct.id} checked by the camera from {dist:.1f} m"
                                           + (" - SURVIVOR" if ct.state == "survivor" else ""))

    def contact_at(self, xy):
        if xy is None:
            return None
        for c in self.contacts.pending():
            if math.hypot(c.x - xy[0], c.y - xy[1]) < 0.3:
                return c
        return None

    def contact_in_reach(self):
        """A contact the camera can check from HERE by turning (in range, line of sight)."""
        if not self.g("contacts") or self.last_scan is None or self.T is None or self.pose is None:
            return None
        r, a, ok = self.last_scan
        x, y, _, yaw = self.scan_pose or self.pose
        robot, ryaw = self.to_map(x, y), yaw + self.T[2]
        for ct in self.contacts.pending():
            if ct.looks >= int(self.g("contact_max_looks")):
                continue
            dist, _, los = self.contact_visible(ct, r, a, ok, robot, ryaw)
            if 0.9 * self.cam_min <= dist <= self.g("contact_range") and los:
                return ct
        return None

    def on_survivors(self, m):
        self.survivors = [{"id": s.id, "x": s.position.x, "y": s.position.y, "cell": s.grid_cell,
                           "conf": s.confidence} for s in m.survivors]
        self.match_survivors()

    def match_survivors(self):
        for ct in self.contacts.listed():
            if ct.state in ("look", "checked", "unreachable") and any(
                    math.hypot(sv["x"] - ct.x, sv["y"] - ct.y) < self.g("survivor_merge") for sv in self.survivors):
                ct.state = "survivor"

    def contact_dicts(self):
        return [{"id": c.id, "x": c.x, "y": c.y, "state": c.state} for c in self.contacts.listed()]

    def publish_contacts(self):
        mk = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        col = {"look": (1.0, 0.55, 0.0), "checked": (0.6, 0.6, 0.6), "survivor": (0.1, 0.75, 0.1),
               "unreachable": (1.0, 0.8, 0.0)}
        for c in self.contacts.listed():
            m = Marker()
            m.header.stamp, m.header.frame_id = stamp, "map"
            m.ns, m.id, m.type, m.action = c.state, c.id, Marker.CYLINDER, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = c.x, c.y, 0.4
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = max(0.2, c.width)
            m.scale.z = 0.8
            m.color.r, m.color.g, m.color.b = col.get(c.state, (0.6, 0.6, 0.6))
            m.color.a = 0.8
            m.text = f"L{c.id}"
            mk.markers.append(m)
        self.contact_pub.publish(mk)

    def scan_ok(self, max_age=0.5):
        return self.pts is not None and self.now() - self.scan_t < max_age

    def flow_ok(self):
        e = self.est
        return (e is not None and e.pos_horiz_rel_status_flag and e.velocity_horiz_status_flag
                and self.pose is not None and self.now() - self.pose_t < 0.5)

    def flow_lost(self):
        """PX4's flow position really gone: EKF flags down, or no pose for 0.5 s while THIS loop was
        running.  A pose that is only late because our own loop stalled (heavy planning, CPU spike) is
        not PX4's fault: those are counted and logged, the flight goes on (3 s hard limit)."""
        e = self.est
        if e is None or not (e.pos_horiz_rel_status_flag and e.velocity_horiz_status_flag) or self.pose is None:
            return True
        age = self.now() - self.pose_t
        if age < 0.5:
            return False
        if self.stall > 0.25 and age < 3.0:
            return False
        return True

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

    def fused_T(self):
        """The drift correction to follow: the fusion filter while lidar / VO keep it fresh, else
        slam_toolbox's map->odom."""
        Ts = self.slam_T()
        now = self.now()
        if Ts is not None and self.g("fusion"):
            if self.slam_last is None or any(abs(a - b) > 1e-4 for a, b in zip(Ts, self.slam_last)):
                self.slam_last = Ts                                 # slam_toolbox moved its correction
                self.df.update_slam(now, Ts)
        df = self.df
        if self.g("fusion") and df.ready and (now - df.last_lidar_t < 2.0 or now - df.last_vo_t < 1.0):
            df.predict(now)
            return df.T
        return Ts

    def update_T(self, dt):
        """Follow the drift correction at a bounded rate; ignore short glitches."""
        Ts = self.fused_T()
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
                self.get_logger().warn(f"drift correction jumped {e:.2f} m / {math.degrees(ea):.0f} deg - holding off")
            if self.now() - self.jump_since < self.g("drift_jump_accept"):
                return
        else:
            self.jump_since = None
        step = min(e, self.g("drift_rate") * dt)
        k = step / e if e > 1e-6 else 0.0
        ya = max(-self.g("drift_yaw_rate") * dt, min(self.g("drift_yaw_rate") * dt, ea))
        self.T = (self.T[0] + ex * k, self.T[1] + ey * k, self.T[2] + ya)

    def send_ev_yaw(self):
        """PX4 heading corrected by the drift filter -> /mavros/vision_pose/pose (EKF2 EV yaw)."""
        m = getattr(self, "pose_msg", None)
        if not self.g("ev_yaw") or m is None or self.T is None or self.jump_since is not None:
            return
        a = self.T[2]
        c, s = math.cos(a / 2), math.sin(a / 2)                     # q_map = Rz(T_yaw) * q_px4
        q = m.pose.orientation
        ps = PoseStamped()
        ps.header.stamp, ps.header.frame_id = m.header.stamp, "map"
        ps.pose.position = m.pose.position
        ps.pose.orientation.w = c * q.w - s * q.z
        ps.pose.orientation.x = c * q.x - s * q.y
        ps.pose.orientation.y = c * q.y + s * q.x
        ps.pose.orientation.z = c * q.z + s * q.w
        self.ev_pub.publish(ps)

    def to_map(self, x, y):
        return T_apply(self.T, x, y)

    def to_px4(self, x, y):
        return T_inv(self.T, x, y)

    # ---------------------------------------------------------------- planning (thread)
    def request_plan(self, kind, map_only=False):
        """map_only: plan on the SLAM map alone (no live / remembered lidar hits) - last resort for the way
        home; the braking still guards the real walls."""
        if self.planning or self.map is None or self.T is None or self.pose is None:
            return
        m = self.map
        x, y, _, yaw = self.pose
        rx, ry = self.to_map(x, y)
        ryaw = yaw + self.T[2]
        obs = []
        if self.scan_ok() and len(self.pts) and not map_only:                       # live lidar -> map frame obstacles
            obs.append(self.scan_in_map())
        if not map_only:
            obs += [q for _, q in self.mem]                         # + remembered hits (thin walls)
        obs = np.concatenate(obs) if obs else None
        seen = (self.cov.copy(), self.cov_o[0], self.cov_o[1], 0.05) if self.cov is not None else None
        conts = [(c.x, c.y) for c in self.contacts.pending() if c.looks < int(self.g("contact_max_looks"))]
        self.planning, self.last_plan_t = True, self.now()

        def work():
            try:
                i = m.info
                gm = self.ex.grid(np.asarray(m.data, dtype=np.int8), i.width, i.height, i.resolution, i.origin.position.x, i.origin.position.y)
                t0 = time.monotonic()
                if kind == "explore":
                    res = self.ex.plan(gm, (rx, ry), ryaw, obs, seen, conts)
                else:
                    res = self.ex.plan_to(gm, (rx, ry), self.home_map[:2], obs)
                res.kind, res.ms, res.map_only = kind, (time.monotonic() - t0) * 1000, map_only
                dbg = os.environ.get("NIDAR_EXPLORE_DEBUG")
                if dbg:                                             # offline analysis of every plan
                    np.savez_compressed(os.path.join(dbg, f"plan_{time.monotonic():.2f}.npz"),
                                        occ=gm.occ, free=gm.free, unk=gm.unk, res=gm.res, ox=gm.ox, oy=gm.oy,
                                        robot=(rx, ry), path=np.asarray(res.path), status=res.status,
                                        obs=obs if obs is not None else np.zeros((0, 2)),
                                        blacklist=np.asarray(self.ex.blacklist).reshape(-1, 2),
                                        n_frontiers=res.n_frontiers, kind=kind, yaw=ryaw,
                                        seen=seen[0] if seen is not None else np.zeros((1, 1), bool),
                                        seen_o=(seen[1], seen[2]) if seen is not None else (0.0, 0.0))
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

    def turn_ok(self):
        """Room to turn: every lidar return >= turn_clear from the drone centre (hysteresis turn_hyst while
        a turn is under way).  No fresh scan = no turning."""
        c = self.clear_r if self.scan_ok() else None
        if c is None:
            self.turn_allowed = False
        else:
            self.turn_allowed = c >= self.g("turn_clear") - (self.g("turn_hyst") if self.turn_allowed else 0.0)
        return self.turn_allowed

    def turn_towards(self, yaw_goal, dt):
        """Yaw setpoint towards yaw_goal at yaw_rate - only with room to turn (turn_ok).  Without room the
        heading is held where the drone IS (the setpoint may lead it), or squared up to the nearby walls
        (that turn only shrinks the X frame's sideways reach).  -> remaining heading error (rad)."""
        step = self.yaw_rate * dt
        if self.turn_ok():
            dyaw = wrap(yaw_goal - self.yaw_sp)
            self.yaw_sp = wrap(self.yaw_sp + max(-step, min(step, dyaw)))
            self.turn_frozen = False
            return abs(wrap(yaw_goal - self.pose[3]))
        if not self.turn_frozen:
            self.turn_frozen = True
            if abs(wrap(self.yaw_sp - self.pose[3])) > math.radians(2):
                self.yaw_sp = self.pose[3]
            self.get_logger().info(f"no room to turn (nearest wall {self.clear_r:.2f} m < "
                                   f"{self.g('turn_clear'):.2f}) - heading held / squared to the walls",
                                   throttle_duration_sec=10.0)
        self.square_up(dt)
        return abs(wrap(yaw_goal - self.pose[3]))

    def square_up(self, dt):
        """No room to turn: slowly square the X frame up to the nearby walls (that turn only shrinks its
        sideways reach); nothing to do with room around the drone."""
        if self.turn_ok():
            return
        step = self.yaw_rate * dt
        wd = self.wall_dir
        if wd is not None and abs(wd) > math.radians(self.g("square_min")):
            if abs(wd) > math.radians(40):                          # ~45 deg off: either way shrinks the
                wd = math.copysign(abs(wd), self.align_sign)        # reach - keep the way already chosen
            self.align_sign = math.copysign(1.0, wd)
            dyaw = wrap(self.pose[3] + wd - self.yaw_sp)
            sq = 0.5 * step                                         # slowly: yaw drifts the flow estimate
            self.yaw_sp = wrap(self.yaw_sp + max(-sq, min(sq, dyaw)))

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
            gz = self.gaze_yaw() if self.look is None else None
            if gz is not None:                                      # waiting for a plan: look around
                self.turn_towards(gz, dt)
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
        corner = abs(wrap(P.heading(self.s + 0.3, self.s + 0.6) - P.heading(self.s, self.s + 0.3))) > self.turn_first
        if corner:
            spd = min(spd, 0.15)                                    # corner ahead
        # slow into the goal: to a stop only where the camera has to look (frontier goals are replaced
        # by the next plan on the way - replanned every replan_period s)
        spd = min(spd, max(0.04 if (self.cur_look is not None or self.phase != "EXPLORE") else 0.20, rem / 0.6))
        if self.phase == "EXPLORE" and self.now() - self.attn_t < 0.5:
            spd = min(spd, self.g("candidate_speed"))               # a survivor candidate in view
        gz = self.gaze_yaw() if (self.g("gaze_fly") or self.gaze_cand) else None
        if gz is not None:                                          # camera on a candidate / unseen floor;
            self.turn_towards(gz, dt)                               # the 360 deg lidar guards every direction
        elif not self.face:
            self.square_up(dt)                                      # heading held while flying
        else:
            hx, hy = self.to_px4(*P.at(self.s + 0.4))
            if math.hypot(hx - x, hy - y) > 0.15:
                want = math.atan2(hy - y, hx - x)                   # nose (camera) along the path - into
                if (self.face_goal is None                          # the room when it flies into one
                        or abs(wrap(want - self.face_goal)) > math.radians(self.g("face_deadband"))):
                    self.face_goal = want                           # small changes: keep the heading
                err = self.turn_towards(self.face_goal, dt)
                if err > math.radians(8) and self.turn_allowed:
                    spd = 0.0                                       # STOP and turn in place, then fly (no room to
                                                                    # turn: fly on with this heading)
        if (not self.turn_allowed and self.wall_dir is not None
                and abs(self.wall_dir) > math.radians(self.g("square_hold"))):
            spd = 0.0                                               # square up first (the heading code
                                                                    # above squares it while frozen)
        bx, by = self.to_px4(*P.at(self.s))
        nx, ny = self.to_px4(*P.at(self.s + 0.05))
        ux, uy = nx - bx, ny - by
        n = math.hypot(ux, uy)
        ux, uy = (ux / n, uy / n) if n > 1e-6 else (0.0, 0.0)
        lag = math.hypot(bx - x, by - y)
        lag_sp = math.hypot(bx + self.off[0] - x, by + self.off[1] - y)     # to the setpoint PX4 flies to
        if lag > self.leash or (corner and lag_sp > self.g("corner_leash")):
            spd = 0.0                                               # drone behind: let it catch up (at a
                                                                    # corner: reach it first, no cutting)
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
        gap = now - self.tick_t if self.tick_t else 0.05
        self.tick_t = now
        self.stall = gap if gap > 0.25 else (self.stall if now - self.stall_t < 1.0 else 0.0)
        if gap > 0.25:
            self.stall_t, self.n_stall = now, self.n_stall + 1
            self.get_logger().warn(f"control loop stalled {gap:.2f} s (CPU) - pose age "
                                   f"{now - self.pose_t:.2f} s", throttle_duration_sec=2.0)
        st, pose = self.state, self.pose
        dt = 0.05
        self.update_T(dt)
        self.send_ev_yaw()
        self.publish_pose_map()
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
        if self.flow_lost():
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

    def return_estimate(self):
        """s to fly home and land: |dx| + |dy| on the map (corridors, rooms) at return_speed + land_time."""
        mx, my = self.to_map(self.pose[0], self.pose[1])
        d = abs(mx - self.home_map[0]) + abs(my - self.home_map[1])
        return d / self.g("return_speed") + self.g("land_time")

    def step_explore(self, now, dt, el):
        if el > self.explore_time:
            return self.begin_return(f"exploration time ({self.explore_time:.0f} s) used up - returning home")
        if el + self.return_estimate() > self.timeout - self.g("time_reserve"):
            return self.begin_return(f"flight time: {el:.0f} s flown, ~{self.return_estimate():.0f} s needed to get "
                                     f"home and land inside {self.timeout:.0f} s - returning home")
        if self.battery_low():
            return self.begin_return("battery low - returning home")
        if self.look is None:
            ct = self.contact_in_reach()
            if ct is not None:                                      # lidar contact (behind / beside the
                ct.looks += 1                                       # camera): turn and look at it now
                self.look, self.look_contact, self.look_t0 = ((ct.x, ct.y), now), ct, now
                self.get_logger().info(f"turning the camera to lidar contact L{ct.id}")
                self.clear_path()
        if self.look is not None:                                   # camera goal reached: look into it
            (lx, ly), t0 = self.look
            self.hold(dt)
            x, y = self.pose[0], self.pose[1]
            px, py = self.to_px4(lx, ly)
            herr = self.turn_towards(math.atan2(py - y, px - x), dt)
            lc = self.look_contact
            if herr > math.radians(10):
                self.look = ((lx, ly), now)                         # hold time counts once facing it
                t0 = now
            held = now - t0 > self.g("look_hold")                   # facing it for look_hold s
            checked = lc is not None and lc.state != "look" and now - t0 > 0.5   # contact already decided
            if held or checked or now - self.look_t0 > 10.0:        # 10 s: could not turn there
                if lc is not None and lc.state == "look" and lc.looks >= int(self.g("contact_max_looks")):
                    lc.state = "unreachable"
                    self.get_logger().warn(f"lidar contact L{lc.id}: camera could not get a clear view")
                self.look, self.look_contact = None, None
                self.take_plan()
                self.request_plan("explore")
            return
        res = self.take_plan()
        if res is not None and res.kind == "explore":
            self.n_frontiers, self.explored = res.n_frontiers, res.explored_m2
            if res.status == "GOAL" and any(math.dist(res.goal, b) < self.ex.p.blacklist_radius
                                            for b in self.ex.blacklist):
                res = None                                          # planned before that goal was given up
                self.get_logger().info("plan pointed at a given-up goal - replanning", throttle_duration_sec=5.0)
                self.last_plan_t = -1e9                             # replan now, don't wait replan_period
        if res is not None and res.kind == "explore":
            if res.status == "GOAL":
                if getattr(res, "map_only", False):
                    if res.explored_m2 > self.override_m2 + 1.0:
                        self.n_override, self.override_m2 = 0, res.explored_m2
                    self.n_override += 1
                    self.get_logger().warn(
                        f"live scan said nothing is reachable, the SLAM map has a goal - going on "
                        f"(override {self.n_override}/{int(self.g('done_overrides'))})")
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
                self.cur_contact = res.contact
                self.n_cam, self.unseen = res.n_cam, res.unseen_m2
            elif res.status == "DONE":
                self.clear_path()
                self.done_count += 1
                if self.done_count == 1 and self.mem:               # remembered hits carry old drift
                    self.mem = []                                   # errors and can close a 1 m corridor:
                    self.get_logger().info("no goal left - re-checking with a fresh scan only")
                if self.done_count >= int(self.g("done_confirm")) and not res.map_only \
                        and self.n_override < int(self.g("done_overrides")):
                    self.want_map_only, self.last_plan_t = True, -1e9   # confirm on the SLAM map alone
                    return
                if self.done_count >= int(self.g("done_confirm")):
                    if res.blocked:
                        self.get_logger().warn(
                            f"{len(res.blocked)} frontier(s) left that no path with plan_r_hard {self.g('plan_r_hard'):.2f} m "
                            f"reaches (too narrow / closed): " + ", ".join(f"({x:.1f}, {y:.1f})" for x, y in res.blocked[:8]))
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
                self.request_plan("explore", map_only=self.want_map_only)
                self.want_map_only = False
        if not self.map_ok():                                       # map stale: hold, don't fly blind
            self.clear_path()
        out = self.follow(dt)
        if out == "arrived" and self.path:
            self.ex.give_up(self.path[-1])                          # reached: never pick this spot again
            if (self.cur_look is not None and self.cur_contact is None
                    and self.unseen_near(self.cur_look) < 0.2):     # the gaze saw it on the way in
                self.cur_look = None
            if (self.cur_look is not None and self.cur_contact is None
                    and math.dist(self.cur_look, self.to_map(*self.pose[:2])) < 0.6):
                self.cur_look = None            # flew INTO the unseen patch (no turnable viewpoint): the
                                                # camera swept it on the way in; the idle gaze does the rest
            if self.cur_look is not None:                           # camera goal: turn and look first
                self.look, self.cur_look, self.look_t0 = (self.cur_look, now), None, now
                self.look_contact = self.contact_at(self.cur_contact)
                if self.look_contact is not None:
                    self.look_contact.looks += 1
                self.cur_contact = None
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
        ct = self.contact_at(self.cur_contact)
        if ct is not None:
            ct.looks += 1
            if ct.state == "look" and ct.looks >= int(self.g("contact_max_looks")):
                ct.state = "unreachable"
        self.cur_contact = None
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
            if self.nostart_since is not None and now - self.nostart_since > 30.0:
                return self.land("no path home for 30 s (fresh scan, then SLAM map only) - landing here")
        if now - self.last_plan_t > 2.0 * self.g("replan_period") and self.map_ok():
            ns = now - self.nostart_since if self.nostart_since is not None else 0.0
            if 3.0 < ns < 3.5 and self.mem:
                self.mem = []                                       # old hits can close a 1 m corridor
                self.get_logger().warn("no path home - retrying with a fresh lidar scan only")
            if ns > 8.0:
                self.get_logger().warn("no path home with the live scan - planning on the SLAM map only",
                                       throttle_duration_sec=10.0)
            self.request_plan("home", map_only=ns > 8.0)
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
                and self.map_ok() and self.mask is not None and now - self.t_phase > 3.0)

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

    def publish_pose_map(self):
        """Drone pose in the map frame with the APPLIED drift correction (what the plans and setpoints use)."""
        if self.T is None or self.pose is None:
            return
        x, y, z, yaw = self.pose
        mx, my = self.to_map(x, y)
        ps = PoseStamped()
        ps.header.stamp, ps.header.frame_id = self.get_clock().now().to_msg(), "map"
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = mx, my, z
        a = yaw + self.T[2]
        ps.pose.orientation.z, ps.pose.orientation.w = math.sin(a / 2), math.cos(a / 2)
        self.pose_map_pub.publish(ps)

    def fusion_health(self):
        h = self.df.health(self.now())
        h.update(matches=self.n_match, match_fail=self.n_match_fail, fusion=bool(self.g("fusion")))
        return h

    def publish_status(self):
        h = self.fusion_health()
        self.fusion_pub.publish(String(data=json.dumps(h)))
        if self.now() - getattr(self, "fusion_log_t", 0.0) > 10.0 and self.phase != "PREFLIGHT":
            self.fusion_log_t = self.now()
            self.get_logger().info(
                f"drift fusion: lidar fixes {h['lidar']} (rejected {h['lidar_rej']}, matches failed "
                f"{h['match_fail']}), VO {h['vo']} (rejected {h['vo_rej']}), std {h['std_xy'] * 100:.1f} cm / "
                f"{h['std_yaw_deg']:.1f} deg, flow drifting {math.hypot(*h['drift_vel']) * 100:.1f} cm/s, "
                f"correction ({self.T[0]:.2f}, {self.T[1]:.2f}, {math.degrees(self.T[2]):.1f} deg)"
                if self.T is not None else "drift fusion: waiting for SLAM")
        m = MissionStatus()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = "map"
        m.state = STATE_NAME.get(self.phase, self.phase)
        det = getattr(self, "detail", "")
        if self.phase in ("EXPLORE", "RETURN"):
            det = (f"{'returning home' if self.phase == 'RETURN' else 'exploring'}: {self.goals_done} goals, "
                   f"{self.goals_failed} given up, camera: {self.unseen:.1f} m2 unseen in {self.n_cam} places, "
                   f"lidar contacts {len(self.contacts.pending())} to check / {len(self.contacts.listed())}"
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
        m.survivors_found = min(255, len(self.survivors))
        self.status_pub.publish(m)
        self.publish_contacts()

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
        self.write_report()
        self.publish_status()
        raise SystemExit

    def write_report(self):
        """Map with the survivors (and lidar contacts) marked + CSV - for the judges / the debrief."""
        if self.map is None:
            return
        try:
            i = self.map.info
            grid = np.asarray(self.map.data, dtype=np.int8).reshape(i.height, i.width)
            track = [(r[11], r[12]) for r in self.log_rows[::5]]
            cont = self.contact_dicts()
            title = (f"NIDAR exploration {time.strftime('%Y-%m-%d %H:%M')}: {self.explored:.0f} m2, "
                     f"survivors {len(self.survivors)}, lidar contacts {len(cont)}")
            png, csvp = write_report(os.path.expanduser(time.strftime("~/explore_%Y%m%d_%H%M%S")), grid,
                                     i.resolution, i.origin.position.x, i.origin.position.y, self.home_map,
                                     track, self.survivors, cont, title)
            for sv in self.survivors:
                dx, dy = sv["x"] - self.home_map[0], sv["y"] - self.home_map[1]
                self.get_logger().info(f"SURVIVOR #{sv['id']} {sv['cell']}: map ({sv['x']:.2f}, {sv['y']:.2f}), "
                                       f"{math.hypot(dx, dy):.1f} m from take-off")
            for c in cont:
                if c["state"] != "survivor":
                    self.get_logger().info(f"lidar contact L{c['id']} ({c['x']:.2f}, {c['y']:.2f}): {c['state']}")
            self.get_logger().info(f"survivor map: {png}  list: {csvp}")
        except Exception as e:
            self.get_logger().error(f"report failed: {e!r}")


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
