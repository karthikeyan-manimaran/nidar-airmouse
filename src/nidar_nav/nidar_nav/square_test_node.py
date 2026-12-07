#!/usr/bin/env python3
"""Flight test: take off to 1 m, fly a 1 m square on PX4's own (optical-flow) position, land -
with lidar OBSTACLE AVOIDANCE (the reactive layer of the main stack, nidar_nav/reactive.py):
  * braking  - the 0.39 m prop circle is swept along the direction of travel; the drone slows
               and stops `stop_margin` before anything the lidar sees,
  * repulsion - anything closer than `rep_dist` to the prop circle pushes the drone away
               (also while climbing / holding at a corner),
  * blocked   - path blocked: hold position; still blocked after `blocked_timeout` -> land,
  * no lidar  - scan older than 0.5 s: stop advancing; older than 3 s in flight -> land.
LIDAR DRIFT CORRECTION (drift_correct): slam_toolbox runs with PX4's (flow) position as odometry.
  This node publishes odom->base_link from /mavros/local_position/pose; SLAM publishes map->odom,
  which IS the flow drift.  The square's corners are fixed in the map (room) frame at take-off and
  re-projected into PX4's frame every tick, so the drone flies a true square relative to the walls.
  Correction is rate-limited (drift_rate) and capped (drift_max).  PX4's EKF is not touched.

Only MAVROS + this node run (not the autonomy stack), so nothing else commands PX4.

Pilot procedure (RC: CH6 up = Position, middle = Altitude, down = Offboard):
  1. Start:  ~/nidar/scripts/square_test.sh        (prints PRE-FLIGHT checks, then waits)
  2. On the ground, arm in POSITION mode.
  3. Flip CH6 DOWN (Offboard).  The script has been streaming setpoints, so PX4 accepts it:
     climb to `alt`, square (forward, right, back, left of the start heading), return, LAND.
  4. Take over any time: flip CH6 back UP (Position) - the script stops commanding at once.

Automatic abort -> AUTO.LAND: tracking error > max_err, outside the safety box, flow position
invalid, too high, blocked too long, lidar lost, or time-out.  Every sample is logged to ~/square_test_<time>.csv.
"""
import csv
import math
import os
import time

import rclpy
import tf2_ros
from geometry_msgs.msg import TransformStamped
from rclpy.time import Time
from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import EstimatorStatus, PositionTarget, State
from mavros_msgs.srv import CommandBool, SetMode
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, Range

import numpy as np

from .footprint import Footprint
from .reactive import ReactiveParams, reactive_filter
from .ros_util import yaw_from_quat

# position + yaw only (ignore velocity, acceleration, yaw rate)
MASK_POS_YAW = 8 | 16 | 32 | 64 | 128 | 256 | 2048


class SquareTest(Node):
    def __init__(self):
        super().__init__("nidar_square_test")
        d = self.declare_parameter
        d("shape", "square")    # square: fwd, right, back, left (clockwise) | line: fwd `side` m and back, no turns
        d("side", 1.0)          # m
        d("alt", 1.0)           # m above the take-off point
        d("speed", 0.25)        # m/s along the legs
        d("climb_speed", 0.3)   # m/s
        d("corner_hold", 2.0)   # s pause at every corner
        d("turn", True)         # turn RIGHT 90 deg at every corner: always fly nose-first (clockwise square)
        d("yaw_rate", 0.5)      # rad/s (~29 deg/s) for the corner turns
        d("max_err", 0.6)       # m  tracking error -> abort
        d("box_margin", 1.5)    # m  safety box around the square
        d("max_alt", 1.6)       # m  above take-off -> abort
        d("timeout", 120.0)     # s  whole test
        d("auto_arm", False)    # True: the script arms + switches to OFFBOARD itself (not recommended)
        d("dry_run", False)     # bench test: switch OFFBOARD while DISARMED, then back - no flight
        # --- obstacle avoidance (lidar)
        d("avoid", True)
        d("scan_topic", "/scan")
        d("lidar_yaw", math.pi) # rad: S3 triangle -> drone nose means /scan +x points BACKWARDS (see sensors.launch.py)
        d("self_filter", 0.40)  # m, avoidance ignores returns inside the drone's own radius (legs, floor near
                                #    the ground, own arms); anything that close would already be a prop strike
        d("r_swept", 0.44)      # m, drone bubble: X500 V2 + 10" props reach 0.377 m, + 6 cm margin
        d("stop_margin", 0.25)  # m, stop this far before an obstacle (from the prop circle)
        d("rep_dist", 0.35)     # m, repulsion starts at this clearance from the prop circle
        d("rep_speed", 0.25)    # m/s, max push-away speed
        d("blocked_timeout", 15.0)  # s blocked -> land
        d("leash", 0.35)        # m, carrot never runs further than this ahead of the drone
        d("avoid_min_alt", 0.30)  # m above take-off: below this no avoidance (lidar sees legs / floor)
        d("max_push", 0.30)     # m, repulsion may move the target at most this far from the planned point
        d("climb_timeout", 12.0)  # s to reach (alt - 0.2) -> else land
        d("max_yaw_err", 60.0)  # deg heading error for > 2 s -> land
        # --- lidar drift correction (needs slam_toolbox, started by square_test.sh)
        d("drift_correct", True)
        d("drift_rate", 0.10)   # m/s  max speed at which corrections move the targets
        d("drift_max", 0.50)    # m    max total correction (larger = SLAM glitch -> ignored)
        g = lambda n: self.get_parameter(n).value
        self.side, self.alt, self.v, self.vz = g("side"), g("alt"), g("speed"), g("climb_speed")
        self.hold, self.max_err, self.margin = g("corner_hold"), g("max_err"), g("box_margin")
        self.shape = g("shape")
        self.turn, self.yaw_rate = g("turn") and self.shape == "square", g("yaw_rate")
        self.yaw_sp, self.yaw_target = None, None
        self.max_alt, self.timeout = g("max_alt"), g("timeout")
        self.auto_arm, self.dry_run = g("auto_arm"), g("dry_run")
        self.avoid, self.lidar_yaw, self.self_filter = g("avoid"), g("lidar_yaw"), g("self_filter")
        self.blocked_timeout, self.leash = g("blocked_timeout"), g("leash")
        self.avoid_min_alt, self.max_push = g("avoid_min_alt"), g("max_push")
        self.climb_timeout, self.max_yaw_err = g("climb_timeout"), math.radians(g("max_yaw_err"))
        self.yaw_bad_since = None
        self.rp = ReactiveParams(r_swept=g("r_swept"), stop_margin=g("stop_margin"),
                                 rep_dist=g("rep_dist"), rep_speed=g("rep_speed"))
        self.pts, self.scan_t = None, 0.0     # obstacle points, body frame (x fwd, y left)
        self.near = None                      # (range m, bearing deg) of the nearest point
        self.fp = Footprint()                 # X500 V2 + 10" props: drop lidar hits on the drone itself
        self.blocked_since = None
        self.min_clear, self.limited = float("inf"), False
        self.drift_correct, self.drift_rate, self.drift_max = g("drift_correct"), g("drift_rate"), g("drift_max")
        self.wp_map = None            # corners in the SLAM map (room) frame
        self.wp_base = None           # corners in PX4's frame at take-off
        self.drift = (0.0, 0.0)       # current applied correction (m)
        self.drift_log = []
        self.tf_buf = tf2_ros.Buffer()
        self.tf_lis = tf2_ros.TransformListener(self.tf_buf, self, spin_thread=False)
        self.tf_pub = tf2_ros.TransformBroadcaster(self)
        st = TransformStamped()                                   # base_link -> laser (lidar on top, centred)
        st.header.frame_id, st.child_frame_id = "base_link", "laser"
        st.transform.translation.z = 0.08
        st.transform.rotation.z, st.transform.rotation.w = math.sin(self.lidar_yaw / 2), math.cos(self.lidar_yaw / 2)
        st.header.stamp = self.get_clock().now().to_msg()
        self.static_pub = tf2_ros.StaticTransformBroadcaster(self)
        self.static_pub.sendTransform(st)

        self.state, self.pose, self.pose_t = State(), None, 0.0
        self.est, self.rng, self.rng_t = None, None, 0.0
        q = qos_profile_sensor_data       # best-effort: compatible with reliable and best-effort publishers
        self.create_subscription(State, "/mavros/state", self.on_state, q)
        self.create_subscription(PoseStamped, "/mavros/local_position/pose", self.on_pose, q)
        self.create_subscription(EstimatorStatus, "/mavros/estimator_status", self.on_est, q)
        self.create_subscription(Range, "/mavros/distance_sensor/rangefinder_pub", self.on_rng, q)
        if self.avoid:
            self.create_subscription(LaserScan, g("scan_topic"), self.on_scan, q)
        self.sp_pub = self.create_publisher(PositionTarget, "/mavros/setpoint_raw/local", 10)
        self.mode_cli = self.create_client(SetMode, "/mavros/set_mode")
        self.arm_cli = self.create_client(CommandBool, "/mavros/cmd/arming")

        self.phase = "PREFLIGHT"
        self.t_phase = self.now()
        self.t0 = None
        self.home = None              # (x, y, z, yaw) captured when OFFBOARD starts
        self.sp = None                # current carrot (x, y, z)
        self.wp, self.wi = [], 0
        self.leg_err = []
        self.log_rows = []
        self.last_check = 0.0
        self.create_timer(0.05, self.tick)        # 20 Hz setpoint stream (PX4 needs > 2 Hz)

    # ----------------------------------------------------------------- inputs
    def now(self):
        return time.monotonic()

    def on_state(self, m):
        self.state = m

    def on_pose(self, m):
        p = m.pose.position
        self.pose = (p.x, p.y, p.z, yaw_from_quat(m.pose.orientation))
        self.pose_t = self.now()
        t = TransformStamped()                                    # PX4 (flow) odometry -> TF for SLAM
        t.header.stamp = m.header.stamp
        t.header.frame_id, t.child_frame_id = "odom", "base_link"
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = p.x, p.y, p.z
        t.transform.rotation = m.pose.orientation
        self.tf_pub.sendTransform(t)

    def map_odom(self):
        """(dx, dy, dyaw) of map->odom from SLAM = accumulated flow drift; None if SLAM is not up."""
        try:
            tf = self.tf_buf.lookup_transform("map", "odom", Time())
        except Exception:
            return None
        q = tf.transform.rotation
        return tf.transform.translation.x, tf.transform.translation.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    @staticmethod
    def _apply(T, x, y):
        dx, dy, a = T
        return dx + math.cos(a) * x - math.sin(a) * y, dy + math.sin(a) * x + math.cos(a) * y

    @staticmethod
    def _apply_inv(T, x, y):
        dx, dy, a = T
        x, y = x - dx, y - dy
        return math.cos(a) * x + math.sin(a) * y, -math.sin(a) * x + math.cos(a) * y

    def update_drift(self, dt):
        """Re-project the room-fixed corners into PX4's frame; move targets by <= drift_rate."""
        if not self.drift_correct or self.wp_map is None:
            return
        T = self.map_odom()
        if T is None:
            return
        # wanted correction = where the room corner 0 is now in PX4's frame minus where it was at take-off
        x0, y0 = self._apply_inv(T, self.wp_map[0][0], self.wp_map[0][1])
        wx, wy = x0 - self.wp_base[0][0], y0 - self.wp_base[0][1]
        if math.hypot(wx, wy) > self.drift_max:          # SLAM jump / mis-match: don't follow it
            return
        cx, cy = self.drift
        ex, ey = wx - cx, wy - cy
        e = math.hypot(ex, ey)
        step = min(e, self.drift_rate * dt)
        if e > 1e-6:
            cx, cy = cx + ex / e * step, cy + ey / e * step
        self.drift = (cx, cy)
        self.wp = [(bx + cx, by + cy, bz) for bx, by, bz in self.wp_base]

    def on_est(self, m):
        self.est = m

    def on_rng(self, m):
        self.rng, self.rng_t = m.range, self.now()

    def on_scan(self, m: LaserScan):
        r = np.asarray(m.ranges, dtype=np.float64)
        a = m.angle_min + np.arange(r.size) * m.angle_increment + self.lidar_yaw
        ok = np.isfinite(r) & (r > max(self.self_filter, m.range_min)) & (r < min(8.0, m.range_max))
        pts = np.stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])], axis=1)
        self.pts = pts[~self.fp.contains(pts[:, 0], pts[:, 1])]
        if len(self.pts):
            i = int(np.argmin(np.hypot(self.pts[:, 0], self.pts[:, 1])))
            self.near = (float(np.hypot(*self.pts[i])), math.degrees(math.atan2(self.pts[i, 1], self.pts[i, 0])))
        else:
            self.near = None
        self.scan_t = self.now()

    def scan_ok(self, max_age=0.5):
        return self.pts is not None and self.now() - self.scan_t < max_age

    def safe_velocity(self, vx_w, vy_w, yaw):
        """World (ENU) desired horizontal velocity -> obstacle-safe world velocity (brake + repulsion)."""
        if not self.avoid:
            return vx_w, vy_w
        if self.home is not None and self.pose is not None and self.pose[2] - self.home[2] < self.avoid_min_alt:
            self.min_clear, self.limited = float("inf"), False
            return vx_w, vy_w                     # near the ground: lidar sees legs / floor, no avoidance
        if not self.scan_ok():
            return 0.0, 0.0                       # blind: don't move
        c, s = math.cos(yaw), math.sin(yaw)
        bx, by = c * vx_w + s * vy_w, -s * vx_w + c * vy_w          # world -> body
        sx, sy, info = reactive_filter((bx, by), self.pts, self.rp, vmax=max(self.v, self.rp.rep_speed))
        self.min_clear, self.limited = info["min_clear"], info["limited"]
        return c * sx - s * sy, s * sx + c * sy                     # body -> world

    def clamp_to(self, px, py):
        """Keep the target within max_push of the planned point (repulsion can't walk it away)."""
        dx, dy = self.sp[0] - px, self.sp[1] - py
        d = math.hypot(dx, dy)
        if d > self.max_push:
            self.sp = (px + dx / d * self.max_push, py + dy / d * self.max_push, self.sp[2])

    def advance_carrot(self, vx_w, vy_w, dt):
        """Move the carrot with an obstacle-safe velocity, leashed to the drone."""
        x, y, z, yaw = self.pose
        sx, sy = self.safe_velocity(vx_w, vy_w, yaw)
        cx, cy = self.sp[0] + sx * dt, self.sp[1] + sy * dt
        dx, dy = cx - x, cy - y
        d = math.hypot(dx, dy)
        if d > self.leash:                        # don't run away from the drone
            cx, cy = x + dx / d * self.leash, y + dy / d * self.leash
        self.sp = (cx, cy, self.sp[2])
        return math.hypot(sx, sy)

    # ---------------------------------------------------------------- helpers
    def flow_ok(self):
        e = self.est
        return (e is not None and e.pos_horiz_rel_status_flag and e.velocity_horiz_status_flag
                and self.pose is not None and self.now() - self.pose_t < 0.5)

    def range_ok(self):
        return self.rng is not None and self.now() - self.rng_t < 0.5

    def set_mode(self, mode):
        if self.mode_cli.service_is_ready():
            self.mode_cli.call_async(SetMode.Request(custom_mode=mode))

    def send(self, x, y, z, yaw):
        m = PositionTarget()
        m.header.stamp = self.get_clock().now().to_msg()
        m.coordinate_frame = PositionTarget.FRAME_LOCAL_NED   # MAVROS takes ENU values here
        m.type_mask = MASK_POS_YAW
        m.position.x, m.position.y, m.position.z = float(x), float(y), float(z)
        m.yaw = float(math.atan2(math.sin(yaw), math.cos(yaw)))     # wrap to +-pi
        self.sp_pub.publish(m)

    def goto(self, phase):
        self.get_logger().info(f"--> {phase}")
        self.phase, self.t_phase = phase, self.now()

    def abort(self, why):
        self.get_logger().error(f"ABORT: {why} -> AUTO.LAND")
        self.set_mode("AUTO.LAND")
        self.goto("LANDING")

    def build_square(self):
        x0, y0, z0, yaw = self.home
        z = z0 + self.alt
        f = (math.cos(yaw), math.sin(yaw))          # forward of the start heading (ENU)
        r = (math.sin(yaw), -math.cos(yaw))         # right of the start heading
        s = self.side
        pts = [(0, 0), (s, 0), (0, 0)] if self.shape == "line" else \
              [(0, 0), (s, 0), (s, s), (0, s), (0, 0)]   # (forward, right) corners
        self.wp = [(x0 + a * f[0] + b * r[0], y0 + a * f[1] + b * r[1], z) for a, b in pts]

    # ------------------------------------------------------------------- loop
    def tick(self):
        now = self.now()
        st, pose = self.state, self.pose

        if self.phase == "PREFLIGHT":
            if now - self.last_check > 2.0:
                self.last_check = now
                self.preflight_report()
            if pose is not None:
                self.send(pose[0], pose[1], pose[2], pose[3])   # hold where we are (keeps OFFBOARD available)
            if self.dry_run and st.connected and pose is not None and now - self.t_phase > 3.0:
                self.goto("DRYRUN")
            elif st.connected and st.armed and st.mode == "OFFBOARD":
                self.start_flight()
            elif self.auto_arm and st.connected and self.flow_ok() and now - self.t_phase > 3.0:
                self.set_mode("OFFBOARD")
                if self.arm_cli.service_is_ready():
                    self.arm_cli.call_async(CommandBool.Request(value=True))
            return

        if self.phase == "DRYRUN":
            self.send(pose[0], pose[1], pose[2], pose[3])
            dt = now - self.t_phase
            step = getattr(self, "dry_step", 0)
            if step == 0:
                self.get_logger().info("DRY RUN (disarmed): requesting OFFBOARD ...")
                self.set_mode("OFFBOARD")
                self.dry_step = 1
            elif step == 1 and dt > 3.0:
                ok = st.mode == "OFFBOARD"
                self.get_logger().info(f"PX4 mode is now {st.mode}: OFFBOARD {'ACCEPTED - link + setpoints OK' if ok else 'REJECTED'}")
                self.set_mode("POSCTL")
                self.dry_step = 2
            elif dt > 5.0:
                self.get_logger().info(f"dry run finished, mode back to {st.mode}")
                self.finish()
            return

        if self.phase in ("LANDING", "DONE"):
            if self.phase == "LANDING" and not st.armed:
                self.goto("DONE")
                self.finish()
            return

        # --- flying phases: the pilot can take over at any time
        if st.mode != "OFFBOARD":
            self.get_logger().warn(f"pilot took over (mode {st.mode}) - script stops commanding")
            self.goto("DONE")
            self.finish()
            return
        if not st.armed:
            self.goto("DONE")
            self.finish()
            return
        if not self.flow_ok():
            return self.abort("flow position not valid")
        x, y, z, yaw = pose
        x0, y0, z0, yaw0 = self.home
        if now - self.t0 > self.timeout:
            return self.abort("time-out")
        if self.avoid and not self.scan_ok(3.0):
            return self.abort("lidar lost")
        if z - z0 > self.max_alt:
            return self.abort(f"too high ({z - z0:.2f} m)")
        xs = [p[0] for p in self.wp]
        ys = [p[1] for p in self.wp]
        if not (min(xs) - self.margin < x < max(xs) + self.margin and min(ys) - self.margin < y < max(ys) + self.margin):
            return self.abort("left the safety box")
        yerr = abs(math.atan2(math.sin(self.yaw_sp - yaw), math.cos(self.yaw_sp - yaw)))
        if yerr > self.max_yaw_err and z - z0 > 0.25:
            if self.yaw_bad_since is None:
                self.yaw_bad_since = now
            elif now - self.yaw_bad_since > 2.0:
                return self.abort(f"heading off by {math.degrees(yerr):.0f} deg (drone not holding yaw)")
        else:
            self.yaw_bad_since = None
        err = math.dist((x, y, z), self.sp)
        if err > self.max_err and self.phase != "CLIMB":
            return self.abort(f"tracking error {err:.2f} m")

        dt = 0.05
        self.update_drift(dt)
        if self.phase == "CLIMB":
            tz = z0 + self.alt
            self.advance_carrot(0.0, 0.0, dt)          # repulsion only (keeps clear of close objects)
            self.clamp_to(self.wp[0][0], self.wp[0][1])
            self.sp = (self.sp[0], self.sp[1], min(tz, self.sp[2] + self.vz * dt))
            if now - self.t_phase > self.climb_timeout and z < tz - 0.2:
                return self.abort(f"climb too slow ({z - z0:.2f} m after {self.climb_timeout:.0f} s)")
            if self.sp[2] >= tz and abs(z - tz) < 0.15:
                self.goto("HOLD")
        elif self.phase == "HOLD":
            if self.wp_map is not None and self.wi > 0:  # follow the drift correction while holding
                tx, ty, _ = self.wp[self.wi]
                ex, ey = tx - self.sp[0], ty - self.sp[1]
                e = math.hypot(ex, ey)
                if e > 1e-3:
                    k = min(e, self.drift_rate * dt) / e
                    self.sp = (self.sp[0] + ex * k, self.sp[1] + ey * k, self.sp[2])
            self.advance_carrot(0.0, 0.0, dt)          # repulsion only
            self.clamp_to(self.wp[self.wi][0], self.wp[self.wi][1])
            if now - self.t_phase > self.hold:
                # heading for the next leg: legs 1..4 face fwd, right, back, left (right turns)
                need_turn = self.turn and 1 <= self.wi <= len(self.wp) - 1 and not getattr(self, "turned", False)
                if need_turn:
                    self.yaw_target = yaw0 - math.radians(90.0) * self.wi
                    self.turned = True
                    self.goto(f"TURN{self.wi}")
                elif self.wi + 1 < len(self.wp):
                    self.wi += 1
                    self.turned = False
                    self.leg_err.append([])
                    self.goto(f"LEG{self.wi}")
                else:
                    self.get_logger().info("square done -> AUTO.LAND")
                    self.set_mode("AUTO.LAND")
                    self.goto("LANDING")
        elif self.phase.startswith("TURN"):
            self.advance_carrot(0.0, 0.0, dt)          # hold position (+ repulsion) while turning
            self.clamp_to(self.wp[self.wi][0], self.wp[self.wi][1])
            d = math.atan2(math.sin(self.yaw_target - self.yaw_sp), math.cos(self.yaw_target - self.yaw_sp))
            step = max(-self.yaw_rate * dt, min(self.yaw_rate * dt, d))
            self.yaw_sp += step
            err_yaw = math.atan2(math.sin(self.yaw_target - yaw), math.cos(self.yaw_target - yaw))
            if abs(d) < 1e-3 and abs(err_yaw) < math.radians(6.0):
                self.goto("HOLD")
                self.t_phase = now - self.hold + 0.5    # short settle, then continue
            elif now - self.t_phase > 15.0:
                return self.abort("turn did not complete (yaw not following)")
        elif self.phase.startswith("LEG"):
            tx, ty, tz = self.wp[self.wi]
            ddx, ddy = tx - self.sp[0], ty - self.sp[1]
            dist = math.hypot(ddx, ddy)
            if dist > 0.02:
                spd = min(self.v, dist / 0.5)                      # slow down into the corner
                moved = self.advance_carrot(ddx / dist * spd, ddy / dist * spd, dt)
                blocked = moved < 0.03 and (self.limited or not self.scan_ok())
            else:
                self.sp = (tx, ty, tz)
                self.advance_carrot(0.0, 0.0, dt)
                blocked = False
            # never slide more than max_push sideways off the planned leg (repulsion along a wall)
            ax, ay = self.wp[self.wi - 1][0], self.wp[self.wi - 1][1]
            lx, ly = tx - ax, ty - ay
            L = math.hypot(lx, ly)
            if L > 1e-6:
                ux, uy = lx / L, ly / L
                along = max(0.0, min(L, (self.sp[0] - ax) * ux + (self.sp[1] - ay) * uy))
                px, py = ax + ux * along, ay + uy * along
                off_x, off_y = self.sp[0] - px, self.sp[1] - py
                off = math.hypot(off_x, off_y)
                if off > self.max_push:
                    k = self.max_push / off
                    self.sp = (px + off_x * k, py + off_y * k, tz)
            self.sp = (self.sp[0], self.sp[1], tz)
            if blocked:
                if self.blocked_since is None:
                    self.blocked_since = now
                    self.get_logger().warn(f"obstacle ahead (clearance {self.min_clear:.2f} m) - holding")
                elif now - self.blocked_since > self.blocked_timeout:
                    return self.abort(f"path blocked for {self.blocked_timeout:.0f} s")
            elif self.blocked_since is not None:
                self.get_logger().info("path clear - continuing")
                self.blocked_since = None
            self.leg_err[-1].append(math.hypot(x - self.sp[0], y - self.sp[1]))
            if math.hypot(tx - self.sp[0], ty - self.sp[1]) < 0.03 and math.hypot(x - tx, y - ty) < 0.15:
                self.goto("HOLD")

        if self.phase not in ("LANDING", "DONE"):
            self.send(self.sp[0], self.sp[1], self.sp[2], self.yaw_sp)
        self.log_rows.append((round(now - self.t0, 2), self.phase, *(round(v, 3) for v in self.sp),
                              round(x, 3), round(y, 3), round(z, 3), round(math.degrees(yaw), 1), round(err, 3),
                              round(self.rng, 3) if self.range_ok() else "",
                              round(self.min_clear, 2) if math.isfinite(self.min_clear) else "", int(self.limited),
                              round(self.drift[0], 3), round(self.drift[1], 3), round(math.degrees(self.yaw_sp), 1),
                              "" if self.near is None else round(self.near[0], 2), "" if self.near is None else round(self.near[1])))

    def start_flight(self):
        x, y, z, yaw = self.pose
        self.home = (x, y, z, yaw)
        self.sp = (x, y, z)
        self.yaw_sp = yaw
        self.turned = False
        self.t0 = self.now()
        self.build_square()
        self.wp_base = list(self.wp)
        T = self.map_odom() if self.drift_correct else None
        if T is not None:
            self.wp_map = [self._apply(T, wx, wy) for wx, wy, _ in self.wp_base]
            self.get_logger().info("lidar drift correction ON (corners fixed to the room)")
        elif self.drift_correct:
            self.get_logger().warn("no SLAM map->odom yet - flying on flow only (no drift correction)")
        self.get_logger().info(f"OFFBOARD + armed: home ({x:.2f}, {y:.2f}, {z:.2f}) heading {math.degrees(yaw):.0f} deg")
        self.goto("CLIMB")

    def preflight_report(self):
        st, e = self.state, self.est
        items = [
            ("MAVROS link to PX4", st.connected),
            ("local position stream", self.pose is not None and self.now() - self.pose_t < 0.5),
            ("flow: horizontal position valid", bool(e and e.pos_horiz_rel_status_flag)),
            ("flow: horizontal velocity valid", bool(e and e.velocity_horiz_status_flag)),
            ("rangefinder data", self.range_ok()),
        ]
        if self.avoid:
            items.append(("lidar (obstacle avoidance)", self.scan_ok(1.0)))
        if self.drift_correct:
            items.append(("SLAM drift correction", self.map_odom() is not None))
        line = "  ".join(f"[{'OK' if ok else '--'}] {name}" for name, ok in items)
        ready = all(ok for name, ok in items if name not in ("rangefinder data", "SLAM drift correction"))
        self.get_logger().info(f"PRE-FLIGHT {line}  | mode {st.mode} armed {st.armed}")
        if ready and not self.dry_run:
            self.get_logger().info("READY: arm in POSITION mode, then flip CH6 to OFFBOARD")
        elif not ready:
            self.get_logger().warn("NOT READY - do NOT switch to Offboard (no valid flow position)")

    def finish(self):
        if self.log_rows:
            path = os.path.expanduser(time.strftime("~/square_test_%Y%m%d_%H%M%S.csv"))
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t", "phase", "sp_x", "sp_y", "sp_z", "x", "y", "z", "yaw_deg", "err", "range",
                            "min_clear", "braking", "drift_x", "drift_y", "yaw_sp_deg",
                            "near_m", "near_bearing_deg"])
                w.writerows(self.log_rows)
            self.get_logger().info(f"log: {path}")
        if self.wp_map is not None:
            self.get_logger().info(f"lidar drift correction at the end: {math.hypot(*self.drift):.3f} m "
                                   f"(x {self.drift[0]:+.3f}, y {self.drift[1]:+.3f})")
        for i, errs in enumerate(self.leg_err, 1):
            if errs:
                self.get_logger().info(f"leg {i}: tracking error mean {sum(errs) / len(errs):.3f} m, max {max(errs):.3f} m")
        raise SystemExit


def main(args=None):
    rclpy.init(args=args)
    node = SquareTest()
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
