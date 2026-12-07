#!/usr/bin/env python3
"""Mission state machine + exploration brain.

IDLE --start--> TAKEOFF --> EXPLORE --> RETURN --> LAND --> DONE   (autonomous)
IDLE --rc_run-> RC_RUN   (the pilot flies with the RC; mapping, estimation, survivor
                          detection/tagging all run, but nothing commands the drone)
                   any state --abort--> ABORTED (immediate LAND)

EXPLORE repeatedly: pick the best frontier -> send goal to the navigator.
When there are no frontiers left it revisits floor the camera never saw
(so no room corner is skipped), then returns to the launch point.
Return is also triggered by: all survivors found, time budget (incl. an
estimate of the way home), low battery.

Operator interaction is limited to /nidar/cmd/start and /nidar/cmd/abort.
"""
import math

import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import Point, PoseStamped
from nidar_msgs.msg import MissionStatus, SurvivorArray
from nav_msgs.msg import OccupancyGrid
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import BatteryState
from std_msgs.msg import Empty, String

import cv2

from .costmap import build_costmap, grid_from_occupancy
from .coverage import Coverage
from .frontier import find_frontiers, select_frontier
from .grid_utils import ArenaGrid
from .planner import dijkstra_all, nearest_traversable, path_from_parent, path_length
from .ros_util import QOS_LATCHED, QOS_RELIABLE, QOS_SENSOR, quat_from_yaw, yaw_from_quat


class MissionManager(Node):
    def __init__(self):
        super().__init__("nidar_mission")
        d = self.declare_parameter
        d("map_frame", "map")
        d("base_frame", "base_link")
        d("plan_factor", 2)
        d("r_hard", 0.34)
        d("time_limit_s", 30 * 60.0)            # rules: 30 min from take-off
        d("time_margin_s", 90.0)                # safety margin on top of the return estimate
        d("avg_return_speed", 0.35)             # m/s, pessimistic
        d("battery_return_pct", 25.0)
        d("battery_land_pct", 12.0)
        d("expected_survivors", 6)
        d("return_when_all_found", True)
        d("min_frontier_cells", 3)
        d("reselect_period", 1.5)
        d("blacklist_radius", 0.7)
        d("camera_fov_deg", 87.0)               # D455 RGB horizontal FOV
        d("camera_range", 3.5)
        d("spin_enable", True)
        d("spin_radius", 2.5)
        d("spin_min_new_cells", 45)             # 0.1 m cells (=0.45 m^2) not yet seen
        d("spin_done_cells", 12)                # end a spin early below this many unseen cells
        d("spin_min_travel", 1.3)               # m between spins
        d("spin_min_clear", 0.43)               # only spin where walls are >= this far (props reach r_swept)
        d("coverage_min_cluster", 25)           # cells (0.25 m^2) of never-seen floor worth a detour
        d("land_at_exit", True)
        d("exit_tol", 0.35)
        d("takeoff_timeout", 35.0)
        d("slam_lost_abort_s", 6.0)
        d("max_alt", 2.0)
        # arena-grid labelling (launch-frame, see grid_utils)
        d("cell_size", 1.0)
        d("start_col", 0)
        d("start_row", 0)
        d("start_off_x", 0.5)
        d("start_off_y", 0.5)
        d("grid_yaw_deg", 0.0)
        d("flip_rows", False)
        # geofence in the launch frame (+x = heading at launch). Disabled if empty.
        d("fence_x_min", -1.5)
        d("fence_x_max", 16.5)
        d("fence_y_min", -16.5)
        d("fence_y_max", 16.5)
        d("fence_enable", True)

        g = lambda n: self.get_parameter(n).value
        self.map_frame, self.base_frame = g("map_frame"), g("base_frame")
        self.factor, self.r_hard = int(g("plan_factor")), g("r_hard")
        self.time_limit, self.time_margin = g("time_limit_s"), g("time_margin_s")
        self.ret_speed = g("avg_return_speed")
        self.batt_ret, self.batt_land = g("battery_return_pct"), g("battery_land_pct")
        self.expected = int(g("expected_survivors"))
        self.stop_when_all = g("return_when_all_found")
        self.min_fc = int(g("min_frontier_cells"))
        self.reselect_period = g("reselect_period")
        self.bl_radius = g("blacklist_radius")
        self.fov = math.radians(g("camera_fov_deg"))
        self.cam_range = g("camera_range")
        self.spin_enable = g("spin_enable")
        self.spin_radius = g("spin_radius")
        self.spin_min_new = int(g("spin_min_new_cells"))
        self.spin_done = int(g("spin_done_cells"))
        self.spin_min_travel = g("spin_min_travel")
        self.spin_min_clear = g("spin_min_clear")
        self.cov_min_cluster = int(g("coverage_min_cluster"))
        self.land_at_exit = g("land_at_exit")
        self.exit_tol = g("exit_tol")
        self.takeoff_timeout = g("takeoff_timeout")
        self.slam_lost_abort = g("slam_lost_abort_s")
        self.max_alt = g("max_alt")
        self.fence_enable = g("fence_enable")
        self.fence = (g("fence_x_min"), g("fence_x_max"), g("fence_y_min"), g("fence_y_max"))

        self.grid = ArenaGrid(cell_size=g("cell_size"), start_col=int(g("start_col")),
                              start_row=int(g("start_row")), start_off_x=g("start_off_x"),
                              start_off_y=g("start_off_y"), grid_yaw=math.radians(g("grid_yaw_deg")),
                              flip_rows=g("flip_rows"))

        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self, spin_thread=False)

        # state
        self.state = "IDLE"
        self.detail = "waiting for start command"
        self.t_takeoff = None
        self.t_state = self.now()
        self.start_pose = None                    # (x, y, yaw) in map frame
        self.pose = None
        self.pose_ok = False
        self.slam_lost_since = None
        self.map_msg = None
        self.map_t = -1e9           # arrival time of the last SLAM map (lidar alive)
        self.flight_status = "DISCONNECTED"
        self.nav_status = "IDLE"
        self.batt_pct = float("nan")
        self.survivors = []
        self.coverage = Coverage()
        self.goal = None                          # (x, y) current navigator goal
        self.goal_kind = None                     # 'frontier' | 'coverage' | 'home'
        self.last_select = 0.0
        self.blacklist = []
        self.visited_cov_goals = []
        self.last_spin_xy = None
        self.n_frontiers = 0
        self.explored_area = 0.0
        self.unreach_since = None
        self.cmd_t = 0.0
        self.pending_spin = False

        self.create_subscription(OccupancyGrid, "/map", self.on_map, QOS_RELIABLE)
        self.create_subscription(String, "/nidar/flight/status", lambda m: setattr(self, "flight_status", m.data), QOS_RELIABLE)
        self.create_subscription(String, "/nidar/nav/status", self.on_nav_status, QOS_RELIABLE)
        self.create_subscription(BatteryState, "/mavros/battery", self.on_batt, QOS_SENSOR)
        self.create_subscription(SurvivorArray, "/nidar/survivors", lambda m: setattr(self, "survivors", list(m.survivors)), QOS_LATCHED)
        self.create_subscription(Empty, "/nidar/cmd/start", self.on_start_cmd, QOS_RELIABLE)
        self.create_subscription(Empty, "/nidar/cmd/rc_run", self.on_rc_run_cmd, QOS_RELIABLE)
        self.create_subscription(Empty, "/nidar/cmd/abort", self.on_abort_cmd, QOS_RELIABLE)
        self.create_subscription(Empty, "/nidar/cmd/estop", self.on_estop_cmd, QOS_RELIABLE)
        self.create_subscription(Empty, "/nidar/cmd/rc", self.on_rc_cmd, QOS_RELIABLE)

        self.goal_pub = self.create_publisher(PoseStamped, "/nidar/nav/goal", QOS_RELIABLE)
        self.navcmd_pub = self.create_publisher(String, "/nidar/nav/cmd", QOS_RELIABLE)
        self.flight_pub = self.create_publisher(String, "/nidar/flight/cmd", QOS_RELIABLE)
        self.start_pub = self.create_publisher(PoseStamped, "/nidar/start_pose", QOS_LATCHED)
        self.status_pub = self.create_publisher(MissionStatus, "/nidar/mission_status", QOS_RELIABLE)

        self.create_timer(0.1, self.update_coverage)
        self.create_timer(0.25, self.tick)
        self.create_timer(0.5, self.publish_status)
        self.get_logger().info("mission manager up - waiting for /nidar/cmd/start")

    # ------------------------------------------------------------ helpers
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def set_state(self, s, detail=""):
        if s != self.state:
            self.get_logger().info(f"STATE {self.state} -> {s}  {detail}")
        self.state, self.detail, self.t_state = s, detail, self.now()

    def elapsed(self):
        return 0.0 if self.t_takeoff is None else self.now() - self.t_takeoff

    def get_pose(self):
        try:
            tf = self.tf_buffer.lookup_transform(self.map_frame, self.base_frame, Time())
        except Exception:
            return None
        age = self.now() - (tf.header.stamp.sec + tf.header.stamp.nanosec * 1e-9)
        if age > 0.7:
            return None
        t = tf.transform.translation
        return (t.x, t.y, yaw_from_quat(tf.transform.rotation))

    def gridmap(self):
        m = self.map_msg
        if m is None:
            return None
        return grid_from_occupancy(m.data, m.info.width, m.info.height, m.info.resolution,
                                   m.info.origin.position.x, m.info.origin.position.y, self.factor)

    def send_goal(self, xy, kind):
        self.goal, self.goal_kind = xy, kind
        ps = PoseStamped()
        ps.header.frame_id = self.map_frame
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y = float(xy[0]), float(xy[1])
        ps.pose.orientation.w = 1.0
        self.nav_status = "MOVING"
        self.cmd_t = self.now()
        self.pending_spin = kind == "coverage"
        self.goal_pub.publish(ps)
        self.last_select = self.now()

    def nav_cmd(self, c):
        self.cmd_t = self.now()
        self.navcmd_pub.publish(String(data=c))

    def flight_cmd(self, c):
        self.flight_pub.publish(String(data=c))

    # ----------------------------------------------------------- callbacks
    def on_map(self, m):
        self.map_msg = m
        self.map_t = self.now()

    def on_nav_status(self, m):
        # ignore status messages that were already in flight when we sent a command
        if self.now() - self.cmd_t < 0.7:
            return
        self.nav_status = m.data

    def on_batt(self, m: BatteryState):
        if m.percentage is not None and not math.isnan(m.percentage):
            self.batt_pct = m.percentage * 100.0 if m.percentage <= 1.5 else m.percentage

    def set_origin_here(self, what: str):
        """Launch pose -> grid origin + start/exit point + timer. Returns False if SLAM isn't ready."""
        pose = self.get_pose()
        if pose is None or self.map_msg is None:
            self.detail = f"{what} REFUSED: no SLAM pose/map yet"
            self.get_logger().error(self.detail)
            return False
        self.start_pose = pose
        self.grid.set_origin(*pose)
        ps = PoseStamped()
        ps.header.frame_id = self.map_frame
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y = pose[0], pose[1]
        q = quat_from_yaw(pose[2])
        ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = q
        self.start_pub.publish(ps)
        self.t_takeoff = self.now()
        self.last_spin_xy = pose[:2]
        return True

    def on_start_cmd(self, _):
        """START MISSION: fully autonomous."""
        if self.state != "IDLE" or not self.set_origin_here("START"):
            return
        self.flight_cmd("takeoff")
        self.set_state("TAKEOFF", "arming and climbing")

    def on_rc_run_cmd(self, _):
        """RC RUN: the pilot flies; everything except autonomous navigation runs."""
        if self.state != "IDLE" or not self.set_origin_here("RC RUN"):
            return
        self.set_state("RC_RUN", "RC flight: pilot flies in Position mode - mapping, estimation, "
                                 "survivor tagging live; autonomy off")

    def on_abort_cmd(self, _):
        if self.state in ("DONE", "ABORTED"):
            return
        self.nav_cmd("stop")
        self.flight_cmd("land")
        self.set_state("ABORTED", "operator abort -> landing")

    def on_rc_cmd(self, _):
        """Operator hands the drone to the RC pilot (PX4 Position mode). Autonomy stops for good."""
        if self.state in ("DONE", "MANUAL_RC"):
            return
        self.nav_cmd("stop")
        self.flight_cmd("manual")
        self.set_state("MANUAL_RC", "RC pilot in control (PX4 Position mode) - autonomy stopped")

    def on_estop_cmd(self, _):
        self.nav_cmd("stop")
        self.flight_cmd("kill")
        self.set_state("ABORTED", "EMERGENCY STOP (motors disarmed)")

    # ---------------------------------------------------------- coverage
    def update_coverage(self):
        if self.state not in ("EXPLORE", "RETURN", "RC_RUN") or self.map_msg is None:
            return
        pose = self.get_pose()
        if pose is None:
            return
        gm = self.gridmap()
        self.coverage.mark_fov(gm, pose[0], pose[1], pose[2], self.fov, self.cam_range)

    # -------------------------------------------------------------- main
    def tick(self):
        self.pose = self.get_pose()
        now = self.now()

        if self.state == "RC_RUN":           # observe only: the pilot (and PX4 failsafes) are in charge
            gm = self.gridmap()
            if gm is not None:
                self.explored_area = float(gm.free.sum()) * gm.res * gm.res
            if not math.isnan(self.batt_pct) and self.batt_pct <= self.batt_ret:
                self.detail = f"RC flight - LOW BATTERY {self.batt_pct:.0f}%: land now"
            return

        # SLAM health
        if self.state in ("TAKEOFF", "EXPLORE", "RETURN"):
            if self.pose is None:
                self.slam_lost_since = self.slam_lost_since or now
                if now - self.slam_lost_since > self.slam_lost_abort:
                    self.fail_safe("SLAM pose lost")
                return
            self.slam_lost_since = None

        # global failsafes (airborne states)
        if self.state in ("TAKEOFF", "EXPLORE", "RETURN") and self.pose is not None:
            if self.flight_status == "MANUAL_OVERRIDE":
                self.set_state("MANUAL_RC", "pilot took over with the RC mode switch (left OFFBOARD)")
                return
            if self.fence_breached():
                self.fail_safe("geofence breach")
                return
            if not math.isnan(self.batt_pct) and self.batt_pct <= self.batt_land:
                self.fail_safe(f"critical battery {self.batt_pct:.0f}%")
                return
            if self.elapsed() > self.time_limit:
                self.fail_safe("30 min flight limit reached")
                return

        if self.state == "IDLE":
            return
        if self.state == "TAKEOFF":
            if self.flight_status == "AIRBORNE":
                self.set_state("EXPLORE", "exploring")
                self.last_select = 0.0
            elif self.flight_status == "FAILED" or now - self.t_state > self.takeoff_timeout:
                self.set_state("ABORTED", "takeoff failed")
            return
        if self.state == "EXPLORE":
            self.tick_explore(now)
        elif self.state == "RETURN":
            self.tick_return(now)
        elif self.state == "LAND":
            if self.flight_status == "LANDED":
                self.set_state("DONE", "mission complete")
            elif self.flight_status == "STANDBY":
                self.set_state("DONE", "mission complete")

    def fence_breached(self):
        if not self.fence_enable or self.start_pose is None or self.pose is None:
            return False
        sx, sy, syaw = self.start_pose
        dx, dy = self.pose[0] - sx, self.pose[1] - sy
        c, s = math.cos(-syaw), math.sin(-syaw)
        lx, ly = c * dx - s * dy, s * dx + c * dy
        return not (self.fence[0] <= lx <= self.fence[1] and self.fence[2] <= ly <= self.fence[3])

    def fail_safe(self, why):
        self.get_logger().error(f"FAILSAFE: {why} -> landing")
        self.nav_cmd("stop")
        self.flight_cmd("land")
        self.set_state("ABORTED", why)

    # ------------------------------------------------------------- explore
    def tick_explore(self, now):
        gm = self.gridmap()
        if gm is None:
            return
        pose = self.pose
        robot = pose[:2]
        cm = build_costmap(gm, r_hard=self.r_hard, robot_xy=robot)
        self.explored_area = float(gm.free.sum()) * gm.res * gm.res

        # --- return conditions
        n_found = len(self.survivors)
        if self.stop_when_all and n_found >= self.expected:
            return self.begin_return("all survivors found")
        if not math.isnan(self.batt_pct) and self.batt_pct <= self.batt_ret:
            return self.begin_return(f"battery {self.batt_pct:.0f}%")
        s = nearest_traversable(cm.cost, gm.w2c(*robot), 6)
        home_len = self.estimate_home_length(cm, s)
        need = home_len / max(self.ret_speed, 0.05) + self.time_margin
        if self.elapsed() + need > self.time_limit:
            return self.begin_return(f"time budget (home needs ~{need:.0f}s)")
        if s is None:
            return

        # --- react to navigator outcome
        if self.nav_status == "BLOCKED" or self.nav_status == "UNREACHABLE":
            if self.goal is not None:
                self.blacklist.append(self.goal)
                self.get_logger().warn(f"goal {self.goal} {self.nav_status}, blacklisted")
            self.goal = None
        if self.nav_status == "SPIN_DONE":
            self.nav_status = "IDLE"
            self.last_spin_xy = robot
        if self.nav_status == "SPINNING":
            # end the spin as soon as everything visible from here has been seen
            if self.now() - self.cmd_t > 1.5 and \
                    self.coverage.potential_new(gm, robot[0], robot[1], self.spin_radius) < self.spin_done:
                self.nav_cmd("stop")
                self.nav_status = "IDLE"
                self.last_spin_xy = robot
            else:
                return

        if self.nav_status == "REACHED" and self.goal_kind == "coverage" and self.pending_spin:
            self.pending_spin = False
            if self.room_to_spin(gm, cm, robot):
                self.last_spin_xy = robot
                self.nav_cmd("spin")
                self.nav_status = "SPINNING"
                return
            self.get_logger().info("coverage spin skipped: too close to a wall for the props")

        # --- spin to scan the room if lots of floor is still unseen from here
        if self.spin_enable and self.should_spin(gm, robot) and self.room_to_spin(gm, cm, robot):
            self.get_logger().info("spin scan")
            self.last_spin_xy = robot            # prevent re-trigger spam
            self.nav_cmd("spin")
            self.nav_status = "SPINNING"
            return

        need_select = (self.goal is None or self.nav_status in ("REACHED", "IDLE")
                       or now - self.last_select > self.reselect_period)
        if not need_select:
            return

        dres = dijkstra_all(cm.cost, s)
        if dres is None:
            return
        dist, parent, W = dres
        fronts = find_frontiers(cm, self.min_fc)
        self.n_frontiers = len(fronts)
        sel = select_frontier(fronts, dist, gm.res, robot, pose[2], gm,
                              prev_goal_xy=self.goal if self.goal_kind == "frontier" else None,
                              blacklist=self.blacklist, blacklist_radius=self.bl_radius)
        if sel is not None:
            f, _ = sel
            wx, wy = gm.c2w(*f.rep)
            if self.goal is None or math.hypot(wx - self.goal[0], wy - self.goal[1]) > 0.3 \
                    or self.nav_status != "MOVING":
                self.send_goal((wx, wy), "frontier")
            else:
                self.last_select = now
            return

        # no frontiers: look for never-seen floor
        tgt = self.pick_coverage_goal(gm, cm, dist)
        if tgt is not None:
            self.visited_cov_goals.append(tgt)
            self.send_goal(tgt, "coverage")
            return
        if self.nav_status == "MOVING" and self.goal_kind == "coverage":
            return
        self.begin_return("map complete, nothing left to explore")

    def room_to_spin(self, gm, cm, robot):
        """True if a full yaw turn here keeps the propeller circle (r_swept) off every wall.
        In a 1 m corridor the drone only fits with its arms aligned to the walls."""
        r, c = gm.w2c(*robot)
        if not (0 <= r < cm.dist.shape[0] and 0 <= c < cm.dist.shape[1]):
            return False
        return float(cm.dist[r, c]) >= self.spin_min_clear

    def should_spin(self, gm, robot):
        if self.last_spin_xy is not None and \
                math.hypot(robot[0] - self.last_spin_xy[0], robot[1] - self.last_spin_xy[1]) < self.spin_min_travel:
            return False
        n = self.coverage.potential_new(gm, robot[0], robot[1], self.spin_radius)
        return n >= self.spin_min_new

    def pick_coverage_goal(self, gm, cm, dist):
        unseen = self.coverage.unseen_mask(gm) & np.isfinite(cm.cost)
        if not unseen.any():
            return None
        n, labels, stats, _ = cv2.connectedComponentsWithStats(unseen.astype(np.uint8), connectivity=8)
        best, best_c = None, float("inf")
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < self.cov_min_cluster:
                continue
            rr, cc = np.nonzero(labels == i)
            d = dist[rr, cc]
            k = int(np.argmin(d))
            if not np.isfinite(d[k]):
                continue
            wx, wy = gm.c2w(int(rr[k]), int(cc[k]))
            if any(math.hypot(wx - vx, wy - vy) < 1.5 for vx, vy in self.visited_cov_goals):
                continue
            if d[k] < best_c:
                best_c, best = float(d[k]), (wx, wy)
        return best

    def estimate_home_length(self, cm, s):
        if s is None or self.start_pose is None:
            return 0.0
        gm = cm.gm
        h = nearest_traversable(cm.cost, gm.w2c(self.start_pose[0], self.start_pose[1]), 8)
        if h is None:
            return 0.0
        dres = dijkstra_all(cm.cost, s)
        if dres is None or not np.isfinite(dres[0][h]):
            return float(math.hypot(self.start_pose[0] - gm.c2w(*s)[0], self.start_pose[1] - gm.c2w(*s)[1])) * 1.5
        path = path_from_parent(dres[1], dres[2], h)
        return path_length([gm.c2w(*p) for p in path]) * 1.15

    # -------------------------------------------------------------- return
    def begin_return(self, why):
        self.get_logger().info(f"RETURN: {why}")
        self.nav_cmd("stop")
        self.goal, self.unreach_since = None, None
        self.set_state("RETURN", why)
        self.send_goal(self.start_pose[:2], "home")

    def tick_return(self, now):
        pose = self.pose
        dh = math.hypot(pose[0] - self.start_pose[0], pose[1] - self.start_pose[1])
        if dh < self.exit_tol or self.nav_status == "REACHED":
            self.nav_cmd("stop")
            if self.land_at_exit:
                self.flight_cmd("land")
                self.set_state("LAND", "at exit point, landing")
            else:
                self.set_state("DONE", "at exit point")
            return
        if self.nav_status in ("UNREACHABLE", "BLOCKED", "IDLE"):
            self.unreach_since = self.unreach_since or now
            if now - self.unreach_since > 15.0:
                self.get_logger().error("cannot reach exit - landing in place")
                self.nav_cmd("stop")
                self.flight_cmd("land")
                self.set_state("LAND", "exit unreachable, landing in place")
                return
            if now - self.unreach_since > 2.0:
                self.send_goal(self.start_pose[:2], "home")      # retry
                self.unreach_since = now
        else:
            self.unreach_since = None

    # -------------------------------------------------------------- status
    def publish_status(self):
        m = MissionStatus()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = self.map_frame
        m.state, m.detail = self.state, self.detail
        m.elapsed_s = float(self.elapsed())
        m.time_limit_s = float(self.time_limit)
        m.battery_pct = float(self.batt_pct) if not math.isnan(self.batt_pct) else -1.0
        m.survivors_found = len(self.survivors)
        m.explored_area_m2 = float(self.explored_area)
        m.frontiers_remaining = int(self.n_frontiers)
        # slam_toolbox publishes an identity map->odom before any scan: also require a fresh map
        m.slam_ok = self.pose is not None and self.now() - self.map_t < 5.0
        if self.pose is not None:
            m.drone_position = Point(x=self.pose[0], y=self.pose[1], z=0.0)
            m.drone_cell = self.grid.label_of(self.pose[0], self.pose[1]) if self.start_pose else "-"
        else:
            m.drone_cell = "-"
        self.status_pub.publish(m)


def main(args=None):
    rclpy.init(args=args)
    node = MissionManager()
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
