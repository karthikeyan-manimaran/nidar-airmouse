#!/usr/bin/env python3
"""Bridge between the autonomy stack and the Pixhawk (PX4 or ArduPilot, via MAVROS).

* odom  : /mavros/local_position/odom (PX4 EKF2: flow + range + external vision)
          -> altitude, hold pose  (odom->base_link TF comes from nidar_fusion)
* cmd   : /nidar/cmd_vel (body-frame velocity + yaw rate) -> setpoint_raw/local, 20 Hz.
          control_mode "carrot" (default): EVERY setpoint is a PX4 POSITION target
          plus the commanded velocity as feed-forward plus a YAW target.  The
          position target ("carrot") moves with the commanded velocity and is
          leashed to the drone, so:  moving -> tight tracking;  stopped -> hard
          position hold;  spinning in place -> position still held, only the yaw
          target turns.  Velocity errors never integrate into position drift.
          control_mode "velocity": legacy velocity + hold-when-stopped.
* flight: /nidar/flight/cmd  "takeoff" | "land" | "kill" | "manual"
          "manual" = hand over to the RC pilot: PX4 POSITION mode (sticks fly,
          PX4 holds position when sticks are centred); setpoints stop.
          /nidar/flight/status  DISCONNECTED STANDBY ARMING TAKING_OFF AIRBORNE
                                LANDING LANDED MANUAL_RC MANUAL_OVERRIDE FAILED

Watchdogs: a stale velocity command becomes zero velocity (hover); a stale
odometry stream makes the node stop commanding and request LAND.
"""

import rclpy
import math

from geometry_msgs.msg import TwistStamped
from mavros_msgs.msg import PositionTarget, State
from mavros_msgs.srv import CommandBool, CommandLong, CommandTOL, SetMode
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Float32, String

from .ros_util import QOS_RELIABLE, QOS_SENSOR, yaw_from_quat
from .setpoint import Carrot

# type_mask: ignore position, acceleration, yaw  -> use velocity + yaw rate
MASK_VEL_YAWRATE = (PositionTarget.IGNORE_PX | PositionTarget.IGNORE_PY | PositionTarget.IGNORE_PZ |
                    PositionTarget.IGNORE_AFX | PositionTarget.IGNORE_AFY | PositionTarget.IGNORE_AFZ |
                    PositionTarget.IGNORE_YAW)
# type_mask: position + yaw (hold)
MASK_POS_YAW = (PositionTarget.IGNORE_VX | PositionTarget.IGNORE_VY | PositionTarget.IGNORE_VZ |
                PositionTarget.IGNORE_AFX | PositionTarget.IGNORE_AFY | PositionTarget.IGNORE_AFZ |
                PositionTarget.IGNORE_YAW_RATE)
FRAME_LOCAL_NED = 1
# type_mask: position + velocity feed-forward + yaw (carrot)
MASK_POS_VEL_YAW = (PositionTarget.IGNORE_AFX | PositionTarget.IGNORE_AFY | PositionTarget.IGNORE_AFZ |
                    PositionTarget.IGNORE_YAW_RATE)


class FlightInterface(Node):
    def __init__(self):
        super().__init__("nidar_flight")
        self.declare_parameter("target_alt", 1.2)
        self.declare_parameter("max_alt", 2.0)           # hard ceiling (arena is 2.44 m / 8 ft)
        self.declare_parameter("alt_kp", 1.2)
        self.declare_parameter("max_vz", 0.35)
        self.declare_parameter("setpoint_rate", 20.0)
        self.declare_parameter("cmd_timeout", 0.5)
        self.declare_parameter("control_mode", "carrot")  # carrot | velocity
        self.declare_parameter("carrot_leash", 0.30)      # m: max distance of the position target from the drone
        self.declare_parameter("carrot_yaw_leash", 0.6)   # rad
        self.declare_parameter("manual_mode", "POSCTL")   # PX4 mode for RC takeover (Position mode)
        self.declare_parameter("position_hold", True)   # hold with position setpoints when stopped
        self.declare_parameter("hold_v", 0.04)          # |v| below this (m/s) counts as "stopped"
        self.declare_parameter("hold_wz", 0.05)         # rad/s
        self.declare_parameter("hold_delay", 0.3)       # s stopped before the hold pose is captured
        self.declare_parameter("odom_timeout", 1.0)
        self.declare_parameter("takeoff_timeout", 25.0)
        self.declare_parameter("autopilot", "px4")        # "px4" | "ardupilot"
        self.declare_parameter("guided_mode", "")         # default: OFFBOARD (px4) / GUIDED (ardupilot)
        self.declare_parameter("land_mode", "")           # default: AUTO.LAND (px4) / LAND (ardupilot)
        self.declare_parameter("takeoff_vz", 0.5)         # px4 climb speed during take-off (m/s)
        self.declare_parameter("stream_time", 1.5)        # px4: stream setpoints this long before OFFBOARD
        self.declare_parameter("coordinate_frame", 8)    # 8 = MAV_FRAME_BODY_NED, 9 = BODY_OFFSET_NED
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("base_frame", "base_link")

        g = self.get_parameter
        self.target_alt = g("target_alt").value
        self.max_alt = g("max_alt").value
        self.kp = g("alt_kp").value
        self.max_vz = g("max_vz").value
        self.cmd_timeout = g("cmd_timeout").value
        self.pos_hold = g("position_hold").value
        self.hold_v, self.hold_wz, self.hold_delay = g("hold_v").value, g("hold_wz").value, g("hold_delay").value
        self.local = None               # (x, y, yaw) PX4 local frame (ENU)
        self.hold_since = None
        self.hold_sp = None
        self.odom_timeout = g("odom_timeout").value
        self.takeoff_timeout = g("takeoff_timeout").value
        self.px4 = str(g("autopilot").value).lower() == "px4"
        self.guided_mode = g("guided_mode").value or ("OFFBOARD" if self.px4 else "GUIDED")
        self.land_mode = g("land_mode").value or ("AUTO.LAND" if self.px4 else "LAND")
        self.takeoff_vz = g("takeoff_vz").value
        self.stream_time = g("stream_time").value
        self.carrot_mode = str(g("control_mode").value).lower() == "carrot"
        self.carrot = Carrot(g("carrot_leash").value, g("carrot_yaw_leash").value)
        self.manual_mode = g("manual_mode").value or ("POSCTL" if self.px4 else "LOITER")
        self.last_sp_t = None
        self.frame = int(g("coordinate_frame").value)
        self.odom_frame = g("odom_frame").value
        self.base_frame = g("base_frame").value

        self.fcu = State()
        self.fcu_seen = False
        self.alt = 0.0
        self.last_odom = None
        self.last_cmd = None            # (t, vx, vy, wz)
        self.state = "DISCONNECTED"
        self.step = None                # takeoff sub-step
        self.step_t = 0.0
        self.future = None
        self.armed_airborne_once = False

        self.create_subscription(State, "/mavros/state", self.on_state, QOS_SENSOR)
        self.create_subscription(Odometry, "/mavros/local_position/odom", self.on_odom, QOS_SENSOR)
        self.create_subscription(TwistStamped, "/nidar/cmd_vel", self.on_cmd, QOS_RELIABLE)
        self.create_subscription(String, "/nidar/flight/cmd", self.on_flight_cmd, QOS_RELIABLE)
        self.sp_pub = self.create_publisher(PositionTarget, "/mavros/setpoint_raw/local", QOS_RELIABLE)
        self.status_pub = self.create_publisher(String, "/nidar/flight/status", QOS_RELIABLE)
        self.alt_pub = self.create_publisher(Float32, "/nidar/altitude", QOS_SENSOR)
        self.odom_pub = self.create_publisher(Odometry, "/nidar/px4_odom", QOS_SENSOR)

        self.arm_cli = self.create_client(CommandBool, "/mavros/cmd/arming")
        self.mode_cli = self.create_client(SetMode, "/mavros/set_mode")
        self.takeoff_cli = self.create_client(CommandTOL, "/mavros/cmd/takeoff")
        self.long_cli = self.create_client(CommandLong, "/mavros/cmd/command")

        self.create_timer(1.0 / g("setpoint_rate").value, self.tick)
        self.create_timer(0.2, self.publish_status)
        self.get_logger().info("flight interface up")

    # ------------------------------------------------------------ callbacks
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_state(self, m: State):
        self.fcu = m
        self.fcu_seen = True

    def on_odom(self, m: Odometry):
        self.last_odom = self.now()
        self.alt = m.pose.pose.position.z
        p = m.pose.pose.position
        self.local = (p.x, p.y, yaw_from_quat(m.pose.pose.orientation))
        self.odom_pub.publish(m)
        self.alt_pub.publish(Float32(data=float(self.alt)))

    def on_cmd(self, m: TwistStamped):
        self.last_cmd = (self.now(), m.twist.linear.x, m.twist.linear.y, m.twist.angular.z)

    def on_flight_cmd(self, m: String):
        c = m.data.strip().lower()
        self.get_logger().info(f"flight cmd: {c}")
        if c == "takeoff" and self.state in ("STANDBY", "FAILED", "LANDED"):
            self.state, self.step, self.step_t = "ARMING", ("stream" if self.px4 else "mode"), self.now()
            self.future = None
        elif c == "land" and self.state not in ("LANDING", "DISCONNECTED") and \
                (self.fcu.armed or self.state not in ("LANDED", "STANDBY")):
            self.request_land()          # also works during an RC run (pilot armed it, we are STANDBY)
        elif c == "kill":
            self.force_disarm()
        elif c == "manual":
            self.request_manual()

    # -------------------------------------------------------------- helpers
    def request_manual(self):
        """Hand over to the RC pilot (PX4 Position mode). Retried in tick() until the FCU confirms."""
        self.state = "MANUAL_RC"
        self.step_t = self.now()
        req = SetMode.Request()
        req.custom_mode = self.manual_mode
        self.mode_cli.call_async(req)
        self.get_logger().warn(f"RC TAKEOVER: switching to {self.manual_mode} - RC sticks now fly the drone")

    def request_land(self):
        self.state = "LANDING"
        self.step_t = self.now()
        req = SetMode.Request()
        req.custom_mode = self.land_mode
        self.mode_cli.call_async(req)

    def force_disarm(self):
        req = CommandLong.Request()
        req.command = 400
        req.param1 = 0.0
        req.param2 = 21196.0          # magic number: disarm even in flight
        self.long_cli.call_async(req)
        self.get_logger().error("EMERGENCY STOP: force disarm sent")
        self.state = "LANDED"

    def publish_status(self):
        self.status_pub.publish(String(data=self.state))

    # ------------------------------------------------------------ main tick
    def tick(self):
        now = self.now()

        # connection / state tracking
        if not self.fcu_seen or not self.fcu.connected:
            if self.state != "DISCONNECTED":
                self.get_logger().warn("FCU connection lost")
            if self.state in ("DISCONNECTED", "STANDBY"):
                self.state = "DISCONNECTED"
            return
        if self.state == "DISCONNECTED":
            self.state = "STANDBY"

        if self.state == "STANDBY":
            return

        if self.state in ("ARMING", "TAKING_OFF"):
            if self.state == "TAKING_OFF" and self.px4:
                if self.fcu.mode != self.guided_mode or not self.fcu.armed:
                    self.get_logger().error("lost OFFBOARD/arm during take-off")
                    self.state = "FAILED"
                    return
            self.run_takeoff(now)
            return

        if self.state == "AIRBORNE":
            if self.fcu.mode != self.guided_mode or not self.fcu.armed:
                self.state = "MANUAL_OVERRIDE" if self.fcu.armed else "LANDED"
                self.get_logger().error(f"left offboard/guided (mode={self.fcu.mode} armed={self.fcu.armed})")
                return
            if self.last_odom is None or now - self.last_odom > self.odom_timeout:
                self.get_logger().error("odometry lost -> LAND")
                self.request_land()
                return
            self.send_setpoint(now)
            return

        if self.state == "MANUAL_RC":
            if self.fcu.mode != self.manual_mode and now - self.step_t > 1.0 and self.fcu.armed:
                self.request_manual()                      # retry until PX4 accepts
            return

        if self.state == "LANDING":
            if not self.fcu.armed:
                self.state = "LANDED"
            elif now - self.step_t > 2.0 and self.fcu.mode != self.land_mode:
                self.request_land()                        # retry until FCU accepts
            return

    def run_takeoff(self, now):
        """mode -> arm -> takeoff, each step advanced when its service future completes."""
        if now - self.step_t > self.takeoff_timeout:
            self.get_logger().error(f"takeoff timed out in step '{self.step}'")
            self.state = "FAILED"
            return
        if self.px4:
            # PX4 only accepts OFFBOARD while setpoints are already streaming
            self.send_setpoint(now, climb=True)
        if self.step == "stream":
            if now - self.step_t > self.stream_time and self.last_odom is not None:
                self.step = "mode"
            return
        if self.step == "mode":
            if self.future is None:
                if not self.mode_cli.service_is_ready():
                    return
                req = SetMode.Request()
                req.custom_mode = self.guided_mode
                self.future = self.mode_cli.call_async(req)
            elif self.future.done():
                ok = self.future.result() is not None and self.future.result().mode_sent
                self.future = None
                if ok and self.fcu.mode == self.guided_mode:
                    self.step = "arm"
                # else retry next tick
        elif self.step == "arm":
            if self.fcu.armed:
                if self.px4:       # PX4: the OFFBOARD velocity climb IS the take-off
                    self.state, self.step, self.future = "TAKING_OFF", "climb", None
                else:
                    self.step, self.future = "takeoff", None
            elif self.future is None:
                req = CommandBool.Request()
                req.value = True
                self.future = self.arm_cli.call_async(req)
            elif self.future.done():
                self.future = None                          # re-sent next tick if still disarmed
        elif self.step == "takeoff":
            if self.future is None:
                req = CommandTOL.Request()
                req.altitude = float(self.target_alt)
                self.future = self.takeoff_cli.call_async(req)
            elif self.future.done():
                res = self.future.result()
                self.future = None
                if res is not None and res.success:
                    self.state, self.step = "TAKING_OFF", "climb"
                    self.get_logger().info("takeoff accepted, climbing")
        elif self.step == "climb":
            if self.alt >= 0.9 * self.target_alt:
                self.state, self.step = "AIRBORNE", None
                if self.local is not None:
                    self.carrot.reset(*self.local)
                self.get_logger().info(f"airborne at {self.alt:.2f} m")

    def send_setpoint(self, now, climb=False):
        vx = vy = wz = 0.0
        fresh = self.last_cmd is not None and now - self.last_cmd[0] < self.cmd_timeout
        if fresh:
            _, vx, vy, wz = self.last_cmd
        taking_off = climb or self.state == "TAKING_OFF"
        lim = self.takeoff_vz if taking_off else self.max_vz
        vz = max(-lim, min(lim, self.kp * (self.target_alt - self.alt)))
        if taking_off:
            vx = vy = wz = 0.0                   # straight up until at height
        if self.alt > self.max_alt:
            vz = -self.max_vz

        # ---- carrot: position + velocity feed-forward + yaw target, every cycle
        if self.carrot_mode and not taking_off and self.local is not None:
            dt = 0.05 if self.last_sp_t is None else now - self.last_sp_t
            self.last_sp_t = now
            lx, ly, lyaw = self.local
            c, s = math.cos(lyaw), math.sin(lyaw)
            vwx, vwy = c * vx - s * vy, s * vx + c * vy             # body -> PX4 local (ENU)
            px, py, pyaw = self.carrot.step(dt, vwx, vwy, wz, lx, ly, lyaw)
            sp = PositionTarget()
            sp.header.stamp = self.get_clock().now().to_msg()
            sp.coordinate_frame = FRAME_LOCAL_NED                   # mavros converts ENU -> NED
            sp.type_mask = MASK_POS_VEL_YAW
            sp.position.x, sp.position.y = float(px), float(py)
            sp.position.z = float(min(self.target_alt, self.max_alt))
            sp.velocity.x, sp.velocity.y, sp.velocity.z = float(vwx), float(vwy), 0.0
            sp.yaw = float(pyaw)
            self.sp_pub.publish(sp)
            return

        # ---- position hold when stopped (or when the autonomy went quiet)
        stopped = math.hypot(vx, vy) < self.hold_v and abs(wz) < self.hold_wz
        if self.pos_hold and not taking_off and self.local is not None and stopped \
                and self.alt <= self.max_alt:
            if self.hold_since is None:
                self.hold_since = now
            if now - self.hold_since >= self.hold_delay:
                if self.hold_sp is None:
                    self.hold_sp = self.local
                    self.get_logger().debug(f"position hold at {self.hold_sp}")
                sp = PositionTarget()
                sp.header.stamp = self.get_clock().now().to_msg()
                sp.coordinate_frame = FRAME_LOCAL_NED          # mavros converts ENU -> NED
                sp.type_mask = MASK_POS_YAW
                sp.position.x, sp.position.y = float(self.hold_sp[0]), float(self.hold_sp[1])
                sp.position.z = float(self.target_alt)
                sp.yaw = float(self.hold_sp[2])
                self.sp_pub.publish(sp)
                return
        else:
            self.hold_since = None
            self.hold_sp = None

        sp = PositionTarget()
        sp.header.stamp = self.get_clock().now().to_msg()
        sp.coordinate_frame = self.frame
        sp.type_mask = MASK_VEL_YAWRATE
        # mavros expects FLU for body frames and converts to FRD itself
        sp.velocity.x, sp.velocity.y, sp.velocity.z = float(vx), float(vy), float(vz)
        sp.yaw_rate = float(wz)
        self.sp_pub.publish(sp)

def main(args=None):
    rclpy.init(args=args)
    node = FlightInterface()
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
