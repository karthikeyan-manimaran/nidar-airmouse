"""Carrot setpoint generator (pure python).

Instead of sending PX4 a bare velocity (which drifts: velocity errors integrate
into position errors), every cycle we send a POSITION setpoint plus the
commanded velocity as feed-forward (PX4 offboard supports position + velocity
feed-forward; the velocity is added to the position controller output).

The position target - the "carrot" - moves with the commanded velocity:
  * moving   : carrot slides ahead with the command, PX4 tracks it tightly
  * stopped  : carrot stands still -> hard position hold
  * spinning : carrot stands still, only the yaw target turns -> position held during the spin
A leash keeps the carrot close to the drone, so if the drone is blocked or
lagging the target never runs away (no wind-up, no sudden jump).
"""
import math


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class Carrot:
    def __init__(self, leash: float = 0.30, yaw_leash: float = 0.6):
        self.leash = leash
        self.yaw_leash = yaw_leash
        self.x = self.y = self.yaw = None

    @property
    def active(self) -> bool:
        return self.x is not None

    def reset(self, x: float, y: float, yaw: float) -> None:
        self.x, self.y, self.yaw = x, y, yaw

    def step(self, dt: float, vx: float, vy: float, wz: float,
             x: float, y: float, yaw: float):
        """vx, vy: commanded velocity in the LOCAL (world) frame; wz: yaw rate.
        x, y, yaw: current estimate.  Returns (sp_x, sp_y, sp_yaw)."""
        if not self.active:
            self.reset(x, y, yaw)
        dt = max(0.0, min(dt, 0.2))
        self.x += vx * dt
        self.y += vy * dt
        dx, dy = self.x - x, self.y - y
        d = math.hypot(dx, dy)
        if d > self.leash:
            self.x, self.y = x + dx * self.leash / d, y + dy * self.leash / d
        self.yaw = wrap(self.yaw + wz * dt)
        e = wrap(self.yaw - yaw)
        if abs(e) > self.yaw_leash:
            self.yaw = wrap(yaw + math.copysign(self.yaw_leash, e))
        return self.x, self.y, self.yaw
