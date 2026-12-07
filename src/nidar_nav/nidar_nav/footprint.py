"""Drone footprint: Holybro X500 V2 with 10" (1045) props, X layout.

Holybro X500 V2 documentation: wheelbase 500 mm (motor to motor, diagonal), centre plates
144 x 144 mm, propellers 1045 (10" = 254 mm diameter).  Body frame: x forward, y left.

Used for (1) the lidar SELF-FILTER - returns that fall on the drone itself (arms, motors,
props in the scan plane) are dropped, and (2) drawing the drone + safety bubble on the GCS.
"""
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Footprint:
    arm: float = 0.250          # motor distance from centre (500 mm wheelbase / 2)
    prop_r: float = 0.127       # 10" prop radius
    plate_half: float = 0.072   # 144 x 144 mm centre plate
    arm_half_w: float = 0.015   # arm tube half width (~30 mm incl. clamps / cables)
    prop_margin: float = 0.08   # extra around each prop disc: blades flex UP into the lidar plane under
                                #   thrust and show up just outside the tips (seen in flight at ~0.45 m)
    motor_angles_deg: tuple = (45.0, 135.0, -135.0, -45.0)   # front-left, rear-left, rear-right, front-right

    @property
    def motors(self):
        return [(self.arm * math.cos(math.radians(a)), self.arm * math.sin(math.radians(a)))
                for a in self.motor_angles_deg]

    @property
    def radius(self):
        """Circumscribed radius: prop tips (0.377 m for the X500 V2 + 10")."""
        return self.arm + self.prop_r

    def contains(self, x, y, margin=0.03):
        """Boolean mask: points (body frame, metres) on the drone itself (+ margin)."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        inside = (np.abs(x) <= self.plate_half + margin) & (np.abs(y) <= self.plate_half + margin)
        for mx, my in self.motors:
            inside |= (x - mx) ** 2 + (y - my) ** 2 <= (self.prop_r + max(margin, self.prop_margin)) ** 2  # prop disc
            # arm: segment centre -> motor, as a capsule of half width arm_half_w
            L2 = mx * mx + my * my
            t = np.clip((x * mx + y * my) / L2, 0.0, 1.0)
            dx, dy = x - t * mx, y - t * my
            inside |= dx * dx + dy * dy <= (self.arm_half_w + margin) ** 2
        return inside


def filter_scan(ranges, angles, fp: Footprint, lidar_yaw=0.0, lidar_xy=(0.0, 0.0), margin=0.03):
    """Return a copy of `ranges` with returns that hit the drone itself set to inf."""
    r = np.asarray(ranges, dtype=np.float64).copy()
    a = np.asarray(angles, dtype=np.float64) + lidar_yaw
    ok = np.isfinite(r)
    x = lidar_xy[0] + r * np.cos(a)
    y = lidar_xy[1] + r * np.sin(a)
    self_hit = ok & (r < fp.radius + max(margin, fp.prop_margin) + 0.05) & fp.contains(x, y, margin)
    r[self_hit] = np.inf
    return r, int(self_hit.sum())
