"""Lidar compass + scan levelling (pure numpy).

LIDAR COMPASS ("Manhattan world" heading):
  Maze walls run along two perpendicular directions.  The dominant wall
  direction seen in one 2D scan therefore gives the drone's heading modulo
  90 deg - an ABSOLUTE yaw measurement that does not drift (cf. Gallant &
  Marshall, "The LiDAR Compass"; Manhattan-world yaw aiding for drones).
  Combined with a gyro (which resolves the 90-deg ambiguity) yaw error stays
  bounded for the whole flight.

SCAN LEVELLING:
  A 2D lidar on a drone tilts with roll/pitch.  Ranges then get longer (1/cos)
  and, at larger tilts, hit the floor/ceiling.  Projecting each beam with the
  IMU attitude into the gravity-levelled plane keeps SLAM walls sharp while
  the drone accelerates.
"""
import math

import numpy as np

HALF_PI = math.pi / 2.0


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def wrap_quarter(a):
    """Map an angle into [-pi/4, pi/4)  (directions modulo 90 deg)."""
    return (a + math.pi / 4.0) % HALF_PI - math.pi / 4.0


def dominant_axis(pts: np.ndarray, step: int = 3, min_len: float = 0.04, max_len: float = 0.35):
    """pts: (N,2) scan points IN SCAN ORDER (body frame).
    Returns (theta, strength, n): theta = dominant wall direction mod 90 deg in
    [-pi/4, pi/4); strength in [0,1] (1 = all segments perfectly axis-aligned)."""
    if pts is None or len(pts) < 2 * step + 10:
        return 0.0, 0.0, 0
    d = pts[step:] - pts[:-step]
    L = np.hypot(d[:, 0], d[:, 1])
    m = (L > min_len) & (L < max_len)          # same-surface neighbours only
    if m.sum() < 20:
        return 0.0, 0.0, int(m.sum())
    a = np.arctan2(d[m, 1], d[m, 0])
    w = L[m]
    C = float(np.sum(w * np.cos(4.0 * a)))     # 4x angle: 0/90/180/270 deg all map together
    S = float(np.sum(w * np.sin(4.0 * a)))
    strength = math.hypot(C, S) / float(np.sum(w))
    theta = wrap_quarter(math.atan2(S, C) / 4.0)
    return theta, strength, int(m.sum())


class LidarCompass:
    """Turns dominant-axis observations into absolute yaw measurements.
    The maze axis direction (in the odom frame) is learned from the first
    strong observations; afterwards each scan yields yaw = axis - theta_body,
    resolved to the 90-deg branch nearest the current estimate."""

    def __init__(self, min_strength: float = 0.55, gate_deg: float = 8.0, learn_n: int = 10):
        self.min_strength = min_strength
        self.gate = math.radians(gate_deg)
        self.learn_n = learn_n
        self._learn = []
        self.axis = None

    def measure(self, theta_body: float, strength: float, yaw_est: float):
        """Returns an absolute yaw measurement or None."""
        if strength < self.min_strength:
            return None
        axis_obs = wrap_quarter(yaw_est + theta_body)
        if self.axis is None:
            self._learn.append(axis_obs)
            if len(self._learn) >= self.learn_n:
                # circular mean on the 90-deg circle
                c = sum(math.cos(4 * a) for a in self._learn)
                s = sum(math.sin(4 * a) for a in self._learn)
                self.axis = wrap_quarter(math.atan2(s, c) / 4.0)
            return None
        yaw_meas = self.axis - theta_body
        k = round((yaw_est - yaw_meas) / HALF_PI)
        yaw_meas = wrap(yaw_meas + k * HALF_PI)
        if abs(wrap(yaw_meas - yaw_est)) > self.gate:
            return None                        # not a wall-aligned view / gyro jumped: don't trust
        return yaw_meas


def level_scan(ranges: np.ndarray, angles: np.ndarray, roll: float, pitch: float,
               laser_yaw: float = 0.0, height=None, ceiling: float = 2.44,
               margin: float = 0.15):
    """Project a tilted 2D scan into the levelled plane.
    Returns new ranges on the SAME angle grid (inf where no return).
    Points that hit the floor or ceiling (needs `height` above floor) are dropped."""
    r = np.asarray(ranges, dtype=np.float64)
    ok = np.isfinite(r) & (r > 0)
    x = np.where(ok, r * np.cos(angles), 0.0)
    y = np.where(ok, r * np.sin(angles), 0.0)
    # laser -> base yaw, then tilt (roll about x, pitch about y), back to laser yaw
    cy, sy = math.cos(laser_yaw), math.sin(laser_yaw)
    xb, yb = cy * x - sy * y, sy * x + cy * y
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    # R = Ry(pitch) @ Rx(roll), applied to (xb, yb, 0)
    xl = cp * xb + sp * sr * yb
    yl = cr * yb
    zl = -sp * xb + cp * sr * yb
    xs, ys = cy * xl + sy * yl, -sy * xl + cy * yl       # back into laser yaw
    if height is not None:
        ok &= (zl > -(height - margin)) & (zl < (ceiling - height - margin))
    rh = np.hypot(xs, ys)
    ah = np.arctan2(ys, xs)
    out = np.full(r.shape, np.inf)
    if not ok.any():
        return out
    inc = (angles[-1] - angles[0]) / max(1, len(angles) - 1)
    idx = np.round((wrap(ah[ok] - angles[0])) / inc).astype(int) % len(angles)
    np.minimum.at(out, idx, rh[ok])
    return out
