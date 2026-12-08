"""Reactive obstacle-avoidance layer (pure numpy).

Runs on the raw lidar (+ optional depth-camera point) every control tick, AFTER
the global planner, and can only make the commanded velocity safer:

  1. braking   - swept-circle check along the commanded direction; speed is
                 limited so the drone can always stop before contact.
  2. repulsion - walls closer than `rep_dist` (measured from the drone's
                 circumscribed circle) push the drone away, which also acts as
                 corridor centring.
"""
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class ReactiveParams:
    r_swept: float = 0.44        # drone bubble (m): X500 V2 + 10" props reach 0.377, + 6 cm margin
    stop_margin: float = 0.10    # keep this much free space when stopped
    k_brake: float = 1.5         # allowed speed = k * (free_distance - margin)
    rep_dist: float = 0.25       # repulsion starts at this clearance from the circle
    rep_speed: float = 0.30      # max repulsion speed (m/s)
    rep_norm: float = 3.0
    n_sectors: int = 36


def reactive_filter(v_des, pts: np.ndarray, p: ReactiveParams, vmax: float, horizon: float = None):
    """v_des: (vx, vy) body frame (x fwd, y left).  pts: (N,2) obstacle points,
    body frame, metres.  horizon: only brake for obstacles the bubble would actually touch within
    this distance along v_des (drone -> end of the path segment being flown; the path turns there
    and the next segment is checked then).  None = unlimited (look along v_des forever).
    Returns (vx, vy, info)."""
    vx, vy = float(v_des[0]), float(v_des[1])
    info = {"min_clear": float("inf"), "fwd_free": float("inf"), "limited": False}
    if pts is None or len(pts) == 0:
        return vx, vy, info

    d = np.hypot(pts[:, 0], pts[:, 1])
    info["min_clear"] = float(d.min() - p.r_swept)
    speed = math.hypot(vx, vy)
    allowed = speed
    ux = uy = 0.0

    if speed > 1e-3:
        ux, uy = vx / speed, vy / speed
        along = pts[:, 0] * ux + pts[:, 1] * uy
        lat = np.abs(pts[:, 0] * uy - pts[:, 1] * ux)
        m = (along > 0) & (lat < p.r_swept)
        if m.any():
            contact = along[m] - np.sqrt(np.maximum(p.r_swept ** 2 - lat[m] ** 2, 0.0))
            if horizon is not None:
                contact = contact[contact < horizon]     # bubble would touch it on this segment
        if m.any() and contact.size:
            fc = float(contact.min())
            info["fwd_free"] = fc
            allowed = float(np.clip(p.k_brake * (fc - p.stop_margin), 0.0, speed))
            info["limited"] = allowed < speed - 1e-3

    ox, oy = ux * allowed, uy * allowed

    # repulsion from the nearest return in each angular sector
    ang = np.arctan2(pts[:, 1], pts[:, 0])
    sec = ((ang + math.pi) / (2 * math.pi) * p.n_sectors).astype(int) % p.n_sectors
    mind = np.full(p.n_sectors, np.inf)
    np.minimum.at(mind, sec, d)
    clear = mind - p.r_swept
    w = np.clip((p.rep_dist - clear) / p.rep_dist, 0.0, 1.0)
    w[~np.isfinite(w)] = 0.0
    centre = (np.arange(p.n_sectors) + 0.5) * (2 * math.pi / p.n_sectors) - math.pi
    rx = float(-(w * np.cos(centre)).sum())
    ry = float(-(w * np.sin(centre)).sum())
    mag = math.hypot(rx, ry)
    if mag > 1e-6:
        scale = min(p.rep_speed, p.rep_speed * mag / p.rep_norm) / mag
        ox += rx * scale
        oy += ry * scale

    m2 = math.hypot(ox, oy)
    if m2 > vmax:
        ox, oy = ox * vmax / m2, oy * vmax / m2
    return ox, oy, info
