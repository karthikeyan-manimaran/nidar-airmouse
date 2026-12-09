"""Reactive obstacle-avoidance layer (pure numpy).

Runs on the raw lidar (+ optional depth-camera point) every control tick, AFTER
the global planner, and can only make the commanded velocity safer:

  1. braking   - swept-circle check along the commanded direction; speed is
                 limited so the drone can always stop before contact.
  2. repulsion - walls closer than `rep_dist` (measured from the drone's
                 circumscribed circle) push the drone away, which also acts as
                 corridor centring.

The drone shape is the circumscribed circle r_swept - or, with `motor_xy` set, the real X frame:
a hub disc + 4 prop discs at (+-motor_xy, +-motor_xy) in the body frame, each grown by the same
margin the circle has over the prop-tip reach (r_swept - motor_xy*sqrt2 - prop_r).  Flying with a
held heading, squared up to a 1.0 m corridor, the props reach 0.30 m sideways, not the 0.38 m circle
(Gazebo: with the circle the drone braked in every 1 m corridor).  The circle stays right for TURNING
(the props sweep it) - explore_node only turns with turn_clear of room.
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
    motor_xy: float = 0.0        # m, |x| = |y| of the motors in the body frame (X frame); 0 = circle only
    prop_r: float = 0.127        # m, prop radius (10")
    hub_r: float = 0.15          # m, centre plate + arm roots


def drone_discs(p: ReactiveParams):
    """(cx, cy, R) arrays of the discs that make up the drone shape incl. margin (body frame)."""
    if p.motor_xy <= 0:
        return np.zeros(1), np.zeros(1), np.array([p.r_swept])
    a = p.motor_xy
    margin = p.r_swept - (a * math.sqrt(2.0) + p.prop_r)
    cx = np.array([0.0, a, a, -a, -a])
    cy = np.array([0.0, a, -a, a, -a])
    R = np.array([p.hub_r, p.prop_r, p.prop_r, p.prop_r, p.prop_r]) + margin
    return cx, cy, R


def shape_clearance(pts: np.ndarray, p: ReactiveParams) -> np.ndarray:
    """Distance (m) from every point to the drone shape incl. margin; < 0 = inside."""
    cx, cy, R = drone_discs(p)
    d = np.hypot(pts[:, 0:1] - cx[None, :], pts[:, 1:2] - cy[None, :]) - R[None, :]
    return d.min(axis=1)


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

    clear = shape_clearance(pts, p)
    info["min_clear"] = float(clear.min())
    speed = math.hypot(vx, vy)
    allowed = speed
    ux = uy = 0.0

    if speed > 1e-3:
        ux, uy = vx / speed, vy / speed
        cs = []
        for cx, cy, R in zip(*drone_discs(p)):          # each disc of the shape swept along (ux, uy)
            qx, qy = pts[:, 0] - cx, pts[:, 1] - cy
            along = qx * ux + qy * uy
            lat = np.abs(qx * uy - qy * ux)
            m = (along > 0) & (lat < R)
            if m.any():
                cs.append(along[m] - np.sqrt(np.maximum(R ** 2 - lat[m] ** 2, 0.0)))
        contact = np.concatenate(cs) if cs else np.zeros(0)
        if horizon is not None:
            contact = contact[contact < horizon]         # the shape would touch it on this segment
        if contact.size:
            fc = float(contact.min())
            info["fwd_free"] = fc
            allowed = float(np.clip(p.k_brake * (fc - p.stop_margin), 0.0, speed))
            info["limited"] = allowed < speed - 1e-3

    ox, oy = ux * allowed, uy * allowed

    # repulsion from the nearest return in each angular sector
    ang = np.arctan2(pts[:, 1], pts[:, 0])
    sec = ((ang + math.pi) / (2 * math.pi) * p.n_sectors).astype(int) % p.n_sectors
    clear_s = np.full(p.n_sectors, np.inf)
    np.minimum.at(clear_s, sec, clear)
    clear = clear_s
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
