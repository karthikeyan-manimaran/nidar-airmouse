"""Camera + lidar fusion for survivor range (pure numpy).

The YOLO box gives a *bearing*; the D455 depth gives a first range estimate.
If the 2D lidar has returns on that bearing (within the box's angular width)
whose range agrees with the depth estimate, the lidar range is used instead:
it is far more precise than stereo depth beyond ~2 m.  A survivor lying on the
floor is below the lidar plane -> no agreeing returns -> depth is kept.
"""
import math

import numpy as np


def refine_range(scan_xy: np.ndarray, origin_xy, bearing: float, half_width: float,
                 depth_range: float, gate: float = 0.45, min_hits: int = 2):
    """scan_xy: (N,2) lidar points in the base frame.  origin_xy: camera position in
    the base frame.  bearing: horizontal direction of the detection ray (base frame).
    half_width: angular half-width of the box.  depth_range: horizontal range from
    depth.  Returns (range, n_hits) or (None, 0)."""
    if scan_xy is None or len(scan_xy) == 0 or not math.isfinite(depth_range):
        return None, 0
    rel = scan_xy - np.asarray(origin_xy, dtype=float)[None, :]
    d = np.hypot(rel[:, 0], rel[:, 1])
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    dang = np.abs((ang - bearing + math.pi) % (2 * math.pi) - math.pi)
    m = (dang <= half_width) & (np.abs(d - depth_range) <= gate)
    n = int(m.sum())
    if n < min_hits:
        return None, n
    return float(np.median(d[m])), n


def free_range(scan_xy: np.ndarray, origin_xy, bearing: float, half_width: float = math.radians(1.5),
               min_hits: int = 2):
    """How far the lidar sees along `bearing` (base frame): 20th percentile of the hit ranges within
    +-half_width.  A survivor estimated well BEYOND this is behind a wall (e.g. a mannequin seen through a
    door: the frame hides the near part, the box bottom is the far part -> floor range too long).
    None when the beam window has too few hits (open space / out of range)."""
    if scan_xy is None or len(scan_xy) == 0:
        return None
    rel = scan_xy - np.asarray(origin_xy, dtype=float)[None, :]
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    m = np.abs((ang - bearing + math.pi) % (2 * math.pi) - math.pi) <= half_width
    if int(m.sum()) < min_hits:
        return None
    return float(np.percentile(np.hypot(rel[m, 0], rel[m, 1]), 20))


def floor_point(T_map_cam: np.ndarray, u: float, v: float, fx: float, fy: float, cx: float, cy: float,
                floor_z: float, min_down_deg: float = 4.0):
    """Where the camera ray through pixel (u, v) meets the floor plane z = floor_z (map frame).

    For a survivor ON THE FLOOR the bottom edge of the YOLO box is where the body touches the floor, so
    this gives a range without any depth sensor (stereo depth missing / unsynced, or no calibration).
    Accuracy depends on the height and the tilt: at 1.2 m height a 1 deg pitch error moves a point at
    2 m by ~6 cm, at 3 m by ~13 cm.  Rays that point less than min_down_deg below the horizon are
    rejected (range would explode).  T_map_cam: 4x4 map <- camera OPTICAL frame.
    Returns (x, y, ground_range_from_camera) or None."""
    d_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
    d = T_map_cam[:3, :3] @ d_cam
    o = T_map_cam[:3, 3]
    n = float(np.linalg.norm(d))
    if n < 1e-9 or d[2] / n > -math.sin(math.radians(min_down_deg)):
        return None
    t = (floor_z - o[2]) / d[2]
    if t <= 0:
        return None
    p = o + t * d
    return float(p[0]), float(p[1]), float(math.hypot(p[0] - o[0], p[1] - o[1]))
