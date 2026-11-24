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
