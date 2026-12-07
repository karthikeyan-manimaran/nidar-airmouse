"""Occupancy grid -> planning grid + costmap (pure numpy/cv2, no ROS)."""
import math
from dataclasses import dataclass

import cv2
import numpy as np

OCC_THRESH = 65


@dataclass
class GridMap:
    """Boolean planning grid.  Index order is [row=y, col=x]; (ox,oy) is the
    lower-left corner of cell (0,0) in the map frame."""
    occ: np.ndarray
    free: np.ndarray
    unk: np.ndarray
    res: float
    ox: float
    oy: float

    @property
    def shape(self):
        return self.occ.shape

    def w2c(self, x: float, y: float):
        return (int(math.floor((y - self.oy) / self.res)),
                int(math.floor((x - self.ox) / self.res)))

    def c2w(self, r: int, c: int):
        return (self.ox + (c + 0.5) * self.res, self.oy + (r + 0.5) * self.res)

    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.occ.shape[0] and 0 <= c < self.occ.shape[1]

    def free_at(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Vectorised: True where the world point lies in a known-free cell."""
        r = np.floor((ys - self.oy) / self.res).astype(np.int64)
        c = np.floor((xs - self.ox) / self.res).astype(np.int64)
        ok = (r >= 0) & (r < self.occ.shape[0]) & (c >= 0) & (c < self.occ.shape[1])
        out = np.zeros(xs.shape, dtype=bool)
        out[ok] = self.free[r[ok], c[ok]]
        return out


def grid_from_occupancy(data, width: int, height: int, res: float,
                        ox: float, oy: float, factor: int = 2) -> GridMap:
    """Convert a nav_msgs/OccupancyGrid payload to a (coarser) GridMap.

    A coarse block is occupied if ANY fine cell is occupied, free if it holds at
    least one free fine cell (and no occupied), otherwise unknown.
    """
    arr = np.asarray(data, dtype=np.int8).reshape(height, width)
    if factor > 1:
        H = -(-height // factor) * factor
        W = -(-width // factor) * factor
        pad = np.full((H, W), -1, dtype=np.int8)
        pad[:height, :width] = arr
        blocks = pad.reshape(H // factor, factor, W // factor, factor)
        occ = (blocks >= OCC_THRESH).any(axis=(1, 3))
        nfree = ((blocks >= 0) & (blocks < OCC_THRESH)).sum(axis=(1, 3))
        free = (nfree > 0) & ~occ
        unk = ~occ & ~free
        res = res * factor
    else:
        occ = arr >= OCC_THRESH
        free = (arr >= 0) & ~occ
        unk = arr < 0
    return GridMap(occ=occ, free=free, unk=unk, res=res, ox=ox, oy=oy)


@dataclass
class CostMap:
    gm: GridMap
    dist: np.ndarray      # metres to nearest occupied cell
    cost: np.ndarray      # float32, >=1 traversable, inf blocked

    @property
    def blocked(self) -> np.ndarray:
        return ~np.isfinite(self.cost)


def build_costmap(gm: GridMap, r_hard: float = 0.34, soft_w: float = 6.0,
                  soft_decay: float = 0.25, robot_xy=None,
                  robot_relax: float = 0.35) -> CostMap:
    """Blocked: occupied, unknown, or closer than r_hard to an obstacle.
    Cost grows exponentially towards walls so paths prefer the corridor centre.
    Cells within `robot_relax` of the robot are un-blocked (if known free) so the
    drone can always plan its way out of a tight spot (e.g. the launch box)."""
    if gm.occ.any():
        dist = cv2.distanceTransform((~gm.occ).astype(np.uint8), cv2.DIST_L2, 5)
        dist = dist.astype(np.float32) * gm.res
    else:
        dist = np.full(gm.occ.shape, 99.0, dtype=np.float32)

    ok = gm.free & (dist >= r_hard)
    cost = np.full(gm.occ.shape, np.inf, dtype=np.float32)
    cost[ok] = 1.0 + soft_w * np.exp(-(dist[ok] - r_hard) / soft_decay)

    if robot_xy is not None:
        r0, c0 = gm.w2c(*robot_xy)
        n = int(math.ceil(robot_relax / gm.res))
        r_lo, r_hi = max(0, r0 - n), min(gm.occ.shape[0], r0 + n + 1)
        c_lo, c_hi = max(0, c0 - n), min(gm.occ.shape[1], c0 + n + 1)
        if r_lo < r_hi and c_lo < c_hi:
            rr, cc = np.mgrid[r_lo:r_hi, c_lo:c_hi]
            near = (rr - r0) ** 2 + (cc - c0) ** 2 <= n * n
            sub = cost[r_lo:r_hi, c_lo:c_hi]
            fr = gm.free[r_lo:r_hi, c_lo:c_hi]
            sub[near & fr & ~np.isfinite(sub)] = 1.0 + soft_w
    return CostMap(gm=gm, dist=dist, cost=cost)
