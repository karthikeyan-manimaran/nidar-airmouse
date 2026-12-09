"""Frontier detection + selection (pure numpy/cv2)."""
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .costmap import CostMap


@dataclass
class Frontier:
    rep: Tuple[int, int]             # representative cell (row, col), always traversable
    centroid_xy: Tuple[float, float]
    size: int                        # number of cells
    fallback: bool = False           # camera goal INSIDE an unseen blob (no turnable viewpoint): last resort


def find_frontiers(cm: CostMap, min_size: int = 3) -> List[Frontier]:
    """Traversable known-free cells that touch unknown space, clustered."""
    gm = cm.gm
    unk_near = cv2.dilate(gm.unk.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    mask = gm.free & np.isfinite(cm.cost) & unk_near
    if not mask.any():
        return []
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out: List[Frontier] = []
    for i in range(1, n):
        size = int(stats[i, cv2.CC_STAT_AREA])
        if size < min_size:
            continue
        rr, cc = np.nonzero(labels == i)
        mr, mc = rr.mean(), cc.mean()
        k = int(np.argmin((rr - mr) ** 2 + (cc - mc) ** 2))
        rep = (int(rr[k]), int(cc[k]))
        out.append(Frontier(rep=rep, centroid_xy=gm.c2w(mr - 0.5, mc - 0.5), size=size))
    return out


def select_frontier(frontiers: Sequence[Frontier], dist: np.ndarray, res: float,
                    robot_xy, robot_yaw: float, gm,
                    prev_goal_xy: Optional[Tuple[float, float]] = None,
                    blacklist: Sequence[Tuple[float, float]] = (),
                    blacklist_radius: float = 0.6,
                    turn_w: float = 0.25, size_w: float = 0.03,
                    hysteresis: float = 0.8) -> Optional[Tuple[Frontier, float]]:
    """Pick the cheapest reachable frontier.

    score = path cost (m) + turn penalty - small size bonus - hysteresis bonus
    for the frontier we were already heading to (prevents dithering).
    """
    best, best_score = None, float("inf")
    for f in frontiers:
        d = float(dist[f.rep])
        if not math.isfinite(d):
            continue
        wx, wy = gm.c2w(*f.rep)
        if any(math.hypot(wx - bx, wy - by) < blacklist_radius for bx, by in blacklist):
            continue
        ang = math.atan2(wy - robot_xy[1], wx - robot_xy[0])
        dturn = abs((ang - robot_yaw + math.pi) % (2 * math.pi) - math.pi)
        score = d * res + turn_w * dturn - size_w * min(f.size, 20) * res * 10
        if prev_goal_xy is not None and math.hypot(wx - prev_goal_xy[0], wy - prev_goal_xy[1]) < 0.8:
            score -= hysteresis
        if score < best_score:
            best, best_score = f, score
    return (best, best_score) if best is not None else None
