"""Grid path planning: A*, full Dijkstra, path shortcutting (pure python)."""
import heapq
import math
from typing import List, Optional, Tuple

import numpy as np

SQ2 = math.sqrt(2.0)
_N8 = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
       (-1, -1, SQ2), (-1, 1, SQ2), (1, -1, SQ2), (1, 1, SQ2)]

RC = Tuple[int, int]


def _search(cost: np.ndarray, start: RC, goal: Optional[RC]):
    H, W = cost.shape
    flat = cost.ravel().tolist()
    inf = float("inf")
    g = [inf] * (H * W)
    parent = [-1] * (H * W)
    s = start[0] * W + start[1]
    gi = goal[0] * W + goal[1] if goal is not None else -1
    g[s] = 0.0
    gr, gc = goal if goal is not None else (0, 0)

    def h(r, c):
        if goal is None:
            return 0.0
        dr, dc = abs(r - gr), abs(c - gc)
        return (dr + dc) + (SQ2 - 2.0) * min(dr, dc)   # octile, min cell cost is 1

    heap = [(h(*start), s)]
    closed = bytearray(H * W)
    while heap:
        _, u = heapq.heappop(heap)
        if closed[u]:
            continue
        closed[u] = 1
        if u == gi:
            break
        r, c = divmod(u, W)
        cu = flat[u]
        for dr, dc, step in _N8:
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= H or nc < 0 or nc >= W:
                continue
            v = nr * W + nc
            cv = flat[v]
            if cv == inf or closed[v]:
                continue
            if dr != 0 and dc != 0:       # no corner cutting
                if flat[r * W + nc] == inf or flat[nr * W + c] == inf:
                    continue
            ng = g[u] + step * 0.5 * (cu + cv)
            if ng < g[v]:
                g[v] = ng
                parent[v] = u
                heapq.heappush(heap, (ng + h(nr, nc), v))
    return g, parent, W


def _trace(parent, W, goal: RC) -> List[RC]:
    path = []
    u = goal[0] * W + goal[1]
    while u != -1:
        path.append(divmod(u, W))
        u = parent[u]
    path.reverse()
    return path


def astar(cost: np.ndarray, start: RC, goal: RC) -> Optional[List[RC]]:
    if not np.isfinite(cost[start]) or not np.isfinite(cost[goal]):
        return None
    g, parent, W = _search(cost, start, goal)
    if g[goal[0] * W + goal[1]] == float("inf"):
        return None
    return _trace(parent, W, goal)


def dijkstra_all(cost: np.ndarray, start: RC):
    """Cost-to-reach for every cell + a parent table for path extraction."""
    if not np.isfinite(cost[start]):
        return None
    g, parent, W = _search(cost, start, None)
    dist = np.array(g, dtype=np.float32).reshape(cost.shape)
    return dist, parent, W


def path_from_parent(parent, W, goal: RC) -> List[RC]:
    return _trace(parent, W, goal)


def nearest_traversable(cost: np.ndarray, rc: RC, max_cells: int) -> Optional[RC]:
    """Closest finite-cost cell to rc within max_cells (Chebyshev rings)."""
    H, W = cost.shape
    r0, c0 = rc
    if 0 <= r0 < H and 0 <= c0 < W and np.isfinite(cost[r0, c0]):
        return rc
    best, best_d = None, float("inf")
    for k in range(1, max_cells + 1):
        r_lo, r_hi = max(0, r0 - k), min(H, r0 + k + 1)
        c_lo, c_hi = max(0, c0 - k), min(W, c0 + k + 1)
        if r_lo >= r_hi or c_lo >= c_hi:
            break
        sub = cost[r_lo:r_hi, c_lo:c_hi]
        rr, cc = np.nonzero(np.isfinite(sub))
        if rr.size:
            d = (rr + r_lo - r0) ** 2 + (cc + c_lo - c0) ** 2
            i = int(np.argmin(d))
            if d[i] < best_d:
                best_d, best = d[i], (int(rr[i] + r_lo), int(cc[i] + c_lo))
            if best is not None and k * k >= best_d:
                break
    return best


def _line_clear(dist: np.ndarray, cost: np.ndarray, a: RC, b: RC, min_dist: float) -> bool:
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 2) + 1
    rs = np.linspace(a[0], b[0], n + 1)
    cs = np.linspace(a[1], b[1], n + 1)
    ri = np.rint(rs).astype(int)
    ci = np.rint(cs).astype(int)
    if not np.all(np.isfinite(cost[ri, ci])):
        return False
    return bool(np.all(dist[ri, ci] >= min_dist))


def shortcut(path: List[RC], cost: np.ndarray, dist: np.ndarray, res: float,
             min_clear: float) -> List[RC]:
    """Greedy line-of-sight smoothing that never cuts closer than min_clear (m) to walls.
    `dist` is the costmap distance field in METRES (CostMap.dist); `res` is kept for API compatibility."""
    if len(path) < 3:
        return path
    md = min_clear
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not _line_clear(dist, cost, path[i], path[j], md):
            j -= 1
        out.append(path[j])
        i = j
    return out


def path_length(points) -> float:
    return sum(math.hypot(points[i + 1][0] - points[i][0], points[i + 1][1] - points[i][1])
               for i in range(len(points) - 1))
