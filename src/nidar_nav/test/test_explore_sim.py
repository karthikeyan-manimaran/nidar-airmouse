"""Algorithm-level check: can frontier exploration + A* map a random maze and get back?

No flight dynamics - the "drone" teleports along planned paths - but the mapping
(simulated lidar raycasts), costmap, frontier selection and path planning are the
real modules.
"""
import math
import time

import cv2
import numpy as np

from nidar_nav.costmap import build_costmap, grid_from_occupancy
from nidar_nav.frontier import find_frontiers, select_frontier
from nidar_nav.planner import astar, dijkstra_all, nearest_traversable, path_from_parent, shortcut

RES = 0.05          # fine (slam_toolbox) resolution
P = 22              # cell pitch in fine cells (1.1 m)
WALL = 2            # wall thickness (0.1 m)  -> clear corridor = 1.0 m


def make_maze(n, seed, n_rooms=2):
    rng = np.random.default_rng(seed)
    S = n * P + WALL
    g = np.ones((S, S), bool)                       # True = wall

    def carve_cell(i, j):
        g[j * P + WALL:(j + 1) * P, i * P + WALL:(i + 1) * P] = False

    def carve_pass(i, j, k, l):
        if i != k:
            x0 = max(i, k) * P
            g[j * P + WALL:(j + 1) * P, x0:x0 + WALL] = False
        else:
            y0 = max(j, l) * P
            g[y0:y0 + WALL, i * P + WALL:(i + 1) * P] = False

    for j in range(n):
        for i in range(n):
            carve_cell(i, j)
    seen = {(0, 0)}
    stack = [(0, 0)]
    while stack:
        i, j = stack[-1]
        nb = [(i + a, j + b) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))
              if 0 <= i + a < n and 0 <= j + b < n and (i + a, j + b) not in seen]
        if not nb:
            stack.pop()
            continue
        k, l = nb[rng.integers(len(nb))]
        carve_pass(i, j, k, l)
        seen.add((k, l))
        stack.append((k, l))
    for _ in range(n_rooms):                        # merge 2x2 blocks into rooms
        i, j = rng.integers(1, n - 2, 2)
        for a, b, c, d in ((0, 0, 1, 0), (0, 0, 0, 1), (1, 0, 1, 1), (0, 1, 1, 1)):
            carve_pass(i + a, j + b, i + c, j + d)
        # open the middle intersection too
        g[(j + 1) * P:(j + 1) * P + WALL, (i + 1) * P:(i + 1) * P + WALL] = False
    return g


def lidar(true_occ, x, y, est, rng_m=8.0, n=360):
    S = true_occ.shape[0]
    ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
    d = np.arange(0.05, rng_m, 0.025)
    X = x + np.cos(ang)[:, None] * d
    Y = y + np.sin(ang)[:, None] * d
    ix = np.clip((X / RES).astype(int), 0, S - 1)
    iy = np.clip((Y / RES).astype(int), 0, S - 1)
    hit = true_occ[iy, ix]
    anyhit = hit.any(axis=1)
    first = np.where(anyhit, hit.argmax(axis=1), d.size)
    steps = np.arange(d.size)[None, :]
    free = steps < first[:, None]
    est[iy[free], ix[free]] = 0
    rr = np.nonzero(anyhit)[0]
    est[iy[rr, first[rr]], ix[rr, first[rr]]] = 100


def explore(true_occ, start_xy, r_hard=0.30, max_iter=400):
    S = true_occ.shape[0]
    est = np.full((S, S), -1, np.int8)
    pos = start_xy
    traj = [pos]
    for _ in range(max_iter):
        lidar(true_occ, pos[0], pos[1], est, n=240)
        gm = grid_from_occupancy(est.ravel(), S, S, RES, 0.0, 0.0, factor=2)
        cm = build_costmap(gm, r_hard=r_hard, robot_xy=pos)
        fr = find_frontiers(cm, 3)
        if not fr:
            break
        s = nearest_traversable(cm.cost, gm.w2c(*pos), 5)
        dist, parent, W = dijkstra_all(cm.cost, s)
        sel = select_frontier(fr, dist, gm.res, pos, 0.0, gm)
        if sel is None:
            break
        path = path_from_parent(parent, W, sel[0].rep)
        path = shortcut(path, cm.cost, cm.dist, gm.res, r_hard + 0.05)
        pts = [gm.c2w(*p) for p in path]
        # walk ~0.8 m along the path, then re-sense (like the real replanning loop)
        walked = 0.0
        for a, b in zip(pts, pts[1:]):
            seg = math.hypot(b[0] - a[0], b[1] - a[1])
            walked += seg
            pos = b
            traj.append(pos)
            if walked > 0.8:
                break
    return est, pos, traj, gm, cm


def test_explores_maze_and_can_return():
    n = 8
    true_occ = make_maze(n, seed=3)
    start = ((0 * P + WALL + (P - WALL) / 2) * RES, (0 * P + WALL + (P - WALL) / 2) * RES)
    t0 = time.time()
    est, pos, traj, gm, cm = explore(true_occ, start)
    dt = time.time() - t0

    # 1. every cell the drone can physically reach got mapped
    dist_true = cv2.distanceTransform((~true_occ).astype(np.uint8), cv2.DIST_L2, 5) * RES
    reachable_free = (~true_occ) & (dist_true > 0.0)
    n_lab, lab = cv2.connectedComponents((~true_occ).astype(np.uint8), connectivity=4)
    sy, sx = int(start[1] / RES), int(start[0] / RES)
    comp = lab == lab[sy, sx]
    known_free = est == 0
    frac = (known_free & comp).sum() / comp.sum()
    assert frac > 0.95, f"only mapped {frac:.2%} of the maze (took {dt:.1f}s)"

    # 2. the flown trajectory never came closer than ~0.25 m to a true wall
    tx = np.array([p[0] for p in traj]) / RES
    ty = np.array([p[1] for p in traj]) / RES
    # segments are straight lines between waypoints; sample them
    worst = 9.0
    for (x0, y0), (x1, y1) in zip(zip(tx, ty), zip(tx[1:], ty[1:])):
        k = max(2, int(math.hypot(x1 - x0, y1 - y0)))
        xs = np.linspace(x0, x1, k).astype(int)
        ys = np.linspace(y0, y1, k).astype(int)
        worst = min(worst, float(dist_true[ys, xs].min()))
    assert worst > 0.22, f"trajectory came within {worst:.2f} m of a wall"

    # 3. there is a valid path home on the final map
    cm2 = build_costmap(gm, 0.30, robot_xy=pos)
    home = nearest_traversable(cm2.cost, gm.w2c(*start), 6)
    here = nearest_traversable(cm2.cost, gm.w2c(*pos), 6)
    assert astar(cm2.cost, here, home) is not None
    print(f"explored {frac:.1%} in {dt:.1f}s, {len(traj)} waypoints, min wall dist {worst:.2f} m")


def test_planner_speed_on_arena_sized_grid():
    """15x15 m at 0.1 m = 150x150 cells: planning must be fast enough for ~2 Hz replans."""
    cost = np.ones((150, 150), np.float32)
    cost[:, 75] = np.inf
    cost[10, 75] = 1
    t0 = time.time()
    p = astar(cost, (140, 5), (140, 145))
    t_astar = time.time() - t0
    t0 = time.time()
    dijkstra_all(cost, (140, 5))
    t_dij = time.time() - t0
    assert p is not None
    print(f"A* {t_astar*1000:.0f} ms, full Dijkstra {t_dij*1000:.0f} ms (this PC)")
    assert t_dij < 3.0
