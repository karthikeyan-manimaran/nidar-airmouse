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


def explore(true_occ, start_xy, r_hard=0.34, max_iter=400):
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
            if walked + seg > 0.8:                   # stop exactly 0.8 m along the path
                k = (0.8 - walked) / seg
                pos = (a[0] + k * (b[0] - a[0]), a[1] + k * (b[1] - a[1]))
                traj.append(pos)
                break
            walked += seg
            pos = b
            traj.append(pos)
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
    cm2 = build_costmap(gm, 0.34, robot_xy=pos)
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


def test_explorer_class_maps_maze_inside_geofence_and_plans_home():
    """explorer.Explorer (what explore_node flies): X500 r_hard 0.50 needs >= 1.0 m openings
    (+ ~0.1 m lost to the 0.1 m planning grid), so the maze uses 1.5 m cells (1.4 m corridors)."""
    from nidar_nav.explorer import ExploreParams, Explorer
    global P
    P_old, P = P, 30
    try:
        n = 6
        true_occ = make_maze(n, seed=5, n_rooms=1)
        S = true_occ.shape[0]
        start = ((WALL + (P - WALL) / 2) * RES, (WALL + (P - WALL) / 2) * RES)
        ex = Explorer(ExploreParams(geofence=20.0))
        ex.home = start
        est = np.full((S, S), -1, np.int8)
        pos, yaw, traj, plans = start, 0.0, [start], 0
        t0 = time.time()
        for _ in range(500):
            lidar(true_occ, pos[0], pos[1], est, n=240)
            gm = ex.grid(est.ravel(), S, S, RES, 0.0, 0.0)
            pl = ex.plan(gm, pos, yaw)
            plans += 1
            if pl.status != "GOAL":
                break
            walked, reached = 0.0, True
            for a, b in zip(pl.path, pl.path[1:]):          # fly 0.5 m, then re-sense + replan (1 s at 0.3 m/s)
                yaw = math.atan2(b[1] - a[1], b[0] - a[0])
                seg = math.dist(a, b)
                if walked + seg > 0.5:
                    k = (0.5 - walked) / seg
                    pos = (a[0] + k * (b[0] - a[0]), a[1] + k * (b[1] - a[1]))
                    traj.append(pos)
                    reached = False
                    break
                walked += seg
                pos = b
                traj.append(pos)
            if reached:                  # at the end of the path (stand-off point of the frontier)
                ex.give_up(pl.goal)
        dt = time.time() - t0
        assert pl.status == "DONE", pl.status
        n_lab, lab = cv2.connectedComponents((~true_occ).astype(np.uint8), connectivity=4)
        comp = lab == lab[int(start[1] / RES), int(start[0] / RES)]
        frac = ((est == 0) & comp).sum() / comp.sum()
        assert frac > 0.95, f"mapped only {frac:.1%}"
        dist_true = cv2.distanceTransform((~true_occ).astype(np.uint8), cv2.DIST_L2, 5) * RES
        worst = 9.0
        for (x0, y0), (x1, y1) in zip(traj, traj[1:]):
            k = max(2, int(math.dist((x0, y0), (x1, y1)) / RES) * 2)
            xs = (np.linspace(x0, x1, k) / RES).astype(int)
            ys = (np.linspace(y0, y1, k) / RES).astype(int)
            worst = min(worst, float(dist_true[ys, xs].min()))
        assert worst > 0.45, f"path came within {worst:.2f} m of a wall (X500 bubble 0.44)"
        gm = ex.grid(est.ravel(), S, S, RES, 0.0, 0.0)
        home = ex.plan_to(gm, pos, start)
        assert home.status == "GOAL" and math.dist(home.path[-1], start) < 0.3
        print(f"Explorer: {frac:.1%} mapped, {plans} plans in {dt:.1f}s, min wall {worst:.2f} m, "
              f"home path {home.length:.1f} m")
    finally:
        P = P_old


def test_explorer_geofence_limits_exploration():
    """Open 20x20 m hall, geofence 3 m: exploration ends without leaving the circle."""
    from nidar_nav.explorer import ExploreParams, Explorer
    S = 400
    true_occ = np.zeros((S, S), bool)
    true_occ[:2, :] = true_occ[-2:, :] = true_occ[:, :2] = true_occ[:, -2:] = True
    start = (10.0, 10.0)
    ex = Explorer(ExploreParams(geofence=3.0))
    ex.home = start
    est = np.full((S, S), -1, np.int8)
    pos = start
    for _ in range(100):
        lidar(true_occ, pos[0], pos[1], est, rng_m=4.0, n=240)
        pl = ex.plan(ex.grid(est.ravel(), S, S, RES, 0.0, 0.0), pos, 0.0)
        if pl.status != "GOAL":
            break
        assert all(math.dist(p, start) <= 3.0 + 0.15 for p in pl.path)
        pos = pl.path[-1]
        ex.give_up(pl.goal)
    assert pl.status == "DONE"


def _explore_with_explorer(true_occ, start, step=0.5, max_plans=600):
    from nidar_nav.explorer import ExploreParams, Explorer
    S = true_occ.shape[0]
    ex = Explorer(ExploreParams(geofence=30.0))
    ex.home = start
    est = np.full((S, S), -1, np.int8)
    pos, yaw, traj = start, 0.0, [start]
    pl = None
    for _ in range(max_plans):
        lidar(true_occ, pos[0], pos[1], est, rng_m=10.0, n=720)
        pl = ex.plan(ex.grid(est.ravel(), S, S, RES, 0.0, 0.0), pos, yaw)
        if pl.status != "GOAL":
            break
        walked, reached = 0.0, True
        for a, b in zip(pl.path, pl.path[1:]):
            yaw = math.atan2(b[1] - a[1], b[0] - a[0])
            seg = math.dist(a, b)
            if walked + seg > step:
                k = (step - walked) / seg
                pos = (a[0] + k * (b[0] - a[0]), a[1] + k * (b[1] - a[1]))
                traj.append(pos)
                reached = False
                break
            walked += seg
            pos = b
            traj.append(pos)
        if reached:
            ex.give_up(pl.goal)
    return ex, est, pos, traj, pl


def _min_wall(traj, true_occ):
    dist_true = cv2.distanceTransform((~true_occ).astype(np.uint8), cv2.DIST_L2, 5) * RES - RES / 2
    worst = 9.0
    for (x0, y0), (x1, y1) in zip(traj, traj[1:]):
        k = max(2, int(math.dist((x0, y0), (x1, y1)) / RES) * 3)
        xs = (np.linspace(x0, x1, k) / RES).astype(int)
        ys = (np.linspace(y0, y1, k) / RES).astype(int)
        worst = min(worst, float(dist_true[ys, xs].min()))
    return worst


def _maze_1m(wall_cells, seed):
    """Maze with EXACTLY 1.0 m corridors (20 cells) and the given wall thickness."""
    global P, WALL
    P_old, W_old = P, WALL
    P, WALL = 20 + wall_cells, wall_cells
    try:
        occ = make_maze(5, seed=seed, n_rooms=0)
        start = ((WALL + 10) * RES, (WALL + 10) * RES)
    finally:
        P, WALL = P_old, W_old
    return occ, start


def test_explorer_1m_corridors_thin_and_thick_walls():
    """Worst case of the competition maze: 1.0 m corridors (X500 prop span 0.754 m -> 0.12 m each
    side), walls 5 cm and 30 cm.  Must explore everything AND keep the props off the walls."""
    for wall_cells, seed in ((1, 11), (6, 12), (1, 13)):
        occ, start = _maze_1m(wall_cells, seed)
        ex, est, pos, traj, pl = _explore_with_explorer(occ, start)
        assert pl.status == "DONE", pl.status
        lab = cv2.connectedComponents((~occ).astype(np.uint8), connectivity=4)[1]
        comp = lab == lab[int(start[1] / RES), int(start[0] / RES)]
        frac = ((est == 0) & comp).sum() / comp.sum()
        worst = _min_wall(traj, occ)
        print(f"1 m maze, walls {wall_cells * 5} cm: mapped {frac:.1%}, closest wall {worst:.3f} m "
              f"(prop tips 0.377)")
        assert frac > 0.95, f"walls {wall_cells * 5} cm: mapped only {frac:.1%}"
        assert worst > 0.42, f"walls {wall_cells * 5} cm: path {worst:.3f} m from a wall"
        home = ex.plan_to(ex.grid(est.ravel(), occ.shape[0], occ.shape[0], RES, 0, 0), pos, start)
        assert home.status == "GOAL"


def test_camera_goal_looks_into_room_seen_only_by_lidar():
    """Corridor (seen by the camera) with a 2x2 m side room behind a 1 m door: the lidar mapped the room
    from the corridor, the camera did not look in -> a camera goal with a view into the room."""
    from nidar_nav.costmap import GridMap
    from nidar_nav.explorer import ExploreParams, Explorer
    from nidar_nav.planner import dijkstra_all
    res = 0.05
    H, W = 120, 160                                   # 6 x 8 m
    occ = np.zeros((H, W), bool)
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    occ[40, :] = True                                 # corridor y 0..2 m, rooms above
    occ[40, 60:80] = False                            # 1 m door at x 3..4 m
    occ[41:, 100] = True                              # room x 0..5 m, y 2..6 m
    free = ~occ
    free[41:, 101:] = False                           # never seen at all (unknown)
    unk = ~occ & ~free
    gm = GridMap(occ=occ, free=free, unk=unk, res=res, ox=0.0, oy=0.0)
    seen = np.zeros((H, W), bool)
    seen[1:40, :] = True                              # camera saw the corridor only
    ex = Explorer(ExploreParams(geofence=20.0))
    ex.home = (1.0, 1.0)
    pl = ex.plan(gm, (1.0, 1.0), 0.0, seen=(seen, 0.0, 0.0, res))
    assert pl.status == "GOAL"
    gx, gy = pl.goal
    lx, ly = pl.look_at if pl.look_at else (None, None)
    # either the lidar frontier (unknown part) or the camera room goal - make the lidar part known:
    gm2 = GridMap(occ=occ, free=~occ, unk=np.zeros_like(occ), res=res, ox=0.0, oy=0.0)
    seen2 = seen.copy()
    seen2[41:, 101:] = True
    ex2 = Explorer(ExploreParams(geofence=20.0))
    ex2.home = (1.0, 1.0)
    pl2 = ex2.plan(gm2, (1.0, 1.0), 0.0, seen=(seen2, 0.0, 0.0, res))
    assert pl2.status == "GOAL" and pl2.look_at is not None, pl2
    lx, ly = pl2.look_at
    assert 2.0 < ly < 6.0 and lx < 5.0, pl2.look_at                  # looks into the room
    gx, gy = pl2.goal
    assert math.dist((gx, gy), (lx, ly)) <= 2.2 + 1.5
    # everything seen -> DONE
    ex3 = Explorer(ExploreParams(geofence=20.0))
    ex3.home = (1.0, 1.0)
    pl3 = ex3.plan(gm2, (1.0, 1.0), 0.0, seen=(np.ones_like(seen), 0.0, 0.0, res))
    assert pl3.status == "DONE"


def test_lidar_contact_gets_a_viewpoint_with_line_of_sight_first():
    """Everything mapped and seen; a lidar contact (person-sized object) sits in the room behind the
    door -> the next goal is a viewpoint 1.0 .. 2.2 m from it with a clear view, and look_at = contact."""
    from nidar_nav.costmap import GridMap
    from nidar_nav.explorer import ExploreParams, Explorer
    res = 0.05
    H, W = 120, 160
    occ = np.zeros((H, W), bool)
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    occ[40, :] = True
    occ[40, 60:80] = False                            # 1 m door at x 3..4 m
    cx, cy = 1.5, 4.0                                 # contact in the room, NOT visible from the corridor start
    occ[78:82, 28:32] = True                          # the object itself (lidar)
    gm = GridMap(occ=occ, free=~occ, unk=np.zeros_like(occ), res=res, ox=0.0, oy=0.0)
    seen = np.ones((H, W), bool)
    ex = Explorer(ExploreParams(geofence=20.0))
    ex.home = (6.0, 1.0)
    pl = ex.plan(gm, (6.0, 1.0), 0.0, seen=(seen, 0.0, 0.0, res), contacts=[(cx, cy)])
    assert pl.status == "GOAL" and pl.contact == (cx, cy) and pl.look_at == (cx, cy), pl
    gx, gy = pl.goal
    assert 1.0 - 0.05 <= math.dist((gx, gy), (cx, cy)) <= 2.2 + 0.05
    # line of sight from the viewpoint to the near side of the contact
    n = 200
    for t in np.linspace(0, 1, n)[:-int(0.3 / math.dist((gx, gy), (cx, cy)) * n) - 1]:
        x, y = gx + (cx - gx) * t, gy + (cy - gy) * t
        assert not occ[int(y / res), int(x / res)]
    # that viewpoint given up (blocked) -> another viewpoint for the same contact, never the given-up one
    #   (Gazebo run 6: the same blacklisted viewpoint came back every plan and the drone hovered 4 min)
    ex.give_up(pl.goal)
    pl2 = ex.plan(gm, (6.0, 1.0), 0.0, seen=(seen, 0.0, 0.0, res), contacts=[(cx, cy)])
    assert pl2.status == "GOAL" and pl2.contact == (cx, cy), pl2
    assert math.dist(pl2.goal, pl.goal) >= ex.p.blacklist_radius
    # no contact -> DONE (everything mapped and seen)
    ex2 = Explorer(ExploreParams(geofence=20.0))
    ex2.home = (6.0, 1.0)
    assert ex2.plan(gm, (6.0, 1.0), 0.0, seen=(seen, 0.0, 0.0, res)).status == "DONE"


def test_lidar_hits_one_cell_inside_a_mapped_wall_do_not_close_a_1m_corridor():
    """A wall on a cell boundary or a little pose jitter puts lidar hits one cell nearer than the
    SLAM wall. Marking them turns 0.9 m into 0.8 m, too little for the 0.42 m keep-out. They are the same
    wall, so they are dropped. A real obstacle in the middle of the corridor must still be kept."""
    from nidar_nav.explorer import Explorer, ExploreParams
    H, W = 18, 80                                         # 1 m corridor whose 1 cm walls SLAM put in
    occ = np.zeros((H + 2, W), bool)                      # rows 0 and 19 -> 18 free cells (0.9 m)
    occ[0, :] = occ[-1, :] = True
    ex = Explorer(ExploreParams())
    gm = ex.grid(np.where(occ, 100, 0).astype(np.int8).ravel(), W, H + 2, RES, 0.0, 0.0)
    xs = np.linspace(0.1, 3.9, 200)
    jitter = np.r_[np.c_[xs, np.full_like(xs, 0.06)], np.c_[xs, np.full_like(xs, 0.94)]]  # 1 cm inside
    robot, goal = (0.3, 0.5), (3.7, 0.5)
    assert ex.plan_to(gm, robot, goal, jitter).status == "GOAL"
    box = np.c_[np.full(20, 2.0), np.linspace(0.3, 0.8, 20)]                               # 0.5 m in the middle
    assert ex.plan_to(gm, robot, goal, np.r_[jitter, box]).status != "GOAL"
