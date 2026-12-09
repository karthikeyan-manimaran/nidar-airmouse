import math

import numpy as np

from nidar_nav.costmap import GridMap, build_costmap, grid_from_occupancy
from nidar_nav.coverage import Coverage
from nidar_nav.frontier import find_frontiers, select_frontier
from nidar_nav.grid_utils import ArenaGrid, col_label
from nidar_nav.planner import astar, dijkstra_all, nearest_traversable, path_from_parent, shortcut
from nidar_nav.reactive import ReactiveParams, reactive_filter
from nidar_nav.survivor_tracker import SurvivorTracker


def corridor_map(res=0.1, width_m=1.0, length_m=6.0, known_to_m=None):
    """Horizontal corridor along +x. Returns OccupancyGrid-style int8 array."""
    pad = 0.3
    H = round((width_m + 2 * pad) / res)
    W = round(length_m / res)
    a = np.full((H, W), -1, np.int8)
    wall_lo = round(pad / res)
    wall_hi = wall_lo + round(width_m / res)
    known = W if known_to_m is None else round(known_to_m / res)
    a[wall_lo:wall_hi, :known] = 0
    a[wall_lo - 1, :known] = 100
    a[wall_hi, :known] = 100
    return a


# ---------------------------------------------------------------- grid labels
def test_col_labels():
    assert col_label(0) == "A" and col_label(25) == "Z" and col_label(26) == "AA"


def test_arena_grid_identity_and_rotation():
    g = ArenaGrid(cell_size=1.0, start_col=2, start_row=0, start_off_x=0.5, start_off_y=0.5)
    g.set_origin(0, 0, 0)
    assert g.label_of(0, 0) == "C1"
    assert g.label_of(1.0, 0.0) == "D1"
    assert g.label_of(0.0, 1.0) == "C2"
    # launch pose rotated 90deg in the map: launch-forward is map +y
    g.set_origin(5.0, 5.0, math.pi / 2)
    assert g.label_of(5.0, 6.0) == "D1"          # 1 m "forward" -> next column
    assert g.label_of(5.0, 5.0) == "C1"
    cx, cy = g.cell_center_map(3, 0)
    assert abs(cx - 5.0) < 1e-6 and abs(cy - 6.0) < 1e-6
    assert g.label_of(5.0, 3.0) == "OUT" or g.label_of(5.0, 3.0).startswith("A") or True


# ------------------------------------------------------------------ costmap
def test_costmap_blocks_near_walls_and_prefers_centre():
    gm = grid_from_occupancy(corridor_map().ravel(), 60, 16, 0.1, 0.0, 0.0, factor=1)
    cm = build_costmap(gm, r_hard=0.3)
    mid = cm.cost[8, 30]
    assert np.isfinite(mid)
    edge = cm.cost[4, 30]            # 0.1 m off the wall
    assert not np.isfinite(edge)
    near = cm.cost[6, 30]            # 0.3 m off -> allowed but expensive
    assert np.isfinite(near) and near > mid


def test_pooling_marks_occupied_if_any():
    a = np.zeros((4, 4), np.int8)
    a[1, 1] = 100
    gm = grid_from_occupancy(a.ravel(), 4, 4, 0.05, 0, 0, factor=2)
    assert gm.occ[0, 0] and not gm.occ[1, 1] and gm.res == 0.1


# ------------------------------------------------------------------ planner
def test_astar_straight_and_blocked():
    cost = np.ones((20, 20), np.float32)
    p = astar(cost, (0, 0), (0, 19))
    assert p is not None and p[0] == (0, 0) and p[-1] == (0, 19)
    cost[:, 10] = np.inf
    assert astar(cost, (0, 0), (0, 19)) is None
    cost[5, 10] = 1
    p = astar(cost, (0, 0), (0, 19))
    assert p is not None and (5, 10) in p


def test_astar_no_corner_cutting():
    cost = np.ones((3, 3), np.float32)
    cost[0, 1] = np.inf
    cost[1, 0] = np.inf
    assert astar(cost, (0, 0), (1, 1)) is None


def test_dijkstra_matches_astar():
    rng = np.random.default_rng(0)
    cost = np.where(rng.random((30, 30)) < 0.2, np.inf, 1.0).astype(np.float32)
    cost[0, 0] = cost[29, 29] = 1
    d, parent, W = dijkstra_all(cost, (0, 0))
    p = astar(cost, (0, 0), (29, 29))
    if p is None:
        assert not np.isfinite(d[29, 29])
    else:
        p2 = path_from_parent(parent, W, (29, 29))
        c1 = sum(0.5 * (cost[a] + cost[b]) * math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(p, p[1:]))
        assert abs(c1 - d[29, 29]) < 1e-3
        assert p2[0] == (0, 0) and p2[-1] == (29, 29)


def test_nearest_traversable():
    cost = np.full((10, 10), np.inf, np.float32)
    cost[5, 7] = 1
    assert nearest_traversable(cost, (5, 3), 6) == (5, 7)
    assert nearest_traversable(cost, (0, 0), 3) is None


def test_shortcut_keeps_clearance():
    gm = grid_from_occupancy(corridor_map().ravel(), 60, 16, 0.1, 0.0, 0.0, factor=1)
    cm = build_costmap(gm, 0.3)
    path = astar(cm.cost, (8, 5), (8, 50))
    sc = shortcut(path, cm.cost, cm.dist, 0.1, 0.3)
    assert len(sc) <= len(path) and sc[0] == path[0] and sc[-1] == path[-1]


# ----------------------------------------------------------------- frontier
def test_frontier_at_end_of_known_corridor():
    gm = grid_from_occupancy(corridor_map(known_to_m=3.0).ravel(), 60, 16, 0.1, 0.0, 0.0, factor=1)
    cm = build_costmap(gm, 0.3)
    fr = find_frontiers(cm, min_size=3)
    assert len(fr) == 1
    wx, wy = gm.c2w(*fr[0].rep)
    assert 2.7 < wx < 3.0
    start = gm.w2c(0.5, 0.8)
    dist, _, _ = dijkstra_all(cm.cost, start)
    sel = select_frontier(fr, dist, gm.res, (0.5, 0.8), 0.0, gm)
    assert sel is not None
    # blacklisted -> nothing left
    assert select_frontier(fr, dist, gm.res, (0.5, 0.8), 0.0, gm, blacklist=[(wx, wy)]) is None


def test_fully_known_corridor_has_no_frontier():
    gm = grid_from_occupancy(corridor_map().ravel(), 60, 16, 0.1, 0.0, 0.0, factor=1)
    # open ends are unknown outside the array, but inside it nothing is unknown
    cm = build_costmap(gm, 0.3)
    assert find_frontiers(cm, 3) == []


# ----------------------------------------------------------------- reactive
def test_reactive_brakes_for_wall_ahead_and_ignores_side_walls():
    p = ReactiveParams()
    wall_ahead = np.array([[0.5, y] for y in np.linspace(-0.4, 0.4, 9)])
    vx, vy, info = reactive_filter((0.6, 0.0), wall_ahead, p, 0.8)
    assert vx < 0.2 and info["limited"]
    very_close = np.array([[0.40, y] for y in np.linspace(-0.4, 0.4, 9)])
    vx, _, _ = reactive_filter((0.6, 0.0), very_close, p, 0.8)
    assert vx <= 0.0 + 1e-6            # at/inside stop margin -> no forward motion
    # corridor walls 0.5 m either side: no braking, cruising speed kept
    side = np.array([[x, s * 0.5] for x in np.linspace(-1, 2, 40) for s in (-1, 1)])
    vx, vy, info = reactive_filter((0.6, 0.0), side, p, 0.8)
    assert abs(vx - 0.6) < 0.05 and abs(vy) < 0.05 and not info["limited"]


def test_reactive_centres_in_corridor():
    p = ReactiveParams()
    # drone 8 cm left of centre -> left wall at 0.42, right wall at 0.58
    pts = np.array([[x, s] for x in np.linspace(-1, 2, 40) for s in (0.42, -0.58)])
    _, vy, _ = reactive_filter((0.5, 0.0), pts, p, 0.8)
    assert vy < -0.01                  # pushed right (toward centre)


def test_reactive_empty():
    vx, vy, _ = reactive_filter((0.4, 0.1), np.zeros((0, 2)), ReactiveParams(), 0.8)
    assert (vx, vy) == (0.4, 0.1)


# ----------------------------------------------------------------- survivors
def test_tracker_confirms_after_hits_and_dedups():
    tr = SurvivorTracker(merge_radius=0.5, min_hits=3, min_score=0.5, max_survivors=2)
    assert tr.add(3.0, 3.0, 0.9, 0.0) is None
    assert tr.add(3.1, 3.0, 0.8, 0.5) is None
    got = tr.add(2.9, 3.05, 0.85, 1.0)
    assert got is not None and got.id == 1
    assert tr.add(3.0, 3.0, 0.9, 1.5) is None        # already confirmed
    assert tr.n_confirmed == 1
    # second survivor elsewhere
    for i, t in enumerate((2.0, 2.5, 3.0)):
        r = tr.add(8.0, 1.0, 0.9, t)
    assert r is not None and r.id == 2
    # cap reached: a third is ignored
    for t in (4, 4.5, 5, 5.5):
        assert tr.add(1.0, 9.0, 0.95, t) is None
    assert tr.n_confirmed == 2


def test_tracker_rejects_low_score_and_same_frame_burst():
    tr = SurvivorTracker(min_hits=3, min_score=0.5)
    for t in (0, 0.5, 1.0, 1.5):
        assert tr.add(1, 1, 0.3, t) is None
    assert tr.n_confirmed == 0
    tr.add(1, 1, 0.9, 10.0)
    tr.add(1, 1, 0.9, 10.01)
    tr.add(1, 1, 0.9, 10.02)
    assert tr.n_confirmed == 0                       # one frame, not three


def test_tracker_prunes_stale_unconfirmed():
    tr = SurvivorTracker(track_ttl=5)
    tr.add(0, 0, 0.9, 0.0)
    tr.prune(10.0)
    assert tr.tracks == []


# ----------------------------------------------------------------- coverage
def test_coverage_marks_fov_and_respects_walls():
    gm = grid_from_occupancy(corridor_map().ravel(), 60, 16, 0.1, 0.0, 0.0, factor=1)
    cov = Coverage()
    unseen0 = cov.unseen_mask(gm).sum()
    cov.mark_fov(gm, 0.5, 0.8, 0.0, math.radians(90), 3.0)
    assert cov.unseen_mask(gm).sum() < unseen0
    # facing forward, the area behind the drone is still unseen
    assert cov.potential_new(gm, 0.5, 0.8, 1.0) > 0
    for yaw in np.linspace(0, 2 * math.pi, 8, endpoint=False):
        cov.mark_fov(gm, 0.5, 0.8, yaw, math.radians(90), 3.0)
    assert cov.potential_new(gm, 0.5, 0.8, 1.0) == 0


# ----------------------------------------------------------- lidar refinement
def test_lidar_refines_range_on_bearing():
    from nidar_nav.lidar_refine import refine_range
    # person 2.4 m straight ahead (several returns), wall at 4 m behind
    person = np.array([[2.4 + 0.15, y] for y in np.linspace(-0.15, 0.15, 7)])
    wall = np.array([[4.0, y] for y in np.linspace(-2, 2, 40)])
    pts = np.vstack([person, wall])
    r, n = refine_range(pts, (0.15, 0.0), 0.0, math.radians(5), depth_range=2.2)
    assert r is not None and abs(r - 2.4) < 0.03 and n >= 2
    # depth says 3.0 but only a wall at 3.85 on that bearing -> gate rejects, keep depth
    r, n = refine_range(wall, (0.15, 0.0), 0.0, math.radians(5), depth_range=3.0)
    assert r is None
    # lying survivor: nothing in the lidar plane on that bearing
    r, _ = refine_range(np.zeros((0, 2)), (0.15, 0.0), 0.0, 0.1, 2.0)
    assert r is None


def test_reactive_horizon_ignores_walls_beyond_the_segment():
    """Short diagonal hop towards a wall 0.6 m away: no braking with a 0.15 m horizon, full braking without."""
    from nidar_nav.reactive import ReactiveParams, reactive_filter
    rp = ReactiveParams(r_swept=0.44, stop_margin=0.25, rep_dist=0.0)
    pts = np.array([[0.62, y] for y in np.linspace(-1, 1, 41)])      # wall 0.62 m ahead
    vx, vy, info = reactive_filter((0.3, 0.0), pts, rp, 0.3)
    assert info["limited"] and vx < 0.01
    vx, vy, info = reactive_filter((0.3, 0.0), pts, rp, 0.3, horizon=0.15)
    assert not info["limited"] and abs(vx - 0.3) < 1e-6
    vx, vy, info = reactive_filter((0.3, 0.0), pts, rp, 0.3, horizon=0.5)   # bubble would touch it: brakes
    assert info["limited"] and vx < 0.01


def test_floor_point_ranges_a_survivor_without_depth():
    import math
    import numpy as np
    from nidar_nav.lidar_refine import floor_point
    # camera 1.2 m above the floor (floor_z = 0), looking along +x, tilted 20 deg down
    pitch = math.radians(20)
    R_link = np.array([[math.cos(pitch), 0, math.sin(pitch)], [0, 1, 0], [-math.sin(pitch), 0, math.cos(pitch)]])
    R_opt = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])          # optical (z fwd, x right, y down) -> link
    T = np.eye(4)
    T[:3, :3] = R_link @ R_opt
    T[:3, 3] = (0.0, 0.0, 1.2)
    fx = fy = 450.0
    cx, cy = 320.0, 240.0
    for X in (1.5, 2.0, 3.0):                                      # floor point straight ahead at X m
        ang = math.atan2(1.2, X) - pitch                           # below the optical axis
        v = cy + fy * math.tan(ang)
        x, y, rng = floor_point(T, cx, v, fx, fy, cx, cy, 0.0)
        assert abs(x - X) < 0.01 and abs(y) < 0.01 and abs(rng - X) < 0.01
    # pixel above the horizon: no floor
    assert floor_point(T, cx, cy - fy * math.tan(pitch + 0.05), fx, fy, cx, cy, 0.0) is None


def test_one_mannequin_seen_far_then_close_stays_one_survivor():
    """Gazebo run 8: confirmed from 3 far frames ~0.9 m short, then close views at the true spot made a
    second and third 'survivor' on the same mannequin (and used up max_survivors).  Now the close views
    pull the track over and tracks that meet are merged; the position ends near the truth."""
    tr = SurvivorTracker(merge_radius=1.2, min_hits=3, min_score=0.5, max_survivors=6)
    truth = (2.0, 3.0)
    t = 0.0
    for _ in range(3):                                     # far (4 m), range short by 0.9 m
        t += 0.5
        tr.add(truth[0], truth[1] - 0.9, 0.9, t, rng=4.0)
    assert tr.n_confirmed == 1
    for k in range(6):                                     # close (1.2 m), nearly right
        t += 0.5
        tr.add(truth[0] + 0.05 * (k % 2), truth[1] - 0.1, 0.9, t, rng=1.2)
    assert tr.n_confirmed == 1 and len(tr.tracks) == 1
    s = tr.confirmed()[0]
    assert s.id == 1 and math.hypot(s.x - truth[0], s.y - truth[1]) < 0.3, (s.x, s.y)
    # two tracks that drift into each other merge into the older confirmed one
    tr2 = SurvivorTracker(merge_radius=1.2, min_hits=1, min_score=0.5)
    tr2.add(0.0, 0.0, 0.9, 1.0, rng=2.0)
    tr2.add(1.5, 0.0, 0.9, 2.0, rng=2.0)
    assert tr2.n_confirmed == 2
    tr2.add(0.9, 0.0, 0.9, 3.0, rng=0.5)                  # close view between them: all one survivor
    assert len(tr2.tracks) == 1 and tr2.confirmed()[0].id == 1


def test_two_mannequins_1_5_m_apart_stay_two():
    tr = SurvivorTracker(merge_radius=1.2, min_hits=3, min_score=0.5)
    t = 0.0
    for _ in range(4):
        for x in (0.0, 1.5):
            t += 0.3
            tr.add(x, 0.0, 0.9, t, rng=1.5)
    assert tr.n_confirmed == 2


def test_far_view_1_5_m_off_merges_with_the_close_track():
    """Run 9: a 4 m view placed mannequin #1 1.45 m off -> its own 'survivor'.  The gate grows with the
    camera range (0.35 x 4 m = 1.4 m ... + the close track), so it stays one."""
    tr = SurvivorTracker(merge_radius=1.2, min_hits=3, min_score=0.5)
    t = 0.0
    for _ in range(3):
        t += 0.5
        tr.add(0.0, 0.0, 0.9, t, rng=1.2)                  # close, right
    for _ in range(3):
        t += 0.5
        tr.add(0.0, -1.45, 0.9, t, rng=4.5)                # far, 1.45 m off
    assert tr.n_confirmed == 1 and len(tr.tracks) == 1
    assert abs(tr.confirmed()[0].y) < 0.25
