"""Goal-free frontier exploration planner (pure numpy/cv2, no ROS) - used by explore_node.

Built for NARROW MAZES (corridors down to 1.0 m, walls from 1 cm to thick) with the X500 V2
(prop tips 0.377 m from the centre -> 0.12 m each side in a 1.0 m corridor):

  * plans on the SLAM grid itself (0.05 m) - a coarser grid loses ~0.1 m and closes 1 m corridors
  * clearance is measured to the wall SURFACE (cell centre distance - res/2)
  * hard limit r_hard (0.42 m) only decides what is passable at all; a soft cost keeps paths on
    the corridor centre line (0.50 m from both walls in a 1.0 m corridor) and far from walls in rooms
  * smoothing never brings the path closer to a wall than the grid path already was (or path_clear)
  * small unknown holes (SLAM speckle) away from walls count as free (they would block a corridor)
  * obstacles = SLAM map + every lidar hit of the last seconds (explore_node's obstacle memory):
    a 1 cm wall, or its end seen edge-on, that SLAM erodes away stays an obstacle

Every replan:
  1. SLAM grid -> planning grid, cropped to the geofence around home, speckle filled, lidar hits added
  2. costmap: blocked = occupied / unknown / closer than r_hard to a wall / outside the geofence
  3. Dijkstra from the drone over the whole costmap (one search prices every frontier)
  4. frontiers = known-free cells touching unknown space (clustered); goal for a frontier = the
     reachable cell closest to it, within `frontier_reach` (in a narrow corridor the frontier itself
     always lies partly in the band next to the walls that the drone may not enter)
  5. pick the cheapest goal (path cost + turn penalty - size bonus, hysteresis, blacklist)
  6. path = Dijkstra parent chain, cut `standoff` before unknown space, smoothed
No reachable frontier left -> everything reachable inside the geofence is explored.
"""
import math
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .costmap import GridMap, build_costmap, grid_from_occupancy
from .frontier import Frontier, select_frontier
from .planner import _line_clear, astar, dijkstra_all, nearest_traversable, path_from_parent, path_length

XY = Tuple[float, float]


@dataclass
class ExploreParams:
    plan_factor: int = 1          # 1 = plan on the SLAM grid (0.05 m): needed for 1.0 m corridors
    r_hard: float = 0.42          # m, drone centre -> wall surface, hard minimum (prop tips 0.377 + 4 cm)
    path_clear: float = 0.60      # m, straight shortcuts only where they keep this much everywhere;
                                  #   in narrower places the (centred) grid path is flown as it is
    soft_w: float = 20.0          # extra cost near walls: keeps the path on the corridor centre line /
    soft_decay: float = 0.10      # m   medial line around wall ends (steep: 1.0 m corridor centre only)
    goal_clear: float = 0.47      # m, goals / viewpoints on cells this clear of walls when possible;
                                  #   r_hard + view_margin is the minimum (a 1.0 m corridor in a noisy SLAM
                                  #   map is ~0.90 m wide: its centre is only ~0.45 m from the walls)
    view_margin: float = 0.03     # m
    view_turn: float = 0.0        # m: camera / contact viewpoints only where the drone can TURN (map clearance;
                                  #   explore_node: turn_clear + 5 cm).  At a viewpoint the drone turns the
                                  #   camera to what it must see - in a 1 m corridor it cannot, so rooms
                                  #   reached by 1 m corridors are looked into from inside (Gazebo run 12:
                                  #   2 mannequins missed behind doors the drone could not turn towards)
    min_frontier: int = 8         # cells (0.4 m of frontier at 0.05 m)
    frontier_reach: float = 0.70  # m, goal = the reachable cell closest to the frontier (within this)
    min_goal_dist: float = 0.30   # m, goals closer than this to the drone are ignored (already there)
    geofence: float = 8.0         # m, radius around home that may be explored
    blacklist_radius: float = 0.6
    turn_w: float = 0.25
    hysteresis: float = 0.8
    start_search: float = 0.5     # m, drone inside the inflated band? start from the nearest free cell
    standoff: float = 0.35        # m, path ends this far from unknown space
    hole_fill: float = 0.03       # m2, unknown blobs smaller than this, not touching a wall = free
    smooth_window: float = 2.0    # m, longest straight segment the smoother tries
    # camera coverage (survivors sit / lie on the floor: the lidar maps a room from its door, but the
    # CAMERA has to look into it).  Known-free space the camera has not seen = camera goals.
    cam_min_area: float = 0.10    # m2, unseen blobs smaller than this are ignored (a sitting person
                                  #     covers ~0.25 m2: a smaller blob can still hide one)
    cam_view_min: float = 0.7     # m, viewpoint this far from the unseen area ...
    cam_view_max: float = 2.2     # m  ... at most this far (YOLO range on a lying person)
    cam_penalty: float = 1.0      # m, camera goals cost this much more than a lidar frontier
    cam_wall_band: float = 0.15   # m, unseen cells this close to a wall are ignored (map edge noise)
    # lidar contacts (person-sized objects the lidar found, often behind / beside the camera): the
    # camera must look at each one from a viewpoint at contact_view_min .. contact_view_max
    contact_view_min: float = 1.0  # m (whole body in the image: camera height / tilt, see explore_node)
    contact_view_max: float = 2.2  # m
    contact_bonus: float = 2.0     # m, contacts are checked before frontiers / unseen floor
    far_small_dist: float = 5.0    # m (straight line): farther than this, small leftovers are not worth it -
    far_small_frontier: int = 20   #   frontiers under this many cells (1 m: shadows behind people/boxes)
    far_small_cam: float = 0.30    #   and unseen floor patches under this m2 (a lying person ~0.6 m2)
    commit_s: float = 3.0          # s, a new goal is kept this long while it is still a candidate (no
                                   #   dithering between two goals of similar cost)


@dataclass
class Plan:
    status: str                   # GOAL | DONE (no reachable frontier) | NO_START (drone not on free map)
    goal: Optional[XY] = None
    look_at: Optional[XY] = None  # camera goal: turn the camera to this point on arrival
    path: List[XY] = field(default_factory=list)
    length: float = 0.0
    n_frontiers: int = 0          # reachable frontiers inside the geofence
    explored_m2: float = 0.0
    n_cam: int = 0                # camera goals (unseen areas) left
    unseen_m2: float = 0.0
    contact: Optional[XY] = None  # the goal is a viewpoint on this lidar contact
    blocked: List[XY] = field(default_factory=list)  # DONE: frontiers left that no safe path reaches


class Explorer:
    def __init__(self, params: ExploreParams = None):
        self.p = params or ExploreParams()
        self.home: Optional[XY] = None
        self.goal: Optional[XY] = None
        self.goal_t = 0.0                      # when the current goal was first chosen (clock s)
        self.clock = time.monotonic            # explore_node swaps in the simulator clock under use_sim_time
        self.blacklist: List[XY] = []

    # ------------------------------------------------------------------ grid
    def grid(self, data, width, height, res, ox, oy) -> GridMap:
        """OccupancyGrid payload -> planning grid cropped to the geofence square (speckle NOT filled yet:
        that happens after the lidar hits are added, so a blob next to a fresh hit is kept)."""
        gm = grid_from_occupancy(data, width, height, res, ox, oy, self.p.plan_factor)
        if self.home is not None:
            R = self.p.geofence + 1.0
            r0, c0 = gm.w2c(self.home[0] - R, self.home[1] - R)
            r1, c1 = gm.w2c(self.home[0] + R, self.home[1] + R)
            r0, c0 = max(0, r0), max(0, c0)
            r1, c1 = min(gm.shape[0], r1 + 1), min(gm.shape[1], c1 + 1)
            if r0 < r1 and c0 < c1:
                gm = GridMap(occ=gm.occ[r0:r1, c0:c1], free=gm.free[r0:r1, c0:c1], unk=gm.unk[r0:r1, c0:c1],
                             res=gm.res, ox=gm.ox + c0 * gm.res, oy=gm.oy + r0 * gm.res)
        return gm

    def fill_holes(self, gm: GridMap) -> GridMap:
        """Tiny unknown blobs that touch no occupied cell (rays just missed them) -> free."""
        max_cells = int(self.p.hole_fill / (gm.res * gm.res))
        if max_cells < 1 or not gm.unk.any():
            return gm
        n, lab, st, _ = cv2.connectedComponentsWithStats(gm.unk.astype(np.uint8), connectivity=4)
        small = np.zeros(n, bool)
        small[1:] = st[1:, cv2.CC_STAT_AREA] <= max_cells
        keep = np.zeros(n, bool)
        keep[np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))] = True   # grid edge
        near_occ = cv2.dilate(gm.occ.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        keep[np.unique(lab[near_occ & gm.unk])] = True             # next to a wall: may BE wall (thin)
        fill = small & ~keep
        if not fill[1:].any():
            return gm
        m = fill[lab] & gm.unk
        unk, free = gm.unk.copy(), gm.free.copy()
        unk[m], free[m] = False, True
        return GridMap(occ=gm.occ, free=free, unk=unk, res=gm.res, ox=gm.ox, oy=gm.oy)

    @staticmethod
    def add_obstacles(gm: GridMap, pts, snap: int = 1) -> GridMap:
        """Lidar hits (map frame, (N,2)) -> occupied cells."""
        if pts is None or len(pts) == 0:
            return gm
        pts = np.asarray(pts, dtype=np.float64)
        r = np.floor((pts[:, 1] - gm.oy) / gm.res).astype(np.int64)
        c = np.floor((pts[:, 0] - gm.ox) / gm.res).astype(np.int64)
        ok = (r >= 0) & (r < gm.shape[0]) & (c >= 0) & (c < gm.shape[1])
        r, c = r[ok], c[ok]
        # A hit in a cell next to a wall SLAM already has is that same wall, quantized one cell
        # nearer (pose jitter, a wall on a cell boundary). Marking it would shave a cell off
        # every corridor: a 1 m corridor has only ~1 cell of slack for the 0.42 m keep-out.
        k = 2 * snap + 1
        near_wall = cv2.dilate(gm.occ.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
        keep = ~near_wall[r, c]
        r, c = r[keep], c[keep]
        occ, free, unk = gm.occ.copy(), gm.free.copy(), gm.unk.copy()
        occ[r, c] = True
        free[r, c] = False
        unk[r, c] = False
        return GridMap(occ=occ, free=free, unk=unk, res=gm.res, ox=gm.ox, oy=gm.oy)

    def costmap(self, gm: GridMap, robot: XY):
        p = self.p
        # distance transform = cell centre -> occupied cell centre; - res/2 = distance to the wall surface
        cm = build_costmap(gm, r_hard=p.r_hard + gm.res / 2, soft_w=p.soft_w, soft_decay=p.soft_decay,
                           robot_xy=robot, robot_relax=0.25)
        cm.dist = cm.dist - gm.res / 2
        if self.home is not None:                                   # geofence: nothing outside the circle
            H, W = gm.shape
            ys = gm.oy + (np.arange(H) + 0.5) * gm.res
            xs = gm.ox + (np.arange(W) + 0.5) * gm.res
            out = (xs[None, :] - self.home[0]) ** 2 + (ys[:, None] - self.home[1]) ** 2 > p.geofence ** 2
            cm.cost[out] = np.inf
        return cm

    def prepare(self, gm: GridMap, robot: XY, obstacles=None):
        gm = self.fill_holes(self.add_obstacles(gm, obstacles))
        return gm, self.costmap(gm, robot)

    def _start(self, cm, robot: XY):
        gm = cm.gm
        rc = gm.w2c(*robot)
        if not gm.in_bounds(*rc):
            return None
        if np.isfinite(cm.cost[rc]):
            return rc
        return nearest_traversable(cm.cost, rc, int(math.ceil(self.p.start_search / gm.res)))

    # ------------------------------------------------------------------ frontiers
    def frontiers(self, cm, dist: np.ndarray) -> List[Frontier]:
        """Frontier clusters (free next to unknown, any clearance) -> reachable goal cell for each."""
        gm, p = cm.gm, self.p
        unk_near = cv2.dilate(gm.unk.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        fmask = gm.free & unk_near
        if not fmask.any():
            return []
        n, lab, st, cen = cv2.connectedComponentsWithStats(fmask.astype(np.uint8), connectivity=8)
        size = st[:, cv2.CC_STAT_AREA]
        dF, lbl = cv2.distanceTransformWithLabels((~fmask).astype(np.uint8), cv2.DIST_L2, 5,
                                                  labelType=cv2.DIST_LABEL_PIXEL)
        fr, fc = np.nonzero(fmask)
        pix_cluster = np.zeros(int(lbl.max()) + 1, np.int32)
        pix_cluster[lbl[fr, fc]] = lab[fr, fc]
        cluster = pix_cluster[lbl]                                  # cluster of the nearest frontier pixel
        zone = np.isfinite(dist) & (dF * gm.res <= p.frontier_reach)
        zr, zc = np.nonzero(zone)
        if zr.size == 0:
            return []
        zl, zd, zf = cluster[zr, zc], dist[zr, zc], np.round(dF[zr, zc]).astype(np.int32)
        tight = (cm.dist[zr, zc] < p.goal_clear).astype(np.int8)   # prefer goals off the walls
        order = np.lexsort((zd, zf, tight, zl))   # per cluster: clear cells, closest to frontier, cheapest
        zl, zr, zc = zl[order], zr[order], zc[order]
        first = np.r_[True, zl[1:] != zl[:-1]]
        out = []
        for l, r, c in zip(zl[first], zr[first], zc[first]):
            if l == 0 or size[l] < p.min_frontier:
                continue
            cx, cy = gm.c2w(cen[l][1] - 0.5, cen[l][0] - 0.5)
            out.append(Frontier(rep=(int(r), int(c)), centroid_xy=(cx, cy), size=int(size[l])))
        return out

    def unreachable_frontiers(self, gm: GridMap, dist: np.ndarray) -> List[XY]:
        """Frontier clusters inside the geofence that no safe path reaches (centroids, map frame): what is
        left unexplored when the plan says DONE - a corridor too narrow for r_hard, or a closed door."""
        p = self.p
        unk_near = cv2.dilate(gm.unk.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        fmask = gm.free & unk_near
        if not fmask.any():
            return []
        n, lab, st, cen = cv2.connectedComponentsWithStats(fmask.astype(np.uint8), connectivity=8)
        out = []
        for l in range(1, n):
            if st[l, cv2.CC_STAT_AREA] < p.min_frontier:
                continue
            xy = gm.c2w(cen[l][1] - 0.5, cen[l][0] - 0.5)
            if self.home is not None and math.dist(xy, self.home) > p.geofence:
                continue
            out.append((round(float(xy[0]), 2), round(float(xy[1]), 2)))
        return out

    @staticmethod
    def seen_on(gm: GridMap, seen):
        """Camera coverage grid (bool array, ox, oy, res - map frame) sampled at the planning cells."""
        arr, sox, soy, sres = seen
        H, W = gm.shape
        r = np.floor((gm.oy + (np.arange(H) + 0.5) * gm.res - soy) / sres).astype(np.int64)
        c = np.floor((gm.ox + (np.arange(W) + 0.5) * gm.res - sox) / sres).astype(np.int64)
        rok = (r >= 0) & (r < arr.shape[0])
        cok = (c >= 0) & (c < arr.shape[1])
        out = np.zeros((H, W), bool)
        out[np.ix_(rok, cok)] = arr[np.ix_(r[rok], c[cok])]
        return out

    def camera_goals(self, cm, dist: np.ndarray, seen) -> Tuple[List[Frontier], float]:
        """Unseen known-free areas -> (viewpoint cell with line of sight, look-at point) per blob."""
        gm, p = cm.gm, self.p
        unseen = gm.free & ~self.seen_on(gm, seen) & (cm.dist >= p.cam_wall_band)
        if self.home is not None:
            H, W = gm.shape
            ys = gm.oy + (np.arange(H) + 0.5) * gm.res
            xs = gm.ox + (np.arange(W) + 0.5) * gm.res
            unseen &= (xs[None, :] - self.home[0]) ** 2 + (ys[:, None] - self.home[1]) ** 2 <= p.geofence ** 2
        unseen = cv2.morphologyEx(unseen.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        area = float(unseen.sum()) * gm.res * gm.res
        if not unseen.any():
            return [], 0.0
        n, lab, st, cen = cv2.connectedComponentsWithStats(unseen.astype(np.uint8), connectivity=8)
        min_cells = p.cam_min_area / (gm.res * gm.res)
        dU, lbl = cv2.distanceTransformWithLabels((~unseen).astype(np.uint8), cv2.DIST_L2, 5,
                                                  labelType=cv2.DIST_LABEL_PIXEL)
        ur, uc = np.nonzero(unseen)
        pix = np.zeros(int(lbl.max()) + 1, np.int64)
        pix[lbl[ur, uc]] = np.arange(ur.size)                       # label -> index of that unseen pixel
        near_idx = pix[lbl]                                          # nearest unseen pixel of every cell
        dUm = dU * gm.res
        reach = np.isfinite(dist)
        if self.blacklist:                  # a viewpoint that was tried and still left the blob unseen
            H, W = gm.shape                 # (could not turn there) - the blob gets the NEXT viewpoint,
            ys = gm.oy + (np.arange(H) + 0.5) * gm.res    # not dropped with it
            xs = gm.ox + (np.arange(W) + 0.5) * gm.res
            for bx, by in self.blacklist:
                reach = reach & ((xs[None, :] - bx) ** 2 + (ys[:, None] - by) ** 2 >= p.blacklist_radius ** 2)

        def viewpoints(cand, skip):
            """label -> viewpoint cell: per unseen blob the cheapest candidate with a line of sight."""
            cr, cc = np.nonzero(cand)
            if cr.size == 0:
                return {}
            cl = lab[ur[near_idx[cr, cc]], uc[near_idx[cr, cc]]]
            tight = (cm.dist[cr, cc] < p.goal_clear).astype(np.int8)   # clear viewpoints first, then cheapest
            order = np.lexsort((dist[cr, cc], tight, cl))
            cr, cc, cl = cr[order], cc[order], cl[order]
            got = {}
            starts = np.r_[0, np.nonzero(cl[1:] != cl[:-1])[0] + 1, cl.size]
            for a, b in zip(starts[:-1], starts[1:]):
                l = int(cl[a])
                if l == 0 or l in skip or st[l, cv2.CC_STAT_AREA] < min_cells:
                    continue
                k = a + self._first_los(gm, cr[a:b], cc[a:b], near_idx, ur, uc)   # cheapest with a view
                if k >= a:
                    got[l] = (int(cr[k]), int(cc[k]))
            return got

        # 1) where the drone can turn the camera (view_turn clearance)
        got = viewpoints(reach & (dUm >= p.cam_view_min) & (dUm <= p.cam_view_max)
                         & (cm.dist >= max(p.r_hard + p.view_margin, p.view_turn)), set())
        # 2) blobs with no such viewpoint (a mannequin in the middle of a 2 x 2 m room: the only turnable
        #    cells are right next to it, a 1 m corridor has none and cannot turn the camera into the room):
        #    fly INTO the blob, to its most open reachable cell - the drone faces where it flies, so the
        #    camera sweeps the room on the way in through the door
        ok = reach & unseen & (cm.dist >= p.r_hard + p.view_margin)
        strict = set(got)
        for l in range(1, n):
            if l in got or st[l, cv2.CC_STAT_AREA] < min_cells:
                continue
            m = ok & (lab == l)
            if m.any():
                score = np.where(m, cm.dist, -1.0)
                got[l] = tuple(int(v) for v in np.unravel_index(int(np.argmax(score)), score.shape))
        out = []
        for l, rc in got.items():
            look = gm.c2w(cen[l][1] - 0.5, cen[l][0] - 0.5)
            out.append(Frontier(rep=rc, centroid_xy=look, size=int(st[l, cv2.CC_STAT_AREA]),
                                fallback=l not in strict))
        return out, area

    def contact_goals(self, cm, dist: np.ndarray, contacts) -> List[Frontier]:
        """Lidar contacts -> viewpoint (reachable, clear, contact_view_min..max away, line of sight
        to the near side of the contact) + look-at = the contact."""
        gm, p = cm.gm, self.p
        H, W = gm.shape
        ys = gm.oy + (np.arange(H) + 0.5) * gm.res
        xs = gm.ox + (np.arange(W) + 0.5) * gm.res
        out = []
        for cx, cy in contacts:
            d2 = (xs[None, :] - cx) ** 2 + (ys[:, None] - cy) ** 2
            cand = (np.isfinite(dist) & (d2 >= p.contact_view_min ** 2) & (d2 <= p.contact_view_max ** 2)
                    & (cm.dist >= max(p.r_hard + p.view_margin, p.view_turn)))
            for bx, by in self.blacklist:                   # viewpoints given up (blocked) - another one
                cand &= (xs[None, :] - bx) ** 2 + (ys[:, None] - by) ** 2 >= p.blacklist_radius ** 2
            cr, cc = np.nonzero(cand)
            if cr.size == 0:
                continue
            o = np.lexsort((dist[cr, cc], (cm.dist[cr, cc] < p.goal_clear).astype(np.int8)))
            cr, cc = cr[o], cc[o]
            # line of sight to a point 0.3 m in front of the contact (the contact itself is an obstacle)
            vx, vy = xs[cc], ys[cr]
            L = np.maximum(np.hypot(cx - vx, cy - vy), 1e-6)
            tx, ty = cx - (cx - vx) / L * 0.3, cy - (cy - vy) / L * 0.3
            tr = np.clip(np.floor((ty - gm.oy) / gm.res), 0, H - 1).astype(np.int64)
            tc = np.clip(np.floor((tx - gm.ox) / gm.res), 0, W - 1).astype(np.int64)
            f = np.linspace(0.0, 1.0, 64)[None, :]
            rr = np.rint(cr[:, None] + (tr - cr)[:, None] * f).astype(np.int64)
            ccs = np.rint(cc[:, None] + (tc - cc)[:, None] * f).astype(np.int64)
            clear = np.nonzero(~gm.occ[rr, ccs].any(axis=1))[0]
            if clear.size:
                k = int(clear[0])
                out.append(Frontier(rep=(int(cr[k]), int(cc[k])), centroid_xy=(float(cx), float(cy)), size=20))
        return out

    @staticmethod
    def _first_los(gm: GridMap, cr, cc, near_idx, ur, uc) -> int:
        """Index of the first candidate (cr, cc) with a clear line of sight to its nearest unseen cell
        (vectorised over all candidates), -1 if none."""
        t = near_idx[cr, cc]
        tr, tc = ur[t], uc[t]
        f = np.linspace(0.0, 1.0, 64)[None, :]
        rr = np.rint(cr[:, None] + (tr - cr)[:, None] * f).astype(np.int64)
        ccs = np.rint(cc[:, None] + (tc - cc)[:, None] * f).astype(np.int64)
        clear = ~gm.occ[rr, ccs].any(axis=1)
        idx = np.nonzero(clear)[0]
        return int(idx[0]) if idx.size else -1

    # ------------------------------------------------------------------ paths
    def _cut_standoff(self, gm: GridMap, cells):
        d_unk = cv2.distanceTransform((~gm.unk).astype(np.uint8), cv2.DIST_L2, 5) * gm.res
        keep = len(cells)
        while keep > 1 and d_unk[cells[keep - 1]] < self.p.standoff:
            keep -= 1
        return cells[:keep]

    def _smooth(self, cm, cells):
        """Greedy straightening: a straight segment may replace grid steps only if it keeps path_clear
        from every wall along its whole length (narrow corridors keep the centred grid path)."""
        if len(cells) < 3:
            return cells
        d = cm.dist
        win = max(2, int(self.p.smooth_window / cm.gm.res))
        out, i, n = [cells[0]], 0, len(cells)
        while i < n - 1:
            j = min(n - 1, i + win)
            while j > i + 1:
                if _line_clear(d, cm.cost, cells[i], cells[j], self.p.path_clear):
                    break
                j -= 1
            out.append(cells[j])
            i = j
        return out

    def _path_xy(self, cm, cells, robot: XY) -> List[XY]:
        gm = cm.gm
        pts = [gm.c2w(r, c) for r, c in self._smooth(cm, cells)]
        if math.dist(pts[0], robot) < 0.3:
            pts[0] = robot                                          # start exactly at the drone
        else:
            pts.insert(0, robot)
        return pts

    # ------------------------------------------------------------------ plans
    def plan(self, gm: GridMap, robot: XY, yaw: float, obstacles=None, seen=None, contacts=None) -> Plan:
        p = self.p
        gm, cm = self.prepare(gm, robot, obstacles)
        explored = float(gm.free.sum()) * gm.res * gm.res
        s = self._start(cm, robot)
        if s is None:
            return Plan("NO_START", explored_m2=explored)
        dres = dijkstra_all(cm.cost, s)
        if dres is None:
            return Plan("NO_START", explored_m2=explored)
        dist, parent, W = dres
        fronts = []
        for f in self.frontiers(cm, dist):
            g = gm.c2w(*f.rep)
            if any(math.dist(g, b) < p.blacklist_radius for b in self.blacklist):
                continue
            if math.dist(g, robot) < p.min_goal_dist:   # standing on its goal and still not seen:
                self.blacklist.append(g)                # the lidar cannot observe it - retire it
                continue
            if f.size < p.far_small_frontier and math.dist(g, robot) > p.far_small_dist:
                continue                                # a shadow far away: not worth the flight
            fronts.append(f)
        cams, unseen_m2 = [], 0.0
        if seen is not None:
            for f in self.camera_goals(cm, dist, seen)[0]:
                g = gm.c2w(*f.rep)
                if any(math.dist(g, b) < p.blacklist_radius for b in self.blacklist):
                    continue
                if math.dist(g, robot) < p.min_goal_dist:            # here already and still unseen:
                    self.blacklist.append(g)                         # (no line of sight in practice)
                    continue
                if f.size * gm.res * gm.res < p.far_small_cam and math.dist(g, robot) > p.far_small_dist:
                    continue
                cams.append(f)
            unseen_m2 = sum(f.size for f in cams) * gm.res * gm.res
        conts = self.contact_goals(cm, dist, contacts) if contacts else []
        prev = self.goal                       # read once: the control thread may clear it meanwhile
        best, best_s, is_cam, is_con = None, float("inf"), False, False
        # fly-into-the-room camera goals (no turnable viewpoint) only when nothing else is left: they cost
        # a room entry each and mapping the rest of the arena comes first (run 20 ran out of time)
        fb = [f for f in cams if f.fallback]
        cams = [f for f in cams if not f.fallback]
        for stage in ((fronts, 0.0, False, False), (cams, p.cam_penalty, True, False),
                      (conts, -p.contact_bonus, True, True)), ((fb, 0.0, True, False),):
            for group, pen, cam, con in stage:
                sel = select_frontier(group, dist, gm.res, robot, yaw, gm, prev_goal_xy=prev,
                                      turn_w=p.turn_w, hysteresis=p.hysteresis)
                if sel is not None and sel[1] + pen < best_s:
                    best, best_s, is_cam, is_con = sel[0], sel[1] + pen, cam, con
            if best is not None:
                break
        if best is None:
            self.goal = None
            return Plan("DONE", n_frontiers=0, explored_m2=explored, blocked=self.unreachable_frontiers(gm, dist))
        now = self.clock()
        if (prev is not None and not is_con and now - self.goal_t < p.commit_s
                and math.dist(gm.c2w(*best.rep), prev) > 0.5):
            for group, cam, con in ((fronts, False, False), (cams, True, False)):
                same = [f for f in group if math.dist(gm.c2w(*f.rep), prev) < 0.5 and np.isfinite(dist[f.rep])]
                if same:                                            # still valid: keep going there
                    best, is_cam, is_con = same[0], cam, con
                    break
        f = best
        g = gm.c2w(*f.rep)
        if prev is None or math.dist(g, prev) > 0.5:
            self.goal_t = now
        self.goal = g
        cells = path_from_parent(parent, W, f.rep)
        if not is_cam:
            cells = self._cut_standoff(gm, cells)
        path = self._path_xy(cm, cells, robot)
        return Plan("GOAL", goal=g, path=path, length=path_length(path),
                    look_at=f.centroid_xy if is_cam else None, contact=f.centroid_xy if is_con else None,
                    n_frontiers=len(fronts), explored_m2=explored, n_cam=len(cams), unseen_m2=unseen_m2)

    def plan_to(self, gm: GridMap, robot: XY, target: XY, obstacles=None) -> Plan:
        """Shortest safe path to a fixed point (return home)."""
        gm, cm = self.prepare(gm, robot, obstacles)
        s = self._start(cm, robot)
        g = gm.w2c(*target)
        if s is None or not gm.in_bounds(*g):
            return Plan("NO_START")
        if not np.isfinite(cm.cost[g]):
            g = nearest_traversable(cm.cost, g, int(math.ceil(0.5 / gm.res)))
            if g is None:
                return Plan("NO_START")
        cells = astar(cm.cost, s, g)
        if cells is None:
            return Plan("NO_START")
        path = self._path_xy(cm, cells, robot)
        if math.dist(path[-1], target) < 0.1:
            path[-1] = target
        return Plan("GOAL", goal=path[-1], path=path, length=path_length(path))

    def give_up(self, xy: Optional[XY] = None):
        """Goal unreachable in practice (blocked / no progress) or reached: never pick it again."""
        xy = xy or self.goal
        if xy is not None:
            self.blacklist.append(xy)
        self.goal = None
