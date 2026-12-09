"""Lidar contacts: free-standing, person-sized objects in the 2D scan (pure numpy / cv2, no ROS).

The camera sees ~70 deg ahead; the RPLidar S3 sees 360 deg.  A person whose body reaches the scan
plane (standing, kneeling, or sitting when the drone flies low enough for the lidar plane to cross
the head/shoulders) shows up as a short group of returns standing IN FRONT of the background.
Such a group becomes a CONTACT: a place the camera must look at (the drone turns, or flies to a
viewpoint) before YOLO decides whether it is a survivor.

The lidar alone cannot tell a person from a chair, a bin or a box - it only decides WHERE TO LOOK.
Survivors are only ever confirmed by the camera.

Filters (each one removes a typical false contact of a partition-wall arena):
  * width 0.12 .. 0.75 m          - partition frame legs / posts (< 12 cm) and walls (long) are out
  * range spread <= 0.40 m        - a thin wall seen end-on is a long radial line
  * background on BOTH sides is >= 0.25 m farther (or no return) - the object stands free; a
    neighbour that is NEARER hides part of it (width unknown) -> not used from this view
  * isolated in the map: the obstacle structure it is connected to (gap <= 0.10 m) must not reach
    farther than 0.70 m from its centre - the end of a partition panel is connected to the panel
  * seen in >= `min_hits` scans spread over >= `min_span` s at the same place (noise, moving things)
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

XY = Tuple[float, float]


@dataclass
class BlobParams:
    wmin: float = 0.12        # m, narrower = frame leg / post / cable
    wmax: float = 0.75        # m, wider = wall / furniture side
    spread: float = 0.40      # m, max range spread inside the blob (end-on walls are radial lines)
    gap: float = 0.15         # m, neighbouring returns farther apart than this start a new segment
    jump: float = 0.12        # m, range jump between neighbouring beams that starts a new segment
    bg: float = 0.25          # m, background must be this much farther on both sides
    min_pts: int = 3
    rmin: float = 0.5         # m, nearer: inside / next to the drone's bubble, the camera cannot judge it
    rmax: float = 5.0         # m, farther: too few returns to judge the shape
    depth: float = 0.10       # m, contact centre = visible surface + this (half a body behind)


def find_blobs(r: np.ndarray, a: np.ndarray, ok: np.ndarray, p: BlobParams = BlobParams()) -> List[Tuple[float, float, float]]:
    """r, a: ranges and angles of ONE scan (sensor/body frame, angles increasing), ok: valid mask.
    Returns [(x, y, width)] of free-standing person-sized blobs in the same frame."""
    idx = np.nonzero(ok)[0]
    if idx.size < p.min_pts + 2:
        return []
    # rotate so the scan starts at its largest angular gap (no blob is split by the 360 deg seam)
    n = r.size
    gaps = np.diff(np.r_[idx, idx[0] + n])
    s = int(np.argmax(gaps)) + 1
    idx = np.r_[idx[s:], idx[:s]]
    rr, aa = r[idx], a[idx]
    x, y = rr * np.cos(aa), rr * np.sin(aa)
    dpt = np.hypot(np.diff(x), np.diff(y))
    dr = np.abs(np.diff(rr))
    brk = np.nonzero((dpt > p.gap) | (dr > p.jump))[0]           # segment ends after these positions
    starts = np.r_[0, brk + 1]
    ends = np.r_[brk, idx.size - 1]
    step = abs(float(a[1] - a[0])) if a.size > 1 else math.radians(0.5)
    out = []
    for k, (i0, i1) in enumerate(zip(starts, ends)):
        m = i1 - i0 + 1
        if m < p.min_pts:
            continue
        seg_r = rr[i0:i1 + 1]
        rmean = float(seg_r.mean())
        if not (p.rmin <= rmean <= p.rmax):
            continue
        w = math.hypot(x[i1] - x[i0], y[i1] - y[i0])
        if not (p.wmin <= w <= p.wmax) or float(seg_r.max() - seg_r.min()) > p.spread:
            continue
        rfar = float(seg_r.max())
        good = True
        for nb, edge in ((i0 - 1, i0), (i1 + 1, i1)):            # background on both sides
            if nb < 0 or nb >= idx.size:
                continue                                         # nothing there = open space
            beams_between = abs(int(idx[nb]) - int(idx[edge])) % n
            if beams_between * step > math.radians(4.0):
                continue                                         # no returns next to it = open space
            if rr[nb] < rfar + p.bg:                             # neighbour nearer / touching: not free
                good = False
                break
        if not good:
            continue
        cx, cy = float(x[i0:i1 + 1].mean()), float(y[i0:i1 + 1].mean())
        d = math.hypot(cx, cy)
        out.append((cx + cx / d * p.depth, cy + cy / d * p.depth, w))
    return out


def structure_extent(occ: np.ndarray, res: float, ox: float, oy: float, c: XY,
                     extra: Optional[np.ndarray] = None, link: float = 0.10, win: float = 1.6) -> float:
    """How far (m) the obstacle structure that touches point c reaches from c.
    occ: occupancy bool grid (row = y), extra: (N,2) more obstacle points (lidar memory).
    A free-standing person: ~0.3 m.  The end of a partition panel: the whole panel (> 0.7 m)."""
    h = int(round(win / res))
    ci, cj = int((c[1] - oy) / res), int((c[0] - ox) / res)
    loc = np.zeros((2 * h + 1, 2 * h + 1), np.uint8)
    r0, r1 = max(0, ci - h), min(occ.shape[0], ci + h + 1)
    c0, c1 = max(0, cj - h), min(occ.shape[1], cj + h + 1)
    if r1 > r0 and c1 > c0:
        loc[r0 - (ci - h):r1 - (ci - h), c0 - (cj - h):c1 - (cj - h)] = occ[r0:r1, c0:c1]
    if extra is not None and len(extra):
        ii = np.floor((extra[:, 1] - oy) / res).astype(np.int64) - (ci - h)
        jj = np.floor((extra[:, 0] - ox) / res).astype(np.int64) - (cj - h)
        k = (ii >= 0) & (ii < loc.shape[0]) & (jj >= 0) & (jj < loc.shape[1])
        loc[ii[k], jj[k]] = 1
    seed_r = max(1, int(round(0.25 / res)))                      # the contact's own returns
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    seed = (yy ** 2 + xx ** 2 <= seed_r ** 2) & (loc > 0)
    if not seed.any():
        return 0.0
    kk = max(1, int(round(link / res)))
    grown = cv2.dilate(loc, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kk + 1, 2 * kk + 1)))
    n, lab = cv2.connectedComponents(grown, connectivity=8)
    ids = np.unique(lab[seed])
    ids = ids[ids > 0]
    comp = np.isin(lab, ids) & (loc > 0)
    if not comp.any():
        return 0.0
    return float(np.sqrt((yy[comp] ** 2 + xx[comp] ** 2).max()) * res)


@dataclass
class Contact:
    id: int
    x: float
    y: float
    hits: int = 1
    t_first: float = 0.0
    t_last: float = 0.0
    width: float = 0.0
    state: str = "new"        # new -> look (confirmed by lidar, camera must check) -> checked | survivor | unreachable | wall
    seen_s: float = 0.0       # s the camera has looked at it (inner FOV, in range, line of sight)
    looks: int = 0            # LOOK manoeuvres spent on it
    pts: List[XY] = field(default_factory=list)


class ContactTracker:
    """Associates blobs over scans (map frame) and confirms the persistent, isolated ones."""

    def __init__(self, merge: float = 0.40, min_hits: int = 4, min_span: float = 0.6,
                 max_extent: float = 0.70, max_contacts: int = 20, ttl: float = 4.0):
        self.merge, self.min_hits, self.min_span = merge, min_hits, min_span
        self.max_extent, self.max_contacts, self.ttl = max_extent, max_contacts, ttl
        self.items: List[Contact] = []
        self._id = 1

    def add(self, blobs_map: List[Tuple[float, float, float]], t: float) -> List[Contact]:
        """blobs in the map frame -> returns contacts that became candidates ('new' with enough hits;
        the caller checks isolation in the map and calls promote())."""
        ready = []
        for bx, by, w in blobs_map:
            best, bd = None, self.merge
            for c in self.items:
                d = math.hypot(c.x - bx, c.y - by)
                if d < bd:
                    best, bd = c, d
            if best is None:
                if len(self.items) < 4 * self.max_contacts:
                    self.items.append(Contact(id=0, x=bx, y=by, t_first=t, t_last=t, width=w, pts=[(bx, by)]))
                continue
            c = best
            if c.state in ("new", "look"):
                c.pts = (c.pts + [(bx, by)])[-30:]
                c.x, c.y = float(np.median([q[0] for q in c.pts])), float(np.median([q[1] for q in c.pts]))
                c.width = 0.8 * c.width + 0.2 * w
            c.hits += 1
            c.t_last = t
            if c.state == "new" and c.hits >= self.min_hits and t - c.t_first >= self.min_span:
                ready.append(c)
        # forget unconfirmed blobs that were not seen again (a moving thing / one noisy scan)
        self.items = [c for c in self.items if c.state != "new" or t - c.t_last < self.ttl]
        return ready

    def promote(self, c: Contact, extent: float):
        """Isolation result for a candidate: free-standing -> 'look', part of a wall -> 'wall'."""
        if extent > self.max_extent:
            c.state = "wall"
            return False
        if sum(1 for k in self.items if k.id > 0) >= self.max_contacts:
            return False
        c.state, c.id = "look", self._id
        self._id += 1
        return True

    def pending(self) -> List[Contact]:
        return [c for c in self.items if c.state == "look"]

    def listed(self) -> List[Contact]:
        """Contacts worth showing: confirmed by the lidar (any state after 'new', except walls)."""
        return [c for c in self.items if c.id > 0]
