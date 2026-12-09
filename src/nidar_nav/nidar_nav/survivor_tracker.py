"""Survivor evidence: body-part grouping per frame + multi-frame de-duplication (pure python).

At 1 m flight height a survivor (a mannequin in the competition) is often only partly in view: a head over a
cubicle wall, legs on the floor at the bottom of the image, a torso cut by the image edge.  The team detector
outputs `whole_body`, `head`, `torso` and `limb`; any of them is evidence of a survivor.

1. group_parts(): one frame's detections -> person candidates.  A part box that lies inside a whole_body box
   joins that body; loose parts (no body box) that touch each other form one candidate (head + torso of the
   same mannequin).  Each class has its own minimum score; the candidate's evidence is
   1 - prod(1 - best score per class), so head 0.5 + torso 0.5 -> 0.75 (two independent parts agree).
2. SurvivorTracker: a candidate becomes a survivor only after `min_hits` distinct frames that agree on the
   map position (within `merge_radius`) AND enough summed evidence - single-frame false alarms (a chair seen
   as a leg, a coat on a rack) do not survive that.
"""
import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from .lidar_refine import floor_point

PART_LABELS = ("whole_body", "head", "torso", "limb")
# chosen on mannequin photos (full + head/torso/leg crops) vs furniture/office scenes - see README 6e
DEFAULT_CLASS_MIN = {"whole_body": 0.45, "head": 0.45, "torso": 0.45, "limb": 0.50}
# range cue per class when there is no depth: which box edge touches the floor / a known size
FLOOR_LABELS = ("whole_body", "limb", "torso")   # box bottom ~ on the floor (sitting / lying survivor)
HEAD_WIDTH = 0.17                                # m, adult (mannequin) head width for the size cue
# plausible metric size of the box's longer side (m) - rejects e.g. a 'whole_body' that would be 4 m tall
SIZE_RANGE = {"whole_body": (0.25, 2.3), "head": (0.08, 0.45), "torso": (0.15, 1.0), "limb": (0.05, 1.4)}


@dataclass
class PartBox:
    label: str
    score: float
    u0: float
    v0: float
    u1: float
    v1: float

    @property
    def area(self) -> float:
        return max(0.0, self.u1 - self.u0) * max(0.0, self.v1 - self.v0)


@dataclass
class Candidate:
    boxes: List[PartBox]
    score: float                 # combined evidence 0..1
    parts: Set[str]

    def best(self, label: str) -> Optional[PartBox]:
        b = [x for x in self.boxes if x.label == label]
        return max(b, key=lambda x: x.score) if b else None


def _inter(a: PartBox, b: PartBox, grow_a: float = 0.0, grow_b: float = 0.0) -> float:
    ga_u, ga_v = (a.u1 - a.u0) * grow_a, (a.v1 - a.v0) * grow_a
    gb_u, gb_v = (b.u1 - b.u0) * grow_b, (b.v1 - b.v0) * grow_b
    w = min(a.u1 + ga_u, b.u1 + gb_u) - max(a.u0 - ga_u, b.u0 - gb_u)
    h = min(a.v1 + ga_v, b.v1 + gb_v) - max(a.v0 - ga_v, b.v0 - gb_v)
    return max(0.0, w) * max(0.0, h)


def combine(scores: Dict[str, float]) -> float:
    """Evidence from the best score of each part class (independent cues -> noisy OR)."""
    p = 1.0
    for s in scores.values():
        p *= 1.0 - min(max(s, 0.0), 0.99)
    return 1.0 - p


def group_parts(dets: Iterable[PartBox], class_min: Optional[Dict[str, float]] = None,
                labels: Sequence[str] = PART_LABELS, inside: float = 0.6, touch: float = 0.10,
                limb_only: float = 0.8) -> List[Candidate]:
    """Group one frame's detections into person candidates.

    dets: every detection of the frame (any class).  Boxes below their class minimum are dropped.
    inside: a part joins a whole_body box when this fraction of the part's area is inside it.
    touch:  loose parts are the same person when their boxes, grown by this fraction, overlap.
    limb_only: evidence factor for a candidate that is ONLY limb boxes - chair / table / rack legs look like
               limbs (office chair base: limb 0.59), so a lone limb needs a stronger detection.
    """
    cm = dict(DEFAULT_CLASS_MIN)
    if class_min:
        cm.update(class_min)
    keep = [d for d in dets if d.label in labels and d.score >= cm.get(d.label, 1.01) and d.area > 0]
    bodies = [d for d in keep if d.label == "whole_body"]
    parts = [d for d in keep if d.label != "whole_body"]
    groups: List[List[PartBox]] = [[b] for b in bodies]
    loose: List[PartBox] = []
    for p in parts:
        best, best_f = None, inside
        for i, b in enumerate(bodies):
            f = _inter(p, b) / p.area
            if f >= best_f:
                best, best_f = i, f
        if best is None:
            loose.append(p)
        else:
            groups[best].append(p)
    # union-find over the loose parts
    par = list(range(len(loose)))

    def root(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for i in range(len(loose)):
        for j in range(i + 1, len(loose)):
            if _inter(loose[i], loose[j], touch, touch) > 0:
                par[root(i)] = root(j)
    by_root: Dict[int, List[PartBox]] = {}
    for i, p in enumerate(loose):
        by_root.setdefault(root(i), []).append(p)
    groups += list(by_root.values())
    out = []
    for g in groups:
        best: Dict[str, float] = {}
        for d in g:
            best[d.label] = max(best.get(d.label, 0.0), d.score)
        sc = combine(best)
        if set(best) == {"limb"}:
            sc *= limb_only
        out.append(Candidate(boxes=g, score=sc, parts=set(best)))
    out.sort(key=lambda c: -c.score)
    return out


def locate_candidate(cand: Candidate, T: np.ndarray, K: Tuple[float, float, float, float], W: int, H: int,
                     depth: Optional[np.ndarray] = None, floor_z: Optional[float] = None,
                     floor_back: float = 0.20, roi: float = 0.4, dmin: float = 0.4, dmax: float = 5.0,
                     border: int = 3, check_size: bool = True):
    """Map position of a person candidate.  T: map <- camera optical (4x4), K: fx fy cx cy.

    Cues, best first:
      depth  - median depth of the central part of a box (torso, whole_body, head, limb - torso is the most
               solid surface; a limb box is mostly background)
      floor  - box bottom of a whole_body / limb / torso box = floor contact of a sitting or lying survivor
               (only when the bottom edge is inside the image); centre = contact + floor_back further away
      head   - head width ~0.17 m -> range from the box width (head not cut by the image border)
    Returns (p_map[4], p_cam[4], anchor PartBox, cue) or None.  Rejects metrically implausible boxes."""
    fx, fy, cx, cy = K
    Tinv = None

    def size_ok(b: PartBox, z: float) -> bool:
        if not check_size or z <= 0:
            return True
        lo, hi = SIZE_RANGE.get(b.label, (0.0, 1e9))
        s = max(b.u1 - b.u0, b.v1 - b.v0) * z / fx
        # a box cut by the image border is smaller than the object: only the upper bound applies
        cut = b.u0 <= border or b.v0 <= border or b.u1 >= W - border or b.v1 >= H - border
        return s <= hi and (cut or s >= lo)

    if depth is not None:
        for lab in ("torso", "whole_body", "head", "limb"):
            b = cand.best(lab)
            if b is None:
                continue
            cu, cv_ = (b.u0 + b.u1) / 2, (b.v0 + b.v1) / 2
            hw, hh = (b.u1 - b.u0) * roi / 2, (b.v1 - b.v0) * roi / 2
            a, bb = int(max(0, cu - hw)), int(min(W, cu + hw + 1))
            c, e = int(max(0, cv_ - hh)), int(min(H, cv_ + hh + 1))
            if bb <= a or e <= c:
                continue
            patch = depth[c:e, a:bb]
            valid = patch[(patch > dmin) & (patch < dmax)]
            if valid.size >= 5:
                z = float(np.median(valid))
                if not size_ok(b, z):
                    return None
                p_cam = np.array([(cu - cx) / fx * z, (cv_ - cy) / fy * z, z, 1.0])
                return T @ p_cam, p_cam, b, "depth"
    if floor_z is not None:
        for lab in FLOOR_LABELS:
            b = cand.best(lab)
            if b is None or b.v1 >= H - border:
                continue
            cu = (b.u0 + b.u1) / 2
            fp = floor_point(T, cu, b.v1, fx, fy, cx, cy, floor_z)
            if fp is None or fp[2] > dmax:
                continue
            ox, oy = T[0, 3], T[1, 3]
            k = (fp[2] + floor_back) / max(fp[2], 1e-6)
            p_map = np.array([ox + (fp[0] - ox) * k, oy + (fp[1] - oy) * k, floor_z, 1.0])
            if Tinv is None:
                Tinv = np.linalg.inv(T)
            p_cam = Tinv @ p_map
            if not size_ok(b, float(p_cam[2])):
                return None
            return p_map, p_cam, b, "floor"
    b = cand.best("head")
    if b is not None and b.u0 > border and b.u1 < W - border and b.u1 - b.u0 >= 4:
        z = fx * HEAD_WIDTH / (b.u1 - b.u0)
        if dmin <= z <= dmax:
            cu, cv_ = (b.u0 + b.u1) / 2, (b.v0 + b.v1) / 2
            p_cam = np.array([(cu - cx) / fx * z, (cv_ - cy) / fy * z, z, 1.0])
            return T @ p_cam, p_cam, b, "head-size"
    return None


@dataclass
class Track:
    x: float
    y: float
    w: float                     # accumulated evidence
    hits: int = 1
    last_t: float = 0.0
    first_t: float = 0.0
    score_max: float = 0.0
    confirmed: bool = False
    id: int = 0                  # assigned on confirmation (1..max)
    parts: Set[str] = field(default_factory=set)
    pw: float = 0.0              # position weight (evidence / range^2: close views are far more exact)
    rmin: float = 1.0            # closest camera range it was seen from (m): its position is ~0.35 x that exact


class SurvivorTracker:
    def __init__(self, merge_radius: float = 0.6, min_hits: int = 3,
                 min_score: float = 0.5, max_survivors: int = 6,
                 min_dt: float = 0.15, track_ttl: float = 15.0, min_evidence: float = 0.0,
                 range_gate: float = 0.35):
        """min_score: a frame's candidate below this is ignored.  min_evidence: summed evidence of the
        track needed for confirmation (on top of min_hits); 0 = hits only."""
        self.merge_radius = merge_radius
        self.min_hits = min_hits
        self.min_score = min_score
        self.max_survivors = max_survivors
        self.min_dt = min_dt
        self.track_ttl = track_ttl
        self.min_evidence = min_evidence
        self.range_gate = range_gate
        self.tracks: List[Track] = []
        self._next_id = 1

    def add(self, x: float, y: float, score: float, t: float,
            parts: Optional[Iterable[str]] = None, rng: Optional[float] = None) -> Optional[Track]:
        """Feed one localised candidate (rng: its distance from the camera, m - the position of a track
        is the mean weighted by score / rng^2).  Returns the track if it was *newly confirmed* by this
        call.  Tracks that end up within merge_radius of each other are merged (one mannequin seen from
        far, then close, must stay ONE survivor - Gazebo: 3 markers on one mannequin)."""
        if score < self.min_score:
            return None
        parts = set(parts or ())
        r = max(rng if rng is not None else 1.0, 1.0)
        pw = score / r ** 2
        best, best_d = None, float("inf")
        for tr in self.tracks:
            d = math.hypot(tr.x - x, tr.y - y)
            if d < self._gate(r, tr.rmin) and d < best_d:
                best, best_d = tr, d
        if best is None:
            if self.n_confirmed >= self.max_survivors:
                return None
            self.tracks.append(Track(x=x, y=y, w=score, last_t=t, first_t=t, score_max=score, parts=parts, pw=pw,
                                     rmin=r))
            return self._maybe_confirm(self.tracks[-1])

        tr = best
        if t - tr.last_t < self.min_dt:          # same frame burst, don't double count
            tr.parts |= parts
            return None
        tr.x = (tr.x * tr.pw + x * pw) / (tr.pw + pw)
        tr.y = (tr.y * tr.pw + y * pw) / (tr.pw + pw)
        tr.pw += pw
        tr.rmin = min(tr.rmin, r)
        tr.w += score
        tr.hits += 1
        tr.last_t = t
        tr.score_max = max(tr.score_max, score)
        tr.parts |= parts
        tr = self._merge_near(tr)
        return self._maybe_confirm(tr)

    def _gate(self, ra: float, rb: float) -> float:
        """Same survivor if closer than this: merge_radius, wider when one of the two positions only comes
        from a far view (camera range errors grow with range: ~0.35 m per m in Gazebo)."""
        return max(self.merge_radius, self.range_gate * max(ra, rb))

    def _merge_near(self, tr: Track) -> Track:
        """Merge every other track within merge_radius into one (the confirmed / older id survives)."""
        while True:
            other = next((o for o in self.tracks if o is not tr
                          and math.hypot(o.x - tr.x, o.y - tr.y) < self._gate(tr.rmin, o.rmin)), None)
            if other is None:
                return tr
            keep, gone = sorted((tr, other), key=lambda k: (not k.confirmed, k.id if k.confirmed else 0, k.first_t))
            pw = keep.pw + gone.pw
            if pw > 0:
                keep.x = (keep.x * keep.pw + gone.x * gone.pw) / pw
                keep.y = (keep.y * keep.pw + gone.y * gone.pw) / pw
            keep.pw, keep.w, keep.hits = pw, keep.w + gone.w, keep.hits + gone.hits
            keep.rmin = min(keep.rmin, gone.rmin)
            keep.last_t, keep.first_t = max(keep.last_t, gone.last_t), min(keep.first_t, gone.first_t)
            keep.score_max, keep.parts = max(keep.score_max, gone.score_max), keep.parts | gone.parts
            self.tracks.remove(gone)
            tr = keep

    def _maybe_confirm(self, tr: Track) -> Optional[Track]:
        if (not tr.confirmed and tr.hits >= self.min_hits and tr.w >= self.min_evidence
                and self.n_confirmed < self.max_survivors):
            tr.confirmed = True
            tr.id = self._next_id
            self._next_id += 1
            return tr
        return None

    def prune(self, t: float) -> None:
        self.tracks = [tr for tr in self.tracks
                       if tr.confirmed or (t - tr.last_t) < self.track_ttl]

    @property
    def n_confirmed(self) -> int:
        return sum(1 for tr in self.tracks if tr.confirmed)

    def confirmed(self) -> List[Track]:
        return sorted((tr for tr in self.tracks if tr.confirmed), key=lambda tr: tr.id)
