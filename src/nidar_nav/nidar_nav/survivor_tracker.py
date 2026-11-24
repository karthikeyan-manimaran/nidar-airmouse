"""Multi-frame survivor de-duplication (pure python).

Single-frame YOLO detections are noisy (false positives, depth jitter).  A
survivor is only *confirmed* after `min_hits` detections on distinct frames
that agree on map position (within `merge_radius`).
"""
import math
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class Track:
    x: float
    y: float
    w: float                     # accumulated weight
    hits: int = 1
    last_t: float = 0.0
    first_t: float = 0.0
    score_max: float = 0.0
    confirmed: bool = False
    id: int = 0                  # assigned on confirmation (1..max)


class SurvivorTracker:
    def __init__(self, merge_radius: float = 0.6, min_hits: int = 3,
                 min_score: float = 0.5, max_survivors: int = 6,
                 min_dt: float = 0.15, track_ttl: float = 15.0):
        self.merge_radius = merge_radius
        self.min_hits = min_hits
        self.min_score = min_score
        self.max_survivors = max_survivors
        self.min_dt = min_dt
        self.track_ttl = track_ttl
        self.tracks: List[Track] = []
        self._next_id = 1

    def add(self, x: float, y: float, score: float, t: float) -> Optional[Track]:
        """Feed one localised detection.  Returns the track if it was *newly
        confirmed* by this call, else None."""
        if score < self.min_score:
            return None
        best, best_d = None, self.merge_radius
        for tr in self.tracks:
            d = math.hypot(tr.x - x, tr.y - y)
            if d < best_d:
                best, best_d = tr, d
        if best is None:
            if self.n_confirmed >= self.max_survivors:
                return None
            self.tracks.append(Track(x=x, y=y, w=score, last_t=t, first_t=t, score_max=score))
            return None

        tr = best
        if t - tr.last_t < self.min_dt:          # same frame burst, don't double count
            return None
        tr.x = (tr.x * tr.w + x * score) / (tr.w + score)
        tr.y = (tr.y * tr.w + y * score) / (tr.w + score)
        tr.w += score
        tr.hits += 1
        tr.last_t = t
        tr.score_max = max(tr.score_max, score)
        if not tr.confirmed and tr.hits >= self.min_hits and self.n_confirmed < self.max_survivors:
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
