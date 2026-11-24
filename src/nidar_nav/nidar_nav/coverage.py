"""Camera coverage memory.

Frontier exploration finds every *wall*, but survivors are found by the camera,
and a camera facing forward doesn't see the corners of the room it just flew
through.  This tracks which floor cells the camera has actually looked at so the
mission manager can (a) spin in place where a lot is unseen and (b) revisit
unseen areas once the map is complete.
"""
import math
import numpy as np

from .costmap import GridMap


class Coverage:
    def __init__(self, res: float = 0.1, half_extent: float = 25.0):
        self.res = res
        self.half = half_extent
        n = int(2 * half_extent / res)
        self.n = n
        self.seen = np.zeros((n, n), dtype=bool)        # [iy, ix], world-fixed

    # -- helpers ---------------------------------------------------------
    def _idx(self, xs, ys):
        ix = np.floor((xs + self.half) / self.res).astype(np.int64)
        iy = np.floor((ys + self.half) / self.res).astype(np.int64)
        ok = (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)
        return ix, iy, ok

    @staticmethod
    def _rays(gm: GridMap, x, y, angles, max_range, step):
        d = np.arange(step, max_range + 1e-9, step)
        X = x + np.cos(angles)[:, None] * d[None, :]
        Y = y + np.sin(angles)[:, None] * d[None, :]
        fr = gm.free_at(X.ravel(), Y.ravel()).reshape(X.shape)
        vis = np.logical_and.accumulate(fr, axis=1)       # occluded by first non-free cell
        return X, Y, vis

    # -- API -------------------------------------------------------------
    def mark_fov(self, gm: GridMap, x: float, y: float, yaw: float,
                 fov: float, max_range: float, n_rays: int = 41, step: float = 0.07) -> None:
        angles = yaw + np.linspace(-fov / 2, fov / 2, n_rays)
        X, Y, vis = self._rays(gm, x, y, angles, max_range, step)
        ix, iy, ok = self._idx(X[vis], Y[vis])
        self.seen[iy[ok], ix[ok]] = True

    def potential_new(self, gm: GridMap, x: float, y: float, radius: float,
                      n_rays: int = 72, step: float = 0.07) -> int:
        """How many not-yet-seen floor cells are visible (line of sight) from here
        within radius - i.e. what a 360 deg spin would add."""
        angles = np.linspace(-math.pi, math.pi, n_rays, endpoint=False)
        X, Y, vis = self._rays(gm, x, y, angles, radius, step)
        ix, iy, ok = self._idx(X[vis], Y[vis])
        ix, iy = ix[ok], iy[ok]
        new = ~self.seen[iy, ix]
        return int(np.unique(iy[new] * self.n + ix[new]).size)

    def unseen_mask(self, gm: GridMap) -> np.ndarray:
        """Per-cell (in gm's grid): known-free and never inside the camera view."""
        H, W = gm.shape
        cc, rr = np.meshgrid(np.arange(W), np.arange(H))
        xs = gm.ox + (cc + 0.5) * gm.res
        ys = gm.oy + (rr + 0.5) * gm.res
        ix, iy, ok = self._idx(xs.ravel(), ys.ravel())
        seen = np.zeros(xs.size, dtype=bool)
        seen[ok] = self.seen[iy[ok], ix[ok]]
        return gm.free & ~seen.reshape(H, W)
