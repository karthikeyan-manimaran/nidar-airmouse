"""Lidar scan -> SLAM map matching (pure numpy / OpenCV, no ROS).

Gauss-Newton on a likelihood field: every scan point should lie ON a wall of the occupancy grid,
i.e. where the distance transform of the occupied cells is zero.  Starting from the predicted pose
(flow odometry + current drift estimate) a few iterations pull the scan onto the walls.

Returns the map pose of the scan origin AND its covariance from the Gauss-Newton Hessian: in a long
straight corridor the along-corridor direction has (almost) no information -> large variance there, so
the fusion filter trusts flow / visual odometry in that direction and the lidar across it.
"""
import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class MatchParams:
    max_dist: float = 0.40      # m, distance field clipped here (beyond = outlier, no pull)
    huber: float = 0.05         # m, robust weight scale
    sigma: float = 0.03         # m, per-point noise for the covariance
    iters: int = 12
    max_points: int = 400
    rmin: float = 0.20
    rmax: float = 8.0
    min_points: int = 60
    min_inliers: float = 0.45   # fraction of points within `inlier` of a wall
    inlier: float = 0.06        # m
    max_step: float = 0.35      # m: a correction larger than this from the prediction = failed match
    max_step_yaw: float = 0.20  # rad


@dataclass
class MatchResult:
    ok: bool
    pose: tuple                 # (x, y, yaw) map frame
    cov: np.ndarray             # 3x3
    inliers: float              # fraction of points on a wall
    n: int
    why: str = ""


class LikelihoodField:
    """Distance-to-wall field + gradients of one occupancy grid (bool occ, row = y)."""

    def __init__(self, occ: np.ndarray, res: float, ox: float, oy: float, max_dist: float = 0.40):
        self.res, self.ox, self.oy = res, ox, oy
        self.H, self.W = occ.shape
        d = cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * res
        self.D = np.minimum(d, max_dist).astype(np.float32)
        self.gy, self.gx = np.gradient(self.D, res)
        self.n_occ = int(occ.sum())

    def sample(self, x, y):
        """Bilinear D, dD/dx, dD/dy at world points; outside the grid = max."""
        u = (x - self.ox) / self.res - 0.5
        v = (y - self.oy) / self.res - 0.5
        inside = (u >= 0) & (u < self.W - 1) & (v >= 0) & (v < self.H - 1)
        u = np.clip(u, 0, self.W - 1.001)
        v = np.clip(v, 0, self.H - 1.001)
        u0, v0 = u.astype(np.int64), v.astype(np.int64)
        fu, fv = u - u0, v - v0
        out = []
        for F in (self.D, self.gx, self.gy):
            a = F[v0, u0] * (1 - fu) + F[v0, u0 + 1] * fu
            b = F[v0 + 1, u0] * (1 - fu) + F[v0 + 1, u0 + 1] * fu
            out.append(a * (1 - fv) + b * fv)
        D, gx, gy = out
        D = np.where(inside, D, self.D.max())
        gx = np.where(inside, gx, 0.0)
        gy = np.where(inside, gy, 0.0)
        return D, gx, gy


def match_scan(field: LikelihoodField, pts_body: np.ndarray, guess, p: MatchParams = MatchParams()) -> MatchResult:
    """pts_body: (N, 2) scan points in the body frame (x fwd, y left).  guess: (x, y, yaw) map pose."""
    gx0, gy0, gth0 = guess
    if pts_body is None or len(pts_body) == 0:
        return MatchResult(False, guess, np.eye(3), 0.0, 0, "no points")
    r = np.hypot(pts_body[:, 0], pts_body[:, 1])
    P = pts_body[(r > p.rmin) & (r < p.rmax)]
    if len(P) > p.max_points:
        P = P[np.linspace(0, len(P) - 1, p.max_points).astype(np.int64)]
    if len(P) < p.min_points or field.n_occ < 50:
        return MatchResult(False, guess, np.eye(3), 0.0, len(P), "too few points / empty map")
    bx, by = P[:, 0], P[:, 1]
    x, y, th = float(gx0), float(gy0), float(gth0)
    H = np.eye(3)
    for _ in range(p.iters):
        c, s = math.cos(th), math.sin(th)
        wx = x + c * bx - s * by
        wy = y + s * bx + c * by
        D, dx, dy = field.sample(wx, wy)
        w = np.where(D < p.huber, 1.0, p.huber / np.maximum(D, 1e-9))     # Huber
        w = np.where(D >= p.max_dist - 1e-3, 0.0, w)                       # beyond the field: no info
        J = np.stack([dx, dy, dx * (-s * bx - c * by) + dy * (c * bx - s * by)], axis=1)
        Jw = J * w[:, None]
        H = Jw.T @ J + np.diag([1e-6, 1e-6, 1e-6])
        g = Jw.T @ D
        try:
            step = -np.linalg.solve(H + 1e-3 * np.diag(np.diag(H)), g)
        except np.linalg.LinAlgError:
            return MatchResult(False, guess, np.eye(3), 0.0, len(P), "singular")
        step[2] = max(-0.1, min(0.1, step[2]))
        step[:2] = np.clip(step[:2], -0.15, 0.15)
        x, y, th = x + step[0], y + step[1], th + step[2]
        if abs(step[0]) + abs(step[1]) < 1e-4 and abs(step[2]) < 1e-4:
            break
    c, s = math.cos(th), math.sin(th)
    D, _, _ = field.sample(x + c * bx - s * by, y + s * bx + c * by)
    inl = float((D < p.inlier).mean())
    try:
        cov = np.linalg.inv(H) * p.sigma ** 2
    except np.linalg.LinAlgError:
        cov = np.eye(3)
    cov = 0.5 * (cov + cov.T)
    dth = math.atan2(math.sin(th - gth0), math.cos(th - gth0))
    pose = (x, y, math.atan2(math.sin(th), math.cos(th)))
    if inl < p.min_inliers:
        return MatchResult(False, pose, cov, inl, len(P), f"only {inl:.0%} on walls")
    if math.hypot(x - gx0, y - gy0) > p.max_step or abs(dth) > p.max_step_yaw:
        return MatchResult(False, pose, cov, inl, len(P), "jump")
    return MatchResult(True, pose, cov, inl, len(P))


def grid_field(data, width, height, res, ox, oy, occ_thresh=65, max_dist=0.40) -> Optional[LikelihoodField]:
    occ = np.asarray(data, dtype=np.int8).reshape(height, width) >= occ_thresh
    if occ.sum() < 50:
        return None
    return LikelihoodField(occ, res, ox, oy, max_dist)
