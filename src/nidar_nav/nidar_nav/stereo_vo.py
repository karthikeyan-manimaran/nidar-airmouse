"""Stereo visual odometry for the IMX219-83 (pure OpenCV / numpy, no ROS).

For every new rectified pair:
  1. corners of the PREVIOUS left image are tracked into the previous RIGHT image (same row in a
     rectified pair) -> disparity -> 3D point (previous camera frame)
  2. the same corners are tracked into the CURRENT left image (Lucas-Kanade)
  3. PnP + RANSAC: 3D (previous) <-> 2D (current) -> camera motion between the frames
  4. motion / dt, rotated through the camera tilt into the body frame (x fwd, y left, z up)

The result is the drone's TRUE velocity, independent of the optical-flow sensor -> the drift filter
uses it to measure how fast the flow is drifting.  The camera looks 30 deg down: the floor, door frames
and walls give corners; a blank floor gives few -> 'None' (the lidar and flow carry on).
"""
import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class VOParams:
    max_corners: int = 300
    quality: float = 0.01
    min_dist: int = 8
    min_disp: float = 1.0       # px: farther than fx*B/1 px is useless
    max_depth: float = 6.0      # m
    row_tol: float = 1.0        # px, a rectified match stays on its row
    min_points: int = 25
    min_inliers: int = 20
    reproj: float = 1.5         # px, RANSAC
    max_speed: float = 2.0      # m/s, faster = a bad solution
    lk_win: int = 21


def cam_to_body(pitch_down: float) -> np.ndarray:
    """Rotation optical frame (x right, y down, z forward) -> body (x fwd, y left, z up), camera on the
    nose tilted pitch_down (rad) towards the floor."""
    o2l = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])       # optical -> camera_link
    c, s = math.cos(pitch_down), math.sin(pitch_down)
    ry = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])                   # nose-down pitch
    return ry @ o2l


@dataclass
class VOResult:
    v_body: np.ndarray          # m/s, body frame
    inliers: int
    n: int
    dt: float


class StereoVO:
    def __init__(self, K: np.ndarray, baseline: float, pitch_down: float, p: VOParams = VOParams()):
        self.K = np.asarray(K, dtype=np.float64)
        self.fx = float(self.K[0, 0])
        self.cx, self.cy, self.fy = float(self.K[0, 2]), float(self.K[1, 2]), float(self.K[1, 1])
        self.B = float(baseline)
        self.R_bc = cam_to_body(pitch_down)
        self.p = p
        self.prev = None                     # (left gray, right gray, t)
        self.n_ok = self.n_fail = 0
        self.last_rate = 0.0
        self.lk = dict(winSize=(p.lk_win, p.lk_win), maxLevel=3,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

    @staticmethod
    def gray(img):
        return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    def step(self, left, right, t: float) -> Optional[VOResult]:
        L, R = self.gray(left), self.gray(right)
        prev, self.prev = self.prev, (L, R, t)
        if prev is None:
            return None
        L0, R0, t0 = prev
        dt = t - t0
        if not (0.005 < dt < 0.5):
            return None
        p = self.p
        pts = cv2.goodFeaturesToTrack(L0, p.max_corners, p.quality, p.min_dist)
        if pts is None or len(pts) < p.min_points:
            return self._fail()
        # 1. stereo match in the previous pair -> 3D
        pr, st1, _ = cv2.calcOpticalFlowPyrLK(L0, R0, pts, None, **self.lk)
        # 2. temporal track previous left -> current left
        pc, st2, _ = cv2.calcOpticalFlowPyrLK(L0, L, pts, None, **self.lk)
        a, b, c = pts.reshape(-1, 2), pr.reshape(-1, 2), pc.reshape(-1, 2)
        disp = a[:, 0] - b[:, 0]
        ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (np.abs(a[:, 1] - b[:, 1]) < p.row_tol) & (disp > p.min_disp)
        Z = self.fx * self.B / np.maximum(disp, 1e-6)
        ok &= Z < p.max_depth
        if ok.sum() < p.min_points:
            return self._fail()
        X = (a[ok, 0] - self.cx) * Z[ok] / self.fx
        Y = (a[ok, 1] - self.cy) * Z[ok] / self.fy
        obj = np.stack([X, Y, Z[ok]], 1).astype(np.float64)
        img = c[ok].astype(np.float64)
        # 3. motion
        good, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, self.K, None, reprojectionError=p.reproj,
                                                   iterationsCount=100, flags=cv2.SOLVEPNP_ITERATIVE)
        if not good or inl is None or len(inl) < p.min_inliers:
            return self._fail()
        idx = inl.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(obj[idx], img[idx], self.K, None, rvec, tvec)
        Rm, _ = cv2.Rodrigues(rvec)
        self.last_rate = float(np.linalg.norm(rvec)) / dt         # rad/s, for the sync error model
        cam_disp = -Rm.T @ tvec.ravel()             # camera centre now, in the previous camera frame
        v = self.R_bc @ (cam_disp / dt)
        if np.linalg.norm(v) > p.max_speed:
            return self._fail()
        self.n_ok += 1
        return VOResult(v, int(len(idx)), int(ok.sum()), dt)

    def _fail(self):
        self.n_fail += 1
        return None
