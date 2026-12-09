"""Flow-drift estimator: fuses lidar, camera and SLAM into the map <- odom correction (pure numpy).

PX4 flies on optical flow + gyro (its local frame = "odom").  That estimate drifts:
  * flow velocity scale / bias errors (height, texture, lighting) -> position drift
  * gyro bias / magnetometer indoors -> heading drift (the whole odom frame turns)
The companion removes the drift with a correction T = (tx, ty, tyaw):

        map pose  =  R(tyaw) * odom pose + t          (yaw: odom yaw + tyaw)

State  [tx, ty, tyaw, bx, by]   b = drift VELOCITY of the odom frame (m/s, map frame): between lidar
fixes the correction keeps moving at the rate the flow is currently drifting.

Measurements
  * lidar scan matched to the SLAM map (10 Hz) -> map pose of the drone, with the matcher's own 3x3
    covariance (a long corridor gives little information along it - handled automatically)
  * slam_toolbox map->odom (sparse, after every 0.5 m of travel) -> weak T measurement / start value
  * stereo visual odometry (camera) -> TRUE velocity in the body frame; minus the flow velocity it is a
    direct measurement of b, so drift is predicted where the lidar has nothing to match

Every measurement is gated (chi-square).  A run of consistent rejected lidar fixes (the estimate was
wrong, e.g. after a long featureless stretch) re-initialises the position part.
"""
import math
from dataclasses import dataclass

import numpy as np


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


@dataclass
class DriftParams:
    q_t: float = 0.02          # m/sqrt(s): random walk of the offset itself
    q_yaw: float = 0.004       # rad/sqrt(s): heading drift of the odom frame (gyro bias ~0.2 deg/s)
    q_b: float = 0.02          # m/s/sqrt(s): change of the drift velocity (flow scale x speed changes)
    b_max: float = 0.30        # m/s, drift velocity clamp
    gate3: float = 16.3        # chi2 3 dof, 99.9 %
    gate2: float = 13.8        # chi2 2 dof, 99.9 %
    reject_reset: int = 15     # consecutive rejected-but-consistent lidar fixes -> re-initialise
    consistent: float = 0.10   # m: rejected fixes agreeing this well with each other count as consistent
    slam_sigma: float = 0.10   # m, slam_toolbox map->odom measurement noise
    slam_sigma_yaw: float = 0.05
    vo_sigma: float = 0.05     # m/s, VO velocity noise (+ 5 % of speed)


class DriftFilter:
    def __init__(self, p: DriftParams = DriftParams()):
        self.p = p
        self.s = np.zeros(5)
        self.P = np.diag([0.05, 0.05, 0.02, 0.01, 0.01])
        self.t = None
        self.ready = False
        self.n_lidar = self.n_lidar_rej = self.n_vo = self.n_vo_rej = self.n_slam = self.n_slam_rej = 0
        self.n_resets = 0
        self.last_lidar_t = self.last_vo_t = self.last_slam_t = -1e9
        self._rej = []                                         # recent rejected lidar fixes (as T)

    # ------------------------------------------------------------ basics
    def init(self, T, t=None):
        self.s[:] = (T[0], T[1], T[2], 0.0, 0.0)
        self.P = np.diag([0.02, 0.02, 0.01, 0.01, 0.01])
        self.t, self.ready = t, True

    @property
    def T(self):
        return float(self.s[0]), float(self.s[1]), float(self.s[2])

    @property
    def b(self):
        return float(self.s[3]), float(self.s[4])

    def predict(self, t):
        if self.t is None:
            self.t = t
            return
        dt = t - self.t
        if dt <= 0:
            return
        dt = min(dt, 0.5)
        self.t = t
        F = np.eye(5)
        F[0, 3] = F[1, 4] = dt
        self.s = F @ self.s
        p = self.p
        Q = np.diag([p.q_t ** 2 * dt, p.q_t ** 2 * dt, p.q_yaw ** 2 * dt, p.q_b ** 2 * dt, p.q_b ** 2 * dt])
        self.P = F @ self.P @ F.T + Q

    def _update(self, H, y, R, gate):
        S = H @ self.P @ H.T + R
        try:
            Si = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return False, float("inf")
        d2 = float(y @ Si @ y)
        if d2 > gate:
            return False, d2
        K = self.P @ H.T @ Si
        self.s = self.s + K @ y
        self.s[2] = wrap(self.s[2])
        bn = math.hypot(self.s[3], self.s[4])
        if bn > self.p.b_max:
            self.s[3:5] *= self.p.b_max / bn
        I_KH = np.eye(5) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        return True, d2

    def predicted_map_pose(self, odom_pose):
        ox, oy, oyaw = odom_pose
        tx, ty, tyaw = self.T
        q = rot(tyaw) @ np.array([ox, oy])
        return float(q[0] + tx), float(q[1] + ty), wrap(oyaw + tyaw)

    @staticmethod
    def T_from(odom_pose, map_pose):
        """The correction that maps odom_pose exactly onto map_pose."""
        tyaw = wrap(map_pose[2] - odom_pose[2])
        q = rot(tyaw) @ np.array(odom_pose[:2])
        return map_pose[0] - q[0], map_pose[1] - q[1], tyaw

    # ------------------------------------------------------- measurements
    def update_map_pose(self, t, odom_pose, map_pose, cov):
        """Lidar scan matched to the map: map pose of the drone (x, y, yaw) + 3x3 covariance."""
        if not self.ready:
            self.init(self.T_from(odom_pose, map_pose), t)
            self.last_lidar_t = t
            return True
        self.predict(t)
        ox, oy, _ = odom_pose
        tyaw = self.s[2]
        c, s = math.cos(tyaw), math.sin(tyaw)
        H = np.zeros((3, 5))
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        H[0, 2] = -s * ox - c * oy
        H[1, 2] = c * ox - s * oy
        h = self.predicted_map_pose(odom_pose)
        y = np.array([map_pose[0] - h[0], map_pose[1] - h[1], wrap(map_pose[2] - h[2])])
        R = np.asarray(cov, dtype=float) + np.diag([1e-4, 1e-4, 1e-5])
        ok, _ = self._update(H, y, R, self.p.gate3)
        if ok:
            self.n_lidar += 1
            self.last_lidar_t = t
            self._rej = []
            return True
        self.n_lidar_rej += 1
        Tm = self.T_from(odom_pose, map_pose)
        self._rej = [q for q in self._rej if t - q[0] < 3.0] + [(t, Tm)]
        if len(self._rej) >= self.p.reject_reset:
            pts = np.array([q[1][:2] for q in self._rej])
            if np.ptp(pts[:, 0]) < self.p.consistent and np.ptp(pts[:, 1]) < self.p.consistent:
                b = self.s[3:5].copy()                    # the lidar agrees with itself, not with us
                self.init(Tm, t)
                self.s[3:5] = b * 0.0
                self.n_resets += 1
                self.last_lidar_t = t
                self._rej = []
                return True
        return False

    def update_slam(self, t, T_slam):
        """slam_toolbox map->odom: start value, then a weak measurement of T itself."""
        if not self.ready:
            self.init(T_slam, t)
            self.last_slam_t = t
            return True
        self.predict(t)
        H = np.zeros((3, 5))
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        y = np.array([T_slam[0] - self.s[0], T_slam[1] - self.s[1], wrap(T_slam[2] - self.s[2])])
        p = self.p
        R = np.diag([p.slam_sigma ** 2, p.slam_sigma ** 2, p.slam_sigma_yaw ** 2])
        ok, _ = self._update(H, y, R, p.gate3)
        self.n_slam += ok
        self.n_slam_rej += not ok
        if ok:
            self.last_slam_t = t
        return ok

    def update_velocity(self, t, v_odom, odom_yaw, v_body_true, sigma=None):
        """Visual odometry: true body velocity (x fwd, y left).  v_odom: PX4 (flow) velocity in the odom
        frame.  u = R(odom yaw) v_body - v_odom is the flow error in the odom frame; b = R(tyaw) u."""
        if not self.ready:
            return False
        self.predict(t)
        vb = np.asarray(v_body_true, dtype=float)[:2]
        u = rot(odom_yaw) @ vb - np.asarray(v_odom, dtype=float)
        tyaw = self.s[2]
        H = np.zeros((2, 5))
        H[:, 3:5] = rot(-tyaw)
        y = u - rot(-tyaw) @ self.s[3:5]
        sig = self.p.vo_sigma + 0.05 * float(np.hypot(*vb)) if sigma is None else sigma
        ok, _ = self._update(H, y, np.eye(2) * sig ** 2, self.p.gate2)
        self.n_vo += ok
        self.n_vo_rej += not ok
        if ok:
            self.last_vo_t = t
        return ok

    def health(self, t):
        return {"ready": self.ready,
                "lidar_age": round(t - self.last_lidar_t, 2), "vo_age": round(t - self.last_vo_t, 2),
                "slam_age": round(t - self.last_slam_t, 2),
                "std_xy": round(math.sqrt(max(self.P[0, 0], self.P[1, 1])), 3),
                "std_yaw_deg": round(math.degrees(math.sqrt(self.P[2, 2])), 2),
                "drift_vel": [round(v, 3) for v in self.b],
                "lidar": self.n_lidar, "lidar_rej": self.n_lidar_rej, "vo": self.n_vo, "vo_rej": self.n_vo_rej,
                "slam": self.n_slam, "resets": self.n_resets}
