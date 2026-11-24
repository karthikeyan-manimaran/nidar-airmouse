"""Companion-side state estimator (pure numpy, no ROS).

Fuses, in the odom frame:
  * visual odometry from the D455 (rtabmap RGB-D odometry)  - relative pose increments
  * optical-flow body velocity from PX4 (flow sensor is on the Pixhawk CAN bus)
  * gyro yaw rate (Pixhawk IMU)
  * height from the downward rangefinder, through the outlier-rejecting
    low-pass filter used by nickrehm/AutoQuad (odometry.py)

State: [x, y, z, vx, vy, vz, yaw]   (odom frame, z up, yaw CCW from +x)

The lidar SLAM correction (map->odom) is applied *outside* this filter by
slam_toolbox, so drift here is removed at the map level and this estimate only
needs to be smooth and locally accurate.
"""
import math
from dataclasses import dataclass

import numpy as np


def wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class AltitudeFilter:
    """Port of AutoQuad's rangefinder handling: a reading that jumps more than
    `jump` from the last accepted value is rejected (dropouts, flying over a
    box/dummy), unless `confirm_n` consecutive readings agree, which means the
    floor really changed.  Accepted values are then low-passed."""

    def __init__(self, jump: float = 0.5, confirm_n: int = 35, beta: float = 0.35,
                 init: float = 0.0, min_valid: float = 0.02, max_valid: float = 8.0):
        self.jump, self.confirm_n, self.beta = jump, confirm_n, beta
        self.accepted = init
        self.filtered = init
        self.count = 0
        self.candidate = None
        self.cand_age = 0
        self.min_valid, self.max_valid = min_valid, max_valid
        self.initialised = False

    def update(self, r: float):
        """Returns the filtered height, or None if the reading was rejected."""
        if not (self.min_valid <= r <= self.max_valid) or not math.isfinite(r):
            return None
        if not self.initialised:
            self.accepted = self.filtered = r
            self.initialised = True
            return r
        if self.candidate is not None:
            self.cand_age += 1
            if self.cand_age > 2 * self.confirm_n:
                self.candidate, self.count = None, 0
        if abs(r - self.accepted) > self.jump:
            # a step: only believe it once confirm_n readings agree with each other
            if self.candidate is not None and abs(r - self.candidate) <= self.jump:
                self.count += 1
            else:
                self.candidate, self.count, self.cand_age = r, 1, 0
            if self.count < self.confirm_n:
                return None
            self.filtered = r                    # real floor change: jump straight to it
            self.candidate, self.count = None, 0
        self.accepted = r
        self.filtered = (1.0 - self.beta) * self.filtered + self.beta * r
        return self.filtered


@dataclass
class FusionParams:
    q_acc_xy: float = 1.5        # process accel noise (m/s^2, std)
    q_acc_z: float = 0.8
    q_yaw: float = 0.02          # yaw random walk (rad/sqrt(s)) - gyro bias etc.
    r_vo_pos: float = 0.03       # VO increment noise (m, std per update)
    r_vo_yaw: float = 0.01       # rad
    r_vel: float = 0.12          # flow velocity noise (m/s, std)
    r_height: float = 0.04       # m
    vo_max_jump: float = 0.5     # reject a single VO increment bigger than this (m)
    vo_max_cov: float = 999.0    # rtabmap publishes huge covariance when lost
    vo_vel_gate: float = 0.6     # reject VO if it disagrees with flow velocity by more (m/s)


@dataclass
class _VoRef:
    p: np.ndarray                 # last VO position (VO frame)
    yaw: float                    # last VO yaw (VO frame)
    est_p: np.ndarray             # our position estimate at that time
    est_yaw: float
    t: float


class FusionEKF:
    def __init__(self, p: FusionParams = FusionParams()):
        self.p = p
        self.s = np.zeros(7)
        self.P = np.diag([0.01, 0.01, 0.01, 0.1, 0.1, 0.1, 0.01])
        self.vo_ref = None
        self.alt = AltitudeFilter()
        self.t = None
        self.last_vo_t = -1e9
        self.last_vel_t = -1e9
        self.last_h_t = -1e9
        self.vo_lost_count = 0
        self.vo_rejects = 0
        self.flow_vw = None                       # last flow velocity in odom frame
        self.gyro_z = None                        # latest yaw rate, used by every prediction

    # --------------------------------------------------------------- core
    def predict(self, t: float, yaw_rate=None):
        if self.t is None:
            self.t = t
            return
        dt = t - self.t
        if dt <= 0.0:
            return
        dt = min(dt, 0.2)
        self.t = t
        F = np.eye(7)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        self.s = F @ self.s
        if yaw_rate is None:
            yaw_rate = self.gyro_z
        if yaw_rate is not None:
            self.s[6] = wrap(self.s[6] + yaw_rate * dt)
        q = np.zeros((7, 7))
        for i, qa in ((0, self.p.q_acc_xy), (1, self.p.q_acc_xy), (2, self.p.q_acc_z)):
            g = np.zeros(7)
            g[i] = 0.5 * dt * dt
            g[i + 3] = dt
            q += np.outer(g, g) * qa * qa
        q[6, 6] = self.p.q_yaw ** 2 * dt
        self.P = F @ self.P @ F.T + q

    def _update(self, H, z, R, angle_rows=()):
        y = z - H @ self.s
        for r in angle_rows:
            y[r] = wrap(y[r])
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.s = self.s + K @ y
        self.s[6] = wrap(self.s[6])
        I_KH = np.eye(7) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T          # Joseph form, stays symmetric PD

    # ------------------------------------------------------- measurements
    def update_vo(self, t: float, pos, yaw: float, cov_xx: float = 0.0, t_meas=None) -> bool:
        """VO pose in its own frame.  Uses only the increment since the last VO
        message, so VO resets / frame jumps do not move our estimate.
        t_meas (image timestamp) is used for the VO velocity; t (arrival) for prediction."""
        tm = t if t_meas is None else t_meas
        pos = np.asarray(pos, dtype=float)
        if cov_xx >= self.p.vo_max_cov or not np.all(np.isfinite(pos)):
            self.vo_ref = None                   # lost: next good message starts a new reference
            self.vo_lost_count += 1
            return False
        self.predict(t)
        if self.vo_ref is None:
            self.vo_ref = _VoRef(pos.copy(), yaw, self.s[:3].copy(), self.s[6], tm)
            self.last_vo_t = t
            return True
        ref = self.vo_ref
        d = pos - ref.p
        dt = tm - ref.t
        rot = ref.est_yaw - ref.yaw              # VO frame -> odom frame (horizontal)
        c, s = math.cos(rot), math.sin(rot)
        dw = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]])
        bad = np.linalg.norm(d) > self.p.vo_max_jump
        if not bad and dt > 0.01 and self.flow_vw is not None and t - self.last_vel_t < 0.25:
            v_vo = dw[:2] / dt
            bad = np.linalg.norm(v_vo - self.flow_vw[:2]) > self.p.vo_vel_gate
        if bad:
            self.vo_rejects += 1
            self.vo_ref = _VoRef(pos.copy(), yaw, self.s[:3].copy(), self.s[6], tm)
            return False
        # z: weak relative update (the rangefinder is the main height source)
        H = np.zeros((1, 7))
        H[0, 2] = 1.0
        self._update(H, np.array([ref.est_p[2] + dw[2]]), np.array([[(3 * self.p.r_vo_pos) ** 2]]))
        # velocity from the increment
        if dt > 0.01:
            Hv = np.zeros((2, 7))
            Hv[0, 3] = Hv[1, 4] = 1.0
            rv = max(0.05, self.p.r_vo_pos / dt)
            self._update(Hv, dw[:2] / dt, np.eye(2) * rv * rv)
        # VO is the odometry: apply its increment on top of our estimate at the previous
        # VO time (done last so the KF updates above cannot shift x/y/yaw through correlations)
        self.s[0] = ref.est_p[0] + dw[0]
        self.s[1] = ref.est_p[1] + dw[1]
        self.s[6] = wrap(ref.est_yaw + wrap(yaw - ref.yaw))
        for i in (0, 1, 6):
            self.P[i, :] = 0.0
            self.P[:, i] = 0.0
        self.P[0, 0] = self.P[1, 1] = self.p.r_vo_pos ** 2
        self.P[6, 6] = self.p.r_vo_yaw ** 2
        self.vo_ref = _VoRef(pos.copy(), yaw, self.s[:3].copy(), self.s[6], tm)
        self.last_vo_t = t
        return True

    def update_body_velocity(self, t: float, vb) -> None:
        """Body-frame (x fwd, y left, z up) velocity, e.g. PX4 flow-based estimate."""
        self.predict(t)
        c, s = math.cos(self.s[6]), math.sin(self.s[6])
        vw = np.array([c * vb[0] - s * vb[1], s * vb[0] + c * vb[1], vb[2]])
        self.flow_vw = vw
        H = np.zeros((3, 7))
        H[0, 3] = H[1, 4] = H[2, 5] = 1.0
        self._update(H, vw, np.eye(3) * self.p.r_vel ** 2)
        self.last_vel_t = t

    def update_range(self, t: float, r: float) -> bool:
        h = self.alt.update(r)
        if h is None:
            return False
        self.predict(t)
        H = np.zeros((1, 7))
        H[0, 2] = 1.0
        self._update(H, np.array([h]), np.array([[self.p.r_height ** 2]]))
        self.last_h_t = t
        return True

    # ------------------------------------------------------------ outputs
    @property
    def pos(self):
        return self.s[:3].copy()

    @property
    def vel(self):
        return self.s[3:6].copy()

    @property
    def yaw(self) -> float:
        return float(self.s[6])

    def health(self, t: float, vo_timeout: float = 0.5, vel_timeout: float = 0.5):
        vo_ok = t - self.last_vo_t < vo_timeout
        vel_ok = t - self.last_vel_t < vel_timeout
        return {"vo_ok": vo_ok, "vel_ok": vel_ok, "ok": vo_ok or vel_ok,
                "pos_std": float(math.sqrt(max(self.P[0, 0], self.P[1, 1])))}
