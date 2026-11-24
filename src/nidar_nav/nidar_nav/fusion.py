"""Companion-side state estimator (pure numpy, no ROS).

Fuses, in the odom frame:
  * visual odometry from the D455 (rtabmap RGB-D odometry)  - relative pose increments
  * optical-flow body velocity from PX4 (flow sensor is on the Pixhawk CAN bus)
  * gyro yaw rate (Pixhawk IMU), with its BIAS estimated online
  * ABSOLUTE yaw from the lidar compass (maze walls are axis-aligned) -> no yaw drift
  * height from the downward rangefinder, through the outlier-rejecting
    low-pass filter used by nickrehm/AutoQuad (odometry.py)

State: [x, y, z, vx, vy, vz, yaw, gyro_bias]   (odom frame, z up, yaw CCW from +x)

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
    q_yaw: float = 0.01          # yaw random walk beyond the gyro model (rad/sqrt(s))
    q_bias: float = 0.0005       # gyro bias random walk (rad/s/sqrt(s))
    r_vo_pos: float = 0.03       # VO increment noise (m, std per update)
    r_vo_yaw: float = 0.01       # rad
    r_vel: float = 0.12          # flow velocity noise (m/s, std)
    r_height: float = 0.04       # m
    r_compass: float = 0.035     # lidar-compass yaw noise (rad, ~2 deg)
    vo_max_jump: float = 0.5     # reject a single VO increment bigger than this (m)
    vo_max_cov: float = 999.0    # rtabmap publishes huge covariance when lost
    vo_vel_gate: float = 0.6     # reject VO if it disagrees with flow velocity by more (m/s)
    bias_max_rate: float = 0.25  # rad/s: learn gyro bias from VO only while turning slowly
                                 # (in fast turns VO yaw-scale error would look like bias)


@dataclass
class _VoRef:
    p: np.ndarray                 # last VO position (VO frame)
    yaw: float                    # last VO yaw (VO frame)
    est_p: np.ndarray             # our position estimate at that time
    est_yaw: float
    t: float
    gyro_int: float = 0.0         # integrated raw gyro at that time
    t_arr: float = 0.0            # arrival time (prediction clock)


N = 8
IX, IY, IZ, IVX, IVY, IVZ, IYAW, IBIAS = range(N)


class FusionEKF:
    def __init__(self, p: FusionParams = FusionParams()):
        self.p = p
        self.s = np.zeros(N)
        self.P = np.diag([0.01, 0.01, 0.01, 0.1, 0.1, 0.1, 0.01, 0.02 ** 2])
        self.vo_ref = None
        self.alt = AltitudeFilter()
        self.t = None
        self.last_vo_t = -1e9
        self.last_vel_t = -1e9
        self.last_h_t = -1e9
        self.last_compass_t = -1e9
        self.vo_lost_count = 0
        self.vo_rejects = 0
        self.compass_updates = 0
        self.flow_vw = None                       # last flow velocity in odom frame
        self.gyro_z = None                        # latest raw yaw rate, used by every prediction
        self.gyro_int = 0.0                       # integral of the raw gyro (for VO bias calibration)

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
        if yaw_rate is None:
            yaw_rate = self.gyro_z
        else:
            self.gyro_z = yaw_rate
        F = np.eye(N)
        F[IX, IVX] = F[IY, IVY] = F[IZ, IVZ] = dt
        self.s[:3] += self.s[3:6] * dt
        if yaw_rate is not None:
            self.gyro_int += yaw_rate * dt
            self.s[IYAW] = wrap(self.s[IYAW] + (yaw_rate - self.s[IBIAS]) * dt)
            F[IYAW, IBIAS] = -dt
        q = np.zeros((N, N))
        for i, qa in ((IX, self.p.q_acc_xy), (IY, self.p.q_acc_xy), (IZ, self.p.q_acc_z)):
            g = np.zeros(N)
            g[i] = 0.5 * dt * dt
            g[i + 3] = dt
            q += np.outer(g, g) * qa * qa
        q[IYAW, IYAW] = self.p.q_yaw ** 2 * dt
        q[IBIAS, IBIAS] = self.p.q_bias ** 2 * dt
        self.P = F @ self.P @ F.T + q

    def _update(self, H, z, R, angle_rows=()):
        y = z - H @ self.s
        for r in angle_rows:
            y[r] = wrap(y[r])
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.s = self.s + K @ y
        self.s[IYAW] = wrap(self.s[IYAW])
        I_KH = np.eye(N) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T          # Joseph form, stays symmetric PD

    def _shift_vo_ref(self, yaw_before: float, pos_before):
        """Absolute corrections (compass) must survive the next relative VO update."""
        if self.vo_ref is not None:
            self.vo_ref.est_yaw = wrap(self.vo_ref.est_yaw + wrap(self.s[IYAW] - yaw_before))
            self.vo_ref.est_p = self.vo_ref.est_p + (self.s[:3] - pos_before)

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
            self.vo_ref = _VoRef(pos.copy(), yaw, self.s[:3].copy(), self.s[IYAW], tm, self.gyro_int, t)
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
            bad = np.linalg.norm(dw[:2] / dt - self.flow_vw[:2]) > self.p.vo_vel_gate
        if bad:
            self.vo_rejects += 1
            self.vo_ref = _VoRef(pos.copy(), yaw, self.s[:3].copy(), self.s[IYAW], tm, self.gyro_int, t)
            return False
        # yaw: VO's yaw CHANGE vs the integrated gyro over the same interval measures the
        # gyro bias.  VO yaw is never used as an absolute heading (it drifts); absolute
        # heading comes from the lidar compass, the gyro carries it in between.
        dta = t - ref.t_arr
        dg = self.gyro_int - ref.gyro_int
        if self.gyro_z is not None and dta > 0.01 and abs(dg / dta) < self.p.bias_max_rate:
            Hb = np.zeros((1, N))
            Hb[0, IBIAS] = 1.0
            rb = math.sqrt(2.0) * self.p.r_vo_yaw / dta
            self._update(Hb, np.array([(dg - wrap(yaw - ref.yaw)) / dta]), np.array([[rb * rb]]))
        elif self.gyro_z is None:
            # no gyro at all: fall back to VO yaw increments
            self.s[IYAW] = wrap(ref.est_yaw + wrap(yaw - ref.yaw))
        # z: weak relative update (the rangefinder is the main height source)
        H = np.zeros((1, N))
        H[0, IZ] = 1.0
        self._update(H, np.array([ref.est_p[2] + dw[2]]), np.array([[(3 * self.p.r_vo_pos) ** 2]]))
        if dt > 0.01:
            Hv = np.zeros((2, N))
            Hv[0, IVX] = Hv[1, IVY] = 1.0
            rv = max(0.05, self.p.r_vo_pos / dt)
            self._update(Hv, dw[:2] / dt, np.eye(2) * rv * rv)
        # position: VO is the odometry - apply its increment last (dead reckoning on increments)
        self.s[IX] = ref.est_p[0] + dw[0]
        self.s[IY] = ref.est_p[1] + dw[1]
        for i in (IX, IY):
            self.P[i, :] = 0.0
            self.P[:, i] = 0.0
            self.P[i, i] = self.p.r_vo_pos ** 2
        self.vo_ref = _VoRef(pos.copy(), yaw, self.s[:3].copy(), self.s[IYAW], tm, self.gyro_int, t)
        self.last_vo_t = t
        return True

    def update_body_velocity(self, t: float, vb) -> None:
        """Body-frame (x fwd, y left, z up) velocity, e.g. PX4 flow-based estimate."""
        self.predict(t)
        c, s = math.cos(self.s[IYAW]), math.sin(self.s[IYAW])
        vw = np.array([c * vb[0] - s * vb[1], s * vb[0] + c * vb[1], vb[2]])
        self.flow_vw = vw
        H = np.zeros((3, N))
        H[0, IVX] = H[1, IVY] = H[2, IVZ] = 1.0
        self._update(H, vw, np.eye(3) * self.p.r_vel ** 2)
        self.last_vel_t = t

    def update_yaw_absolute(self, t: float, yaw_meas: float, r=None) -> None:
        """Absolute yaw (lidar compass): bounds yaw drift and calibrates the gyro bias."""
        self.predict(t)
        yb, pb = self.s[IYAW], self.s[:3].copy()
        H = np.zeros((1, N))
        H[0, IYAW] = 1.0
        rr = self.p.r_compass if r is None else r
        self._update(H, np.array([yaw_meas]), np.array([[rr * rr]]), angle_rows=(0,))
        self._shift_vo_ref(yb, pb)
        self.last_compass_t = t
        self.compass_updates += 1

    def update_range(self, t: float, r: float) -> bool:
        h = self.alt.update(r)
        if h is None:
            return False
        self.predict(t)
        H = np.zeros((1, N))
        H[0, IZ] = 1.0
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
        return float(self.s[IYAW])

    @property
    def gyro_bias(self) -> float:
        return float(self.s[IBIAS])

    def health(self, t: float, vo_timeout: float = 0.5, vel_timeout: float = 0.5):
        vo_ok = t - self.last_vo_t < vo_timeout
        vel_ok = t - self.last_vel_t < vel_timeout
        return {"vo_ok": vo_ok, "vel_ok": vel_ok, "ok": vo_ok or vel_ok,
                "compass_ok": t - self.last_compass_t < 2.0,
                "gyro_bias_dps": round(math.degrees(self.gyro_bias), 3),
                "yaw_std_deg": round(math.degrees(math.sqrt(max(self.P[IYAW, IYAW], 0.0))), 2),
                "pos_std": float(math.sqrt(max(self.P[0, 0], self.P[1, 1])))}
