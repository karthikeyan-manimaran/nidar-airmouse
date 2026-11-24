import math

import numpy as np

from nidar_nav.fusion import AltitudeFilter, FusionEKF, FusionParams, wrap


def test_altitude_filter_rejects_spikes_but_accepts_real_step():
    f = AltitudeFilter(jump=0.5, confirm_n=35, beta=1.0)
    assert f.update(1.2) == 1.2
    assert f.update(0.3) is None            # spike (flew over a box) rejected
    assert f.update(1.21) is not None
    for _ in range(34):
        assert f.update(2.2) is None
    assert abs(f.update(2.2) - 2.2) < 1e-9  # 35th agreeing reading -> accepted
    assert f.update(float("nan")) is None
    assert f.update(-1) is None


def simulate(steps=600, dt=0.02, vo_scale=1.0, vo_yaw_offset=0.7, reset_at=None, vel=True, vo=True,
             range_spikes=False, seed=0):
    rng = np.random.default_rng(seed)
    ekf = FusionEKF()
    x = y = 0.0
    yaw = 0.0
    z = 1.2
    vo_off = np.array([5.0, -3.0, 0.4])      # VO frame is offset + rotated vs odom
    vo_yaw0 = vo_yaw_offset
    for k in range(steps):
        t = k * dt
        # truth: forward at 0.4 m/s while yawing 0.3 rad/s
        v_fwd, wz = 0.4, 0.3
        x += v_fwd * math.cos(yaw) * dt
        y += v_fwd * math.sin(yaw) * dt
        yaw = wrap(yaw + wz * dt)
        ekf.predict(t, yaw_rate=wz + rng.normal(0, 0.01))
        if vel and k % 2 == 0:
            ekf.update_body_velocity(t, (v_fwd + rng.normal(0, 0.05), rng.normal(0, 0.05), 0.0))
        if vo and k % 2 == 1:
            if reset_at is not None and k == reset_at:
                ekf.update_vo(t, (0, 0, 0), 0.0, cov_xx=9999.0)       # rtabmap "lost"
                vo_off = np.array([-2.0, 7.0, 0.0])                    # comes back in a new frame
                vo_yaw0 = -1.0
                continue
            c, s = math.cos(vo_yaw0), math.sin(vo_yaw0)
            px = vo_off[0] + vo_scale * (c * x - s * y) + rng.normal(0, 0.005)
            py = vo_off[1] + vo_scale * (s * x + c * y) + rng.normal(0, 0.005)
            ekf.update_vo(t, (px, py, vo_off[2] + z), wrap(yaw + vo_yaw0))
        if k % 5 == 0:
            r = z + rng.normal(0, 0.01)
            if range_spikes and k % 50 == 25:
                r = 0.2
            ekf.update_range(t, r)
    return ekf, np.array([x, y, z]), yaw


def test_vo_plus_flow_tracks_truth():
    ekf, truth, yaw = simulate()
    assert np.linalg.norm(ekf.pos[:2] - truth[:2]) < 0.10
    assert abs(wrap(ekf.yaw - yaw)) < 0.05
    assert abs(ekf.pos[2] - 1.2) < 0.05


def test_vo_frame_offset_and_reset_do_not_jump_estimate():
    ekf, truth, yaw = simulate(reset_at=301)
    assert ekf.vo_lost_count == 1
    assert np.linalg.norm(ekf.pos[:2] - truth[:2]) < 0.12


def test_flow_only_still_tracks_short_term():
    ekf, truth, _ = simulate(vo=False, steps=250)
    assert np.linalg.norm(ekf.pos[:2] - truth[:2]) < 0.25
    h = ekf.health(250 * 0.02)
    assert h["vel_ok"] and not h["vo_ok"] and h["ok"]


def test_vo_only():
    ekf, truth, _ = simulate(vel=False)
    assert np.linalg.norm(ekf.pos[:2] - truth[:2]) < 0.12


def test_range_spikes_rejected():
    ekf, _, _ = simulate(range_spikes=True)
    assert abs(ekf.pos[2] - 1.2) < 0.06


def test_vo_jump_rejected():
    ekf = FusionEKF()
    ekf.update_vo(0.0, (0, 0, 1), 0.0)
    ekf.update_vo(0.05, (0.01, 0, 1), 0.0)
    assert not ekf.update_vo(0.10, (3.0, 0, 1), 0.0)        # 3 m in 50 ms: impossible
    assert ekf.vo_rejects == 1
    assert abs(ekf.pos[0]) < 0.05


def test_altitude_filter_recovers_from_bad_initial_value():
    f = AltitudeFilter(jump=0.5, confirm_n=10, beta=1.0)
    f.update(0.2)                                   # bad first reading
    out = None
    for i in range(40):
        out = f.update(0.2 if i % 7 == 0 else 1.2)  # true 1.2 with recurring 0.2 spikes
    assert out is not None and abs(f.filtered - 1.2) < 0.01


def test_vo_disagreeing_with_flow_is_rejected():
    ekf = FusionEKF()
    t = 0.0
    for k in range(20):                             # hovering: flow says 0 velocity
        t = k * 0.05
        ekf.update_body_velocity(t, (0.0, 0.0, 0.0))
        ekf.update_vo(t, (0.0, 0.0, 1.0), 0.0)
    # VO suddenly claims 0.2 m in 50 ms (4 m/s) while flow says stationary
    ekf.update_body_velocity(t + 0.05, (0.0, 0.0, 0.0))
    assert not ekf.update_vo(t + 0.05, (0.2, 0.0, 1.0), 0.0)
    assert abs(ekf.pos[0]) < 0.02
