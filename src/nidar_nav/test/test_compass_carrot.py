import math

import numpy as np

from nidar_nav.fusion import FusionEKF, wrap
from nidar_nav.lidar_compass import LidarCompass, dominant_axis, level_scan
from nidar_nav.setpoint import Carrot


def room_scan(yaw, x=0.3, y=-0.2, w=3.0, h=2.0, clutter=0, seed=0, n=360):
    """Ray-cast an axis-aligned w x h room from (x,y) at heading yaw. Body-frame points in scan order."""
    rng = np.random.default_rng(seed)
    pts = []
    for a in np.linspace(-math.pi, math.pi, n, endpoint=False):
        dx, dy = math.cos(a + yaw), math.sin(a + yaw)
        ts = []
        if abs(dx) > 1e-9:
            ts += [(w / 2 - x) / dx, (-w / 2 - x) / dx]
        if abs(dy) > 1e-9:
            ts += [(h / 2 - y) / dy, (-h / 2 - y) / dy]
        t = min(t for t in ts if t > 0) + rng.normal(0, 0.01)
        pts.append((t * math.cos(a), t * math.sin(a)))
    pts = np.array(pts)
    if clutter:   # a diagonal obstacle (e.g. debris) the compass must not be fooled by
        k = np.linspace(0, 0.8, clutter)
        pts[:clutter] = np.c_[0.8 + k * 0.7, 0.2 + k * 0.7]
    return pts


def test_dominant_axis_recovers_heading_mod_90():
    for yaw_deg in (-40, -12, 0, 7, 33, 95, 170):
        theta, strength, n = dominant_axis(room_scan(math.radians(yaw_deg)))
        # body sees walls at -yaw (mod 90)
        err = wrap(4 * (theta + math.radians(yaw_deg))) / 4
        assert abs(math.degrees(err)) < 1.5, (yaw_deg, math.degrees(theta))
        assert strength > 0.7 and n > 100


def test_dominant_axis_robust_to_some_clutter():
    theta, strength, _ = dominant_axis(room_scan(math.radians(20), clutter=40))
    assert abs(math.degrees(wrap(4 * (theta + math.radians(20))) / 4)) < 3.0


def test_compass_learns_axis_then_measures_and_gates():
    c = LidarCompass(learn_n=5)
    for _ in range(5):
        th, st, _ = dominant_axis(room_scan(math.radians(10)))
        assert c.measure(th, st, math.radians(10)) is None          # learning
    th, st, _ = dominant_axis(room_scan(math.radians(14)))
    y = c.measure(th, st, math.radians(12))                          # estimate off by 2 deg
    assert y is not None and abs(math.degrees(wrap(y - math.radians(14)))) < 1.0
    # 90 deg branch resolved by the estimate
    th, st, _ = dominant_axis(room_scan(math.radians(104)))
    y = c.measure(th, st, math.radians(101))
    assert abs(math.degrees(wrap(y - math.radians(104)))) < 1.0
    # estimate 30 deg off -> gated out (do not snap to the wrong wall)
    assert c.measure(th, st, math.radians(134)) is None


def test_level_scan_removes_tilt_stretch():
    ang = np.linspace(-math.pi, math.pi, 720, endpoint=False)
    # wall 2 m ahead seen with 10 deg pitch: ranges along the tilted plane are 2/cos(10)
    pitch = math.radians(10)
    r = np.full(ang.shape, np.inf)
    front = np.abs(ang) < math.radians(20)
    r[front] = 2.0 / (np.cos(ang[front]) * math.cos(pitch))
    out = level_scan(r, ang, 0.0, pitch)
    i0 = np.argmin(np.abs(ang))
    assert abs(out[i0] - 2.0) < 0.01
    # floor hits are removed when height is known: 1.2 m height, 30 deg pitch -> beam hits floor at 2.4 m
    r2 = np.full(ang.shape, np.inf)
    r2[i0] = 2.4
    assert not np.isfinite(level_scan(r2, ang, 0.0, math.radians(30), height=1.2)[i0])


def test_carrot_holds_position_during_spin_and_tracks_motion():
    c = Carrot(leash=0.3)
    c.reset(1.0, 2.0, 0.0)
    for _ in range(100):                                      # 5 s spin at 0.8 rad/s, drone drifting
        sx, sy, syaw = c.step(0.05, 0.0, 0.0, 0.8, 1.05, 2.03, c.yaw)
    assert (sx, sy) == (1.0, 2.0)                              # position target fixed during spin
    assert abs(wrap(syaw - wrap(0.8 * 5.0))) < 1e-6
    for _ in range(20):                                       # move +x at 0.4 m/s, drone following
        sx, sy, _ = c.step(0.05, 0.4, 0.0, 0.0, sx - 0.05, 2.0, syaw)
    assert sx > 1.3
    c.reset(0, 0, 0)
    for _ in range(100):                                      # blocked: drone stuck at 0, carrot leashed
        sx, sy, _ = c.step(0.05, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert abs(sx - 0.3) < 1e-9


def _yaw_sim(compass: bool, seconds=120.0, seed=1, vo_drift_dps=0.05):
    rng = np.random.default_rng(seed)
    ekf = FusionEKF()
    comp = LidarCompass(learn_n=5)
    dt, yaw, bias = 0.02, 0.2, math.radians(1.0)            # 1 deg/s gyro bias (a bad gyro)
    ekf.s[6] = yaw              # odom heading is arbitrary; start aligned so the error below is pure DRIFT
    vo_yaw = 0.0
    errs = []
    for k in range(int(seconds / dt)):
        t = k * dt
        wz = 0.4 * math.sin(0.3 * t)
        yaw = wrap(yaw + wz * dt)
        ekf.predict(t, yaw_rate=wz + bias + rng.normal(0, 0.005))
        if k % 2 == 0:
            vo_yaw += wz * dt * 2 * 1.01 + math.radians(vo_drift_dps) * dt * 2   # VO: 1 % yaw scale + drift
            ekf.update_vo(t, (0.0, 0.0, 1.2), vo_yaw)
        if compass and k % 5 == 0:
            th, st, _ = dominant_axis(room_scan(yaw, seed=k))
            ym = comp.measure(th, st, ekf.yaw)
            if ym is not None:
                ekf.update_yaw_absolute(t, ym)
        errs.append(abs(wrap(ekf.yaw - yaw)))
    return ekf, errs


def test_vo_calibrates_gyro_bias():
    # 1 deg/s gyro bias, realistic VO (3 deg/min drift): bias learnt, yaw error stays small without compass
    ekf, errs = _yaw_sim(compass=False)
    # this scenario turns continuously (often > 0.25 rad/s, where bias learning is paused so
    # VO yaw-scale error can't corrupt it), so the bias is only partly learnt and yaw still
    # drifts without the compass - but far less than the raw biased gyro (120 deg in 2 min)
    assert abs(math.degrees(ekf.gyro_bias) - 1.0) < 0.3
    assert math.degrees(errs[-1]) < 40.0


def test_compass_bounds_yaw_drift():
    ekf, errs = _yaw_sim(compass=True)
    assert math.degrees(max(errs[len(errs) // 4:])) < 1.5      # bounded, no drift
    assert ekf.compass_updates > 100
    # even with a broken VO (1 deg/s yaw drift) the compass keeps yaw bounded
    ekf, errs = _yaw_sim(compass=True, vo_drift_dps=1.0)
    assert math.degrees(max(errs[len(errs) // 4:])) < 4.0


def test_x500_footprint_self_filter():
    import math
    import numpy as np
    from nidar_nav.footprint import Footprint, filter_scan
    fp = Footprint()
    assert abs(fp.radius - 0.377) < 1e-6                       # X500 V2 + 10" props
    # prop disc of the rear-right motor (-135 deg) is "the drone"; a wall 0.6 m away is not
    mx, my = 0.25 * math.cos(math.radians(-135)), 0.25 * math.sin(math.radians(-135))
    assert fp.contains(mx, my) and fp.contains(mx + 0.1, my)
    assert not fp.contains(0.6, 0.0) and not fp.contains(0.0, 0.45)
    # between two arms (0 deg) at 0.30 m there is no drone: must NOT be filtered
    assert not fp.contains(0.30, 0.0)
    ang = np.radians([-150.0, -135.0, 0.0, 90.0])
    r, n = filter_scan([0.32, 0.30, 0.30, 2.0], ang, fp)
    assert n == 2 and np.isinf(r[0]) and np.isinf(r[1]) and r[2] == 0.30 and r[3] == 2.0


def test_obstacle_bridge_frd_bins():
    """Lidar mounted backwards (yaw pi): a wall 1 m in FRONT of the drone must land in PX4 bin 0,
    an obstacle 2 m to the drone's RIGHT in bin 18 (90 deg clockwise), no return -> max+0.01."""
    import math
    import numpy as np
    from nidar_nav.obstacle_bins import scan_to_frd_bins
    # laser frame: drone front = laser 180 deg (mounted backwards); drone right = body -90 deg FLU = laser 90 deg
    ang = np.radians([180.0, 90.0, 0.0])
    r = [1.0, 2.0, float("inf")]
    bins = scan_to_frd_bins(r, ang, math.pi, 0.2, 12.0)
    assert abs(bins[0] - 1.0) < 1e-9          # nose
    assert abs(bins[18] - 2.0) < 1e-9         # right, 90 deg clockwise
    assert abs(bins[36] - 12.01) < 1e-9       # tail: laser 0 deg had no return
    assert np.sum(bins < 12.0) == 2
