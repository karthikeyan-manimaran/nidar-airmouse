"""Lidar scan-to-map matching + flow-drift filter (lidar / camera / SLAM fusion)."""
import math

import numpy as np

from nidar_nav.drift_filter import DriftFilter, rot, wrap
from nidar_nav.scan_match import LikelihoodField, match_scan

RES = 0.05


def rooms_grid():
    """10 x 6 m: corridor y 2..3 with doors into rooms above and below (like the 15 x 15 arena)."""
    H, W = int(6 / RES), int(10 / RES)
    occ = np.zeros((H, W), bool)
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    for y in (2.0, 3.0):
        r = int(y / RES)
        occ[r, :] = True
        for x0 in np.arange(0.5, 10, 2.0):                       # 1 m doors every 2 m
            occ[r, int(x0 / RES):int((x0 + 1.0) / RES)] = False
    for x in np.arange(2.0, 10, 2.0):                            # room walls
        c = int(x / RES)
        occ[:int(2.0 / RES), c] = True
        occ[int(3.0 / RES):, c] = True
    return occ


def corridor_grid():
    """Featureless 12 m corridor: only the two side walls."""
    H, W = int(3 / RES), int(16 / RES)
    occ = np.zeros((H, W), bool)
    occ[int(1.0 / RES), :] = occ[int(2.0 / RES), :] = True
    return occ


def raycast(occ, pose, n=360, rmax=8.0, noise=0.005, rng=None):
    x, y, th = pose
    ang = np.linspace(-math.pi, math.pi, n, endpoint=False)
    d = np.arange(0.05, rmax, 0.01)
    X = x + np.cos(ang + th)[:, None] * d
    Y = y + np.sin(ang + th)[:, None] * d
    iy = np.clip((Y / RES).astype(int), 0, occ.shape[0] - 1)
    ix = np.clip((X / RES).astype(int), 0, occ.shape[1] - 1)
    hit = occ[iy, ix]
    anyh = hit.any(1)
    r = d[hit.argmax(1)]
    if rng is not None:
        r = r + rng.normal(0, noise, r.size)
    return np.stack([r * np.cos(ang), r * np.sin(ang)], 1)[anyh]


def test_scan_match_recovers_pose_from_a_wrong_guess():
    occ = rooms_grid()
    f = LikelihoodField(occ, RES, 0.0, 0.0)
    rng = np.random.default_rng(1)
    for true in ((3.1, 2.5, 0.3), (6.4, 2.45, -1.2), (5.0, 1.0, 2.0)):
        pts = raycast(occ, true, rng=rng)
        guess = (true[0] + 0.15, true[1] - 0.10, true[2] + 0.08)
        m = match_scan(f, pts, guess)
        assert m.ok, m.why
        assert math.hypot(m.pose[0] - true[0], m.pose[1] - true[1]) < 0.03, (m.pose, true)
        assert abs(wrap(m.pose[2] - true[2])) < math.radians(1.0)


def test_scan_match_knows_a_featureless_corridor_is_uncertain_along_it():
    occ = corridor_grid()
    f = LikelihoodField(occ, RES, 0.0, 0.0)
    pts = raycast(occ, (8.0, 1.5, 0.0), rmax=6.0)
    m = match_scan(f, pts, (8.0, 1.52, 0.01))
    sx, sy = math.sqrt(m.cov[0, 0]), math.sqrt(m.cov[1, 1])
    assert sy < 0.01 and sx > 10 * sy, (sx, sy)      # across: sharp, along: no information


def test_scan_match_rejects_a_scan_that_does_not_fit():
    occ = rooms_grid()
    f = LikelihoodField(occ, RES, 0.0, 0.0)
    pts = raycast(corridor_grid(), (8.0, 1.5, 0.0))   # a scan from a different place
    m = match_scan(f, pts, (3.0, 2.5, 0.0))
    assert not m.ok


def _fly(n_steps, lidar=True, vo=True, seed=0, dt=0.1):
    """Drone flying the corridor back and forth.  PX4's odom: 5 % flow scale error, 0.03 m/s bias,
    0.3 deg/s heading drift.  Returns max error of the corrected position after the first 5 s."""
    occ = rooms_grid()
    f = LikelihoodField(occ, RES, 0.0, 0.0)
    rng = np.random.default_rng(seed)
    flt = DriftFilter()
    true = np.array([1.0, 2.5])
    th = 0.0
    odom = true.copy()
    psi = 0.0                                          # heading error of the odom frame
    errs, raw = [], []
    flt.update_slam(0.0, (0.0, 0.0, 0.0))
    for k in range(n_steps):
        t = (k + 1) * dt
        v_true = np.array([0.5 if (k // 150) % 2 == 0 else -0.5, 0.0])
        th = 0.6 * math.sin(0.3 * t)                     # the drone keeps turning (camera gaze)
        true = true + v_true * dt
        psi += math.radians(0.3) * dt
        v_odom = rot(psi) @ (1.05 * v_true + np.array([0.03, -0.02]))
        odom = odom + v_odom * dt
        oyaw = th + psi
        if lidar:
            pts = raycast(occ, (true[0], true[1], th), rng=rng)
            guess = flt.predicted_map_pose((odom[0], odom[1], oyaw))
            m = match_scan(f, pts, guess)
            if m.ok:
                flt.update_map_pose(t, (odom[0], odom[1], oyaw), m.pose, m.cov)
        if vo:
            vb = rot(-th) @ v_true + rng.normal(0, 0.03, 2)
            flt.update_velocity(t, v_odom, oyaw, vb)
        flt.predict(t)
        est = flt.predicted_map_pose((odom[0], odom[1], oyaw))
        if t > 5.0:
            errs.append(math.hypot(est[0] - true[0], est[1] - true[1]))
            raw.append(math.hypot(odom[0] - true[0], odom[1] - true[1]))
    return max(errs), max(raw), flt


def test_lidar_matching_removes_flow_drift():
    err, raw, flt = _fly(600)
    assert raw > 0.5, raw                              # the flow alone drifts a lot ...
    assert err < 0.05, err                             # ... the fused estimate stays within 5 cm
    assert flt.n_lidar > 400


def test_visual_odometry_alone_slows_the_drift_down():
    err_vo, raw, _ = _fly(400, lidar=False, vo=True)
    assert err_vo < 0.5 * raw, (err_vo, raw)


def test_a_bad_lidar_fix_is_gated_out():
    flt = DriftFilter()
    flt.init((0.0, 0.0, 0.0), 0.0)
    cov = np.diag([0.02 ** 2, 0.02 ** 2, 0.01 ** 2])
    for k in range(20):
        assert flt.update_map_pose(0.1 * (k + 1), (1.0, 1.0, 0.0), (1.0, 1.0, 0.0), cov)
    assert not flt.update_map_pose(2.1, (1.0, 1.0, 0.0), (1.8, 1.0, 0.0), cov)   # 0.8 m jump: rejected
    assert abs(flt.T[0]) < 0.01


# ------------------------------------------------------------------ stereo visual odometry
def _texture(seed, n=1500):
    import cv2
    rng = np.random.default_rng(seed)
    t = rng.random((n, n)).astype(np.float32)
    t = cv2.GaussianBlur(t, (0, 0), 1.5)
    t = cv2.normalize(t, None, 0, 255, cv2.NORM_MINMAX)
    return t


TEX = {}


def render(C, yaw, K, size, pitch, tex_res=0.01):
    """Rectified view of a textured corridor (floor z=0, walls y=+-1.2, end wall x=8) from camera
    centre C (world, z up), drone heading yaw, camera tilted `pitch` down."""
    import cv2
    from nidar_nav.stereo_vo import cam_to_body
    if not TEX:
        TEX.update(floor=_texture(1), wall=_texture(2), end=_texture(3))
    W, H = size
    u, v = np.meshgrid(np.arange(W) + 0.0, np.arange(H) + 0.0)
    d_o = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    c, s = math.cos(yaw), math.sin(yaw)
    Rwb = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    D = d_o @ (Rwb @ cam_to_body(pitch)).T
    best = np.full(u.shape, np.inf)
    img = np.zeros(u.shape, np.float32)
    planes = (("floor", 2, 0.0, (0, 1)), ("wall", 1, 1.2, (0, 2)), ("wall", 1, -1.2, (0, 2)), ("end", 0, 8.0, (1, 2)))
    for name, ax, val, (i, j) in planes:
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = (val - C[ax]) / D[..., ax]
        hit = np.isfinite(lam) & (lam > 0.05) & (lam < best)
        P = C[None, None, :] + D * lam[..., None]
        mx = ((P[..., i] + 7.0) / tex_res).astype(np.float32)
        my = ((P[..., j] + 7.0) / tex_res).astype(np.float32)
        samp = cv2.remap(TEX[name], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        img = np.where(hit, samp, img)
        best = np.where(hit, lam, best)
    return img.astype(np.uint8)


def _pair(pos, yaw, K, size, pitch, B):
    c, s = math.cos(yaw), math.sin(yaw)
    right = pos + np.array([s * B, -c * B, 0.0])          # right camera: B to the drone's right
    return render(pos, yaw, K, size, pitch), render(right, yaw, K, size, pitch)


def test_stereo_vo_measures_the_true_body_velocity():
    from nidar_nav.stereo_vo import StereoVO
    size, pitch, B = (320, 240), math.radians(30), 0.06
    f = 160 / math.tan(math.radians(35))
    K = np.array([[f, 0, 160.0], [0, f, 120.0], [0, 0, 1.0]])
    vo = StereoVO(K, B, pitch)
    dt = 0.1
    for yaw, v_world in ((0.0, (0.4, 0.1)), (0.6, (0.2, -0.3)), (-0.3, (0.0, 0.0))):
        p0 = np.array([1.0, 0.1, 1.2])
        vo.prev = None
        vo.step(*_pair(p0, yaw, K, size, pitch, B), 0.0)
        p1 = p0 + np.array([v_world[0], v_world[1], 0.0]) * dt
        r = vo.step(*_pair(p1, yaw, K, size, pitch, B), dt)
        assert r is not None
        c, s = math.cos(yaw), math.sin(yaw)
        vb = np.array([c * v_world[0] + s * v_world[1], -s * v_world[0] + c * v_world[1]])
        assert np.abs(r.v_body[:2] - vb).max() < 0.04, (r.v_body, vb, r.inliers)
        assert abs(r.v_body[2]) < 0.04
