"""IMX219-83 stereo: calibration recovers the 60 mm baseline; SGBM depth = fx * B / disparity."""
import math

import cv2
import numpy as np
import pytest

from nidar_nav.stereo_depth import (BASELINE_M, StereoCalib, StereoRectifier, calibrate, check_calib,
                                    nominal_K)

W, H = 640, 480


def _rodrigues(rx, ry, rz):
    return cv2.Rodrigues(np.array([rx, ry, rz], np.float64))[0]


def _board_texture(cols, rows, sq_px=40, margin=40):
    """(cols+1) x (rows+1) squares -> cols x rows inner corners, white margin."""
    img = np.full(((rows + 1) * sq_px + 2 * margin, (cols + 1) * sq_px + 2 * margin), 255, np.uint8)
    for j in range(rows + 1):
        for i in range(cols + 1):
            if (i + j) % 2 == 0:
                y, x = margin + j * sq_px, margin + i * sq_px
                img[y:y + sq_px, x:x + sq_px] = 0
    return img, sq_px, margin


def _render(tex, sq_px, margin, square_m, K, R, t):
    """Project the board plane (z=0, origin at the first inner corner) into a camera with pose (R, t)."""
    s = square_m / sq_px
    # texture px -> board metres (inner-corner origin) -> camera
    A = np.array([[s, 0, -(margin + sq_px) * s], [0, s, -(margin + sq_px) * s], [0, 0, 1]])
    Hm = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ A
    out = cv2.warpPerspective(tex, Hm, (W, H), flags=cv2.INTER_LINEAR, borderValue=200)
    return cv2.GaussianBlur(out, (3, 3), 0)


def test_calibration_recovers_baseline_and_focal_length():
    cols, rows, sq = 9, 6, 0.025
    tex, sq_px, margin = _board_texture(cols, rows)
    K = nominal_K(W, H)
    rng = np.random.default_rng(1)
    pairs = []
    for _ in range(18):
        R = _rodrigues(rng.uniform(-0.35, 0.35), rng.uniform(-0.35, 0.35), rng.uniform(-0.2, 0.2))
        t = np.array([rng.uniform(-0.15, 0.0), rng.uniform(-0.1, 0.0), rng.uniform(0.45, 0.8)])
        left = _render(tex, sq_px, margin, sq, K, R, t)
        right = _render(tex, sq_px, margin, sq, K, R, t - np.array([BASELINE_M, 0, 0]))   # right cam at +B
        pairs.append((left, right))
    c = calibrate(pairs, cols, rows, sq)
    assert abs(c.baseline - BASELINE_M) < 0.002
    assert abs(c.K1[0, 0] - K[0, 0]) / K[0, 0] < 0.02
    assert c.T.ravel()[0] < 0                     # left camera first
    assert check_calib(c) == []


def test_calibration_file_round_trip(tmp_path):
    K = nominal_K(W, H)
    c = StereoCalib(size=(W, H), K1=K, D1=np.zeros((1, 5)), K2=K, D2=np.zeros((1, 5)), R=np.eye(3),
                    T=np.array([[-0.06], [0.0], [0.0]]), rms=0.3)
    p = str(tmp_path / "imx219.yaml")
    c.save(p)
    c2 = StereoCalib.load(p)
    assert c2.size == (W, H) and abs(c2.baseline - 0.06) < 1e-9 and np.allclose(c2.K1, K)


def test_swapped_cameras_are_reported():
    K = nominal_K(W, H)
    c = StereoCalib(size=(W, H), K1=K, D1=np.zeros((1, 5)), K2=K, D2=np.zeros((1, 5)), R=np.eye(3),
                    T=np.array([[0.06], [0.0], [0.0]]), rms=0.3)
    assert any("swapped" in p for p in check_calib(c))


@pytest.mark.parametrize("z_true", [1.0, 2.0, 3.0])
def test_sgbm_depth_of_a_textured_plane(z_true):
    K = nominal_K(W, H)
    c = StereoCalib(size=(W, H), K1=K, D1=np.zeros((1, 5)), K2=K, D2=np.zeros((1, 5)), R=np.eye(3),
                    T=np.array([[-BASELINE_M], [0.0], [0.0]]))
    st = StereoRectifier(c, (W, H), depth_scale=0.5, num_disp=48)
    fx = st.K[0, 0]
    d = fx * BASELINE_M / z_true                  # disparity at full scale (px)
    rng = np.random.default_rng(0)
    tex = cv2.resize(rng.integers(0, 255, (H // 4, W // 4 + 60), dtype=np.uint8), (W + 240, H),
                     interpolation=cv2.INTER_NEAREST)
    tex = cv2.GaussianBlur(tex, (3, 3), 0)
    M = np.float32([[1, 0, -120], [0, 1, 0]])
    left = cv2.warpAffine(tex, M, (W, H))
    right = cv2.warpAffine(tex, np.float32([[1, 0, -120 - d], [0, 1, 0]]), (W, H))   # x_r = x_l - d
    z = st.depth(left, right)
    assert z.shape == (H, W)
    v = z[H // 4:3 * H // 4, W // 4:3 * W // 4]
    v = v[v > 0]
    assert v.size > 0.5 * (H // 2) * (W // 2)
    assert abs(float(np.median(v)) - z_true) < 0.08 * z_true
