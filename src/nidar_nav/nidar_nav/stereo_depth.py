"""Waveshare IMX219-83 stereo camera: calibration, rectification, depth (pure OpenCV, no ROS).

The board is two IMX219 8 MP sensors, 60 mm baseline, 2.6 mm lens, FOV 83 (D) / 73 (H) / 50 (V) deg
(datasheet), ICM20948 IMU.  It computes NO depth itself: the Orin does it here.  The two sensors are
NOT hardware-synchronised -> depth is only trusted when the two frames are close in time and the drone
is not turning fast (the explore node looks at survivors while hovering, which is exactly that case).

Pipeline (stereo_camera_node):
  left/right raw  --remap (calibration)-->  rectified pair  --SGBM at depth_scale-->  disparity
  depth [m] = fx * baseline / disparity   (fx of the rectified LEFT camera at that scale)
The LEFT rectified image is the "colour" image (YOLO), the depth is aligned to it pixel for pixel,
so survivor_localizer works unchanged (same topics as the RealSense driver).

Calibration (scripts/calibrate_stereo.py): chessboard pairs -> per-camera intrinsics ->
cv2.stereoCalibrate -> cv2.stereoRectify -> YAML (OpenCV FileStorage).
"""
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

# Datasheet numbers (used only without a calibration file)
BASELINE_M = 0.060
FOCAL_MM = 2.6
PIXEL_UM = 1.12          # IMX219 pixel pitch; 3280 px wide at full resolution
FULL_W = 3280


def gst_pipeline(sensor_id: int, cw: int, ch: int, fps: int, w: int, h: int, flip: int) -> str:
    """Jetson CSI capture (Argus ISP) -> BGR appsink, newest frame only."""
    return (f"nvarguscamerasrc sensor-id={sensor_id} ! "
            f"video/x-raw(memory:NVMM),width={cw},height={ch},framerate={fps}/1,format=NV12 ! "
            f"nvvidconv flip-method={flip} ! video/x-raw,width={w},height={h},format=BGRx ! "
            f"videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false")


def nominal_K(width: int, height: int) -> np.ndarray:
    """Pinhole K from the datasheet for a full-FOV (binned / scaled) image of width x height."""
    f = FOCAL_MM / (PIXEL_UM * 1e-3) * width / FULL_W
    return np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1]], np.float64)


@dataclass
class StereoCalib:
    size: Tuple[int, int]     # (w, h) the calibration was made at
    K1: np.ndarray
    D1: np.ndarray
    K2: np.ndarray
    D2: np.ndarray
    R: np.ndarray
    T: np.ndarray
    rms: float = 0.0

    @property
    def baseline(self) -> float:
        return float(np.linalg.norm(self.T))

    def save(self, path: str):
        fs = cv2.FileStorage(path, cv2.FILE_STORAGE_WRITE)
        fs.write("image_width", int(self.size[0]))
        fs.write("image_height", int(self.size[1]))
        for k in ("K1", "D1", "K2", "D2", "R", "T"):
            fs.write(k, getattr(self, k))
        fs.write("rms", float(self.rms))
        fs.release()

    @staticmethod
    def load(path: str) -> "StereoCalib":
        fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
        if not fs.isOpened():
            raise FileNotFoundError(path)
        size = (int(fs.getNode("image_width").real()), int(fs.getNode("image_height").real()))
        m = {k: fs.getNode(k).mat() for k in ("K1", "D1", "K2", "D2", "R", "T")}
        rms = fs.getNode("rms").real()
        fs.release()
        if any(v is None for v in m.values()):
            raise ValueError(f"{path}: incomplete stereo calibration")
        return StereoCalib(size=size, rms=rms, **m)


class StereoRectifier:
    """Rectification maps + SGBM depth for one output size."""

    def __init__(self, calib: StereoCalib, out_size: Tuple[int, int], depth_scale: float = 0.5,
                 num_disp: int = 48, block: int = 5, min_depth: float = 0.4, max_depth: float = 5.0):
        w, h = out_size
        sx, sy = w / calib.size[0], h / calib.size[1]
        S = np.diag([sx, sy, 1.0])
        K1, K2 = S @ calib.K1, S @ calib.K2
        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K1, calib.D1, K2, calib.D2, (w, h), calib.R, calib.T,
                                                    flags=cv2.CALIB_ZERO_DISPARITY, alpha=-1)
        # alpha=-1: keep the focal length (FOV ~70 deg, what explore_node's coverage assumes); alpha=0
        # would crop to valid pixels and zoom in (~62 deg) - only black slivers at the corners instead
        self.map1 = cv2.initUndistortRectifyMap(K1, calib.D1, R1, P1, (w, h), cv2.CV_16SC2)
        self.map2 = cv2.initUndistortRectifyMap(K2, calib.D2, R2, P2, (w, h), cv2.CV_16SC2)
        self.P1 = P1
        self.K = P1[:3, :3].copy()                    # rectified left = the published colour camera
        self.size = (w, h)
        self.baseline = calib.baseline
        self.scale = depth_scale
        self.min_depth, self.max_depth = min_depth, max_depth
        nd = max(16, int(math.ceil(num_disp / 16.0)) * 16)
        self.sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=block,
                                          P1=8 * block * block, P2=32 * block * block, disp12MaxDiff=1,
                                          uniquenessRatio=10, speckleWindowSize=60, speckleRange=2,
                                          preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self.fx_small = self.K[0, 0] * depth_scale

    def rectify(self, left: np.ndarray, right: np.ndarray):
        l = cv2.remap(left, self.map1[0], self.map1[1], cv2.INTER_LINEAR)
        r = cv2.remap(right, self.map2[0], self.map2[1], cv2.INTER_LINEAR)
        return l, r

    def depth(self, left_rect: np.ndarray, right_rect: np.ndarray) -> np.ndarray:
        """float32 depth in metres at the OUTPUT size (aligned to the rectified left image),
        0 where unknown."""
        return disparity_to_depth(self.disparity(left_rect, right_rect), self.fx_small, self.baseline,
                                  self.size, self.min_depth, self.max_depth)

    def disparity(self, left_rect, right_rect) -> np.ndarray:
        gl = left_rect if left_rect.ndim == 2 else cv2.cvtColor(left_rect, cv2.COLOR_BGR2GRAY)
        gr = right_rect if right_rect.ndim == 2 else cv2.cvtColor(right_rect, cv2.COLOR_BGR2GRAY)
        if self.scale != 1.0:
            gl = cv2.resize(gl, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
            gr = cv2.resize(gr, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        return self.sgbm.compute(gl, gr).astype(np.float32) / 16.0


def disparity_to_depth(disp: np.ndarray, fx: float, baseline: float, out_size, dmin=0.4, dmax=5.0) -> np.ndarray:
    with np.errstate(divide="ignore"):
        z = np.where(disp > 0.5, fx * baseline / np.maximum(disp, 1e-6), 0.0).astype(np.float32)
    z[(z < dmin) | (z > dmax)] = 0.0
    if (z.shape[1], z.shape[0]) != tuple(out_size):
        z = cv2.resize(z, tuple(out_size), interpolation=cv2.INTER_NEAREST)
    return z


# ------------------------------------------------------------------ calibration
def board_points(cols: int, rows: int, square: float) -> np.ndarray:
    obj = np.zeros((rows * cols, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    return obj


def find_board(img: np.ndarray, cols: int, rows: int) -> Optional[np.ndarray]:
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    ok, c = cv2.findChessboardCorners(g, (cols, rows), flags)
    if not ok:
        return None
    return cv2.cornerSubPix(g, c, (5, 5), (-1, -1),
                            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3))


def calibrate(pairs: List[Tuple[np.ndarray, np.ndarray]], cols: int, rows: int, square: float) -> StereoCalib:
    """pairs: [(left_img, right_img)] with the chessboard visible in both.  cols/rows: INNER corners."""
    obj = board_points(cols, rows, square)
    O, L, R = [], [], []
    size = None
    for l, r in pairs:
        cl, cr = find_board(l, cols, rows), find_board(r, cols, rows)
        if cl is None or cr is None:
            continue
        O.append(obj)
        L.append(cl)
        R.append(cr)
        size = (l.shape[1], l.shape[0])
    if len(O) < 8:
        raise ValueError(f"only {len(O)} usable pairs (need >= 8, better 20+)")
    _, K1, D1, _, _ = cv2.calibrateCamera(O, L, size, None, None)
    _, K2, D2, _, _ = cv2.calibrateCamera(O, R, size, None, None)
    rms, K1, D1, K2, D2, Rm, T, _, _ = cv2.stereoCalibrate(
        O, L, R, K1, D1, K2, D2, size, flags=cv2.CALIB_FIX_INTRINSIC,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6))
    return StereoCalib(size=size, K1=K1, D1=D1, K2=K2, D2=D2, R=Rm, T=T, rms=float(rms))


def check_calib(c: StereoCalib) -> List[str]:
    """Plausibility of a calibration of the IMX219-83 -> list of problems (empty = fine)."""
    out = []
    if not 0.045 < c.baseline < 0.075:
        out.append(f"baseline {c.baseline * 1000:.0f} mm (board: 60 mm) - wrong square size or a bad board view set")
    if float(c.T.ravel()[0]) > 0:
        out.append("T.x > 0: LEFT and RIGHT are swapped - set swap_lr:=true (or swap the sensor ids)")
    if c.rms > 1.0:
        out.append(f"stereo RMS {c.rms:.2f} px (want < 0.5) - more / better spread board views")
    return out
