"""Lidar scan -> PX4 OBSTACLE_DISTANCE sectors (pure numpy, no ROS)."""
import numpy as np

N_BINS = 72
BIN_DEG = 5.0


def scan_to_frd_bins(ranges, angles, lidar_yaw, rmin, rmax, n_bins=N_BINS):
    """Nearest return per 5-deg sector, sectors clockwise from the nose (FRD). No return -> rmax + 0.01."""
    r = np.asarray(ranges, dtype=np.float64)
    a = np.asarray(angles, dtype=np.float64) + lidar_yaw           # body FLU, CCW
    ok = np.isfinite(r) & (r >= rmin) & (r <= rmax)
    out = np.full(n_bins, rmax + 0.01)
    if ok.any():
        frd_deg = (-np.degrees(a[ok])) % 360.0
        b = np.round(frd_deg / (360.0 / n_bins)).astype(int) % n_bins
        np.minimum.at(out, b, r[ok])
    return out
