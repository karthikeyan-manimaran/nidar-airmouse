#!/usr/bin/env python3
"""Compare the drone's final SLAM map with the arena it flew in (ground truth from make_world.py).

    python3 sim/gazebo/compare_map.py <out dir>        (needs <out>/slam_map.npz + truth.json)

The recorder calls compare() at the end of every run.  Lines printed (and returned):
  RESULT map coverage   - % of the arena's free floor the map shows as free; rooms mapped / entered
  RESULT map accuracy   - occupied map cells vs the true walls: median / 95 % distance, % 'ghost' cells
                          (> 0.15 m from any wall = mis-registered scans or phantom obstacles)
and <out>/map_compare.png: true walls grey, mapped free floor green, unmapped free floor blue,
ghost cells red, true track yellow.
"""
import json
import math
import os
import sys

import cv2
import numpy as np

RES = 0.05          # m per comparison cell


def raster(rects, size, res=RES):
    n = int(math.ceil(size / res))
    g = np.zeros((n, n), bool)
    for x0, y0, x1, y1 in rects:
        c0, c1 = max(0, int(math.floor(x0 / res))), min(n, int(math.ceil(x1 / res)))
        r0, r1 = max(0, int(math.floor(y0 / res))), min(n, int(math.ceil(y1 / res)))
        g[r0:r1, c0:c1] = True
    return g


def map_in_world(grid, info, start, size, res=RES):
    """OccupancyGrid (int8 HxW, info dict) in the map frame (= world axes, origin at take-off)
    -> world raster: -1 unknown, 0 free, 100 occupied (nearest sample)."""
    n = int(math.ceil(size / res))
    xs = (np.arange(n) + 0.5) * res - start[0]
    ys = (np.arange(n) + 0.5) * res - start[1]
    X, Y = np.meshgrid(xs, ys)
    c = np.floor((X - info["ox"]) / info["res"]).astype(int)
    r = np.floor((Y - info["oy"]) / info["res"]).astype(int)
    ok = (c >= 0) & (c < info["w"]) & (r >= 0) & (r < info["h"])
    out = np.full((n, n), -1, np.int16)
    out[ok] = grid[r[ok], c[ok]]
    w = np.full((n, n), -1, np.int8)
    w[(out >= 0) & (out < 50)] = 0
    w[out >= 65] = 100
    return w


def compare(out_dir, truth=None, track=None):
    truth = truth or json.load(open(os.path.join(out_dir, "truth.json")))
    z = np.load(os.path.join(out_dir, "slam_map.npz"))
    info = {k: float(z[k]) for k in ("res", "ox", "oy")}
    info["h"], info["w"] = z["grid"].shape
    size, start = truth["size"], truth["start"]
    nwall = truth["n_walls"]
    walls = raster(truth["walls"][:nwall], size)
    clutter = raster(truth["walls"][nwall:], size) if len(truth["walls"]) > nwall else np.zeros_like(walls)
    m = map_in_world(z["grid"], info, start, size)

    # free floor, 0.15 m away from walls (SLAM draws walls a few cm thick; that is not 'unmapped')
    dist_wall = cv2.distanceTransform((~walls).astype(np.uint8), cv2.DIST_L2, 5) * RES
    floor = (~walls) & (~clutter) & (dist_wall > 0.15)
    mapped = floor & (m == 0)
    cov = mapped.sum() / max(floor.sum(), 1)

    rooms_mapped, rooms_entered = 0, 0
    tr = np.asarray(track) if track is not None and len(track) else np.zeros((0, 2))
    for rm in truth["rooms"]:
        sub = (slice(int(rm["y0"] / RES), int(rm["y1"] / RES)), slice(int(rm["x0"] / RES), int(rm["x1"] / RES)))
        f = floor[sub]
        if f.sum() and (mapped[sub].sum() / f.sum()) >= 0.6:
            rooms_mapped += 1
        if len(tr) and np.any((tr[:, 0] > rm["x0"] + 0.2) & (tr[:, 0] < rm["x1"] - 0.2)
                              & (tr[:, 1] > rm["y0"] + 0.2) & (tr[:, 1] < rm["y1"] - 0.2)):
            rooms_entered += 1

    occ = m == 100
    d_occ = dist_wall[occ]
    ghost = float((d_occ > 0.15).mean()) if d_occ.size else 0.0
    lines = [f"RESULT map coverage: {cov * 100:.0f} % of the free floor mapped; rooms mapped {rooms_mapped}/"
             f"{len(truth['rooms'])}, entered {rooms_entered}/{len(truth['rooms'])}",
             f"RESULT map accuracy: wall cells vs true walls median {np.median(d_occ) * 100 if d_occ.size else 0:.1f} cm,"
             f" 95% {np.percentile(d_occ, 95) * 100 if d_occ.size else 0:.1f} cm, ghost cells (> 15 cm off) "
             f"{ghost * 100:.1f} %"]

    img = np.full(walls.shape + (3,), 40, np.uint8)
    img[floor & (m != 0)] = (160, 60, 0)          # unmapped free floor: blue (BGR)
    img[mapped] = (60, 160, 60)                     # mapped free floor: green
    img[walls] = (170, 170, 170)
    img[clutter] = (40, 90, 140)
    img[occ & (dist_wall > 0.15)] = (0, 0, 255)     # ghost: red
    img[occ & (dist_wall <= 0.15) & ~walls] = (230, 230, 230)
    for x, y in tr[::5]:
        c, r = int(x / RES), int(y / RES)
        if 0 <= r < img.shape[0] and 0 <= c < img.shape[1]:
            img[r, c] = (0, 230, 255)
    img = cv2.flip(img, 0)                          # north up
    img = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(os.path.join(out_dir, "map_compare.png"), img)
    return lines


if __name__ == "__main__":
    d = sys.argv[1]
    track = None
    if os.path.exists(os.path.join(d, "truth_track.npy")):
        track = np.load(os.path.join(d, "truth_track.npy"))
    for ln in compare(d, track=track):
        print(ln)
