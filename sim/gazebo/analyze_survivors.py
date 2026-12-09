#!/usr/bin/env python3
"""Where do the survivor position errors come from?  (Gazebo runs; needs survivor_obs.csv + truth_pose.csv)

    python3 sim/gazebo/analyze_survivors.py <out dir>

For every localised observation: the true camera heading at the image time (truth_pose.csv,
interpolated) vs the heading the stack used, the nearest mannequin and the position error, split by
range cue (floor / head-size / depth) and lidar refinement.  Map frame = world - start (see record_video).
"""
import json
import math
import os
import sys

import numpy as np


def main(d):
    T = json.load(open(os.path.join(d, "truth.json")))
    sx, sy = T["start"]
    obs = np.genfromtxt(os.path.join(d, "survivor_obs.csv"), delimiter=",", names=True, dtype=None, encoding=None)
    tp = np.genfromtxt(os.path.join(d, "truth_pose.csv"), delimiter=",", names=True)
    if obs.size == 0:
        print("no observations")
        return
    obs = np.atleast_1d(obs)
    man = np.array([(s["x"], s["y"]) for s in T["survivors"]])
    yaw_t = np.unwrap(np.radians(tp["yaw_deg"]))
    rows = []
    for o in obs:
        t = o["t_img"]
        ty = math.degrees(np.interp(t, tp["t"], yaw_t))
        dyaw = (o["cam_yaw_deg"] - ty + 180) % 360 - 180
        cx, cy = np.interp(t, tp["t"], tp["x"]), np.interp(t, tp["t"], tp["y"])
        ex, ey = o["cam_x"] + sx - cx, o["cam_y"] + sy - cy             # camera position error (m)
        px, py = o["px"] + sx, o["py"] + sy
        dm = np.hypot(man[:, 0] - px, man[:, 1] - py)
        k = int(dm.argmin())
        # true range / bearing to that mannequin from the TRUE camera position
        tr = math.hypot(man[k, 0] - cx, man[k, 1] - cy)
        rows.append((o["cue"], int(o["lidar"]), o["range"], tr, dm[k], dyaw, math.hypot(ex, ey), k + 1))
    print(f"{len(rows)} observations")
    for cue in sorted(set(r[0] for r in rows)):
        for li in (0, 1):
            R = [r for r in rows if r[0] == cue and r[1] == li]
            if not R:
                continue
            e = np.array([r[4] for r in R])
            rr = np.array([r[2] - r[3] for r in R])
            print(f"  {cue:10s} lidar={li}: n={len(R):4d}  pos err median {np.median(e):.2f} m, 90% "
                  f"{np.percentile(e, 90):.2f} m | range err (est - true) median {np.median(rr):+.2f} m")
    hd = np.array([r[5] for r in rows])
    ce = np.array([r[6] for r in rows])
    print(f"  heading used vs true: median {np.median(np.abs(hd)):.1f} deg, 90% {np.percentile(np.abs(hd), 90):.1f} deg")
    print(f"  camera position used vs true: median {np.median(ce):.2f} m, 90% {np.percentile(ce, 90):.2f} m")
    near = np.array([r[3] for r in rows])
    e = np.array([r[4] for r in rows])
    for lo, hi in ((0, 1.5), (1.5, 2.5), (2.5, 4), (4, 9)):
        m = (near >= lo) & (near < hi)
        if m.any():
            print(f"  true range {lo}-{hi} m: n={m.sum():4d}  pos err median {np.median(e[m]):.2f} m")


if __name__ == "__main__":
    main(sys.argv[1])
