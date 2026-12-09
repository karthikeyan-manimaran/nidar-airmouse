#!/usr/bin/env python3
"""Calibrate the Waveshare IMX219-83 stereo camera (run ON THE ORIN, no display needed).

Needs a printed chessboard: default 9 x 6 INNER corners (10 x 7 squares), 25 mm squares - measure
your print and pass --square.  Glue it flat on cardboard.

  1. stop everything that uses the cameras (explore.sh / stereo_camera_node)
  2. python3 ~/nidar/scripts/calibrate_stereo.py capture
       hold the board 0.4 - 1.5 m in front of the camera, both lenses must see it; move it slowly:
       left/right/up/down, near/far, tilted ~30 deg each way.  A pair is saved automatically when the
       board is found in both images and has moved since the last pair (30 pairs, ~2 minutes).
       Live preview (scp it or open in VS Code): /dev/shm/stereo_preview.jpg
  3. python3 ~/nidar/scripts/calibrate_stereo.py calibrate
       -> ~/nidar/config/imx219_stereo.yaml  (stereo_camera_node loads it)
       good result: baseline 58-62 mm, RMS < 0.5 px; check /dev/shm/stereo_rectified.jpg: the same
       feature must lie on the same green line in both halves.

  Options: --left 0 --right 1 (sensor ids)  --flip 0  --cols 9 --rows 6 --square 0.025
           --pairs 30  --dir ~/nidar/calib_pairs  --out ~/nidar/config/imx219_stereo.yaml
The image size must match stereo_camera_node (default 640x480).  If it says LEFT/RIGHT are swapped:
run again with --left 1 --right 0 and use left_id:=1 right_id:=0 for the node.
"""
import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src", "nidar_nav"))         # run from the source tree too
from nidar_nav.stereo_depth import StereoRectifier, calibrate, check_calib, find_board, gst_pipeline  # noqa: E402


def open_cams(a):
    caps = []
    for sid in (a.left, a.right):
        cap = cv2.VideoCapture(gst_pipeline(sid, 1640, 1232, 30, a.width, a.height, a.flip), cv2.CAP_GSTREAMER)
        if not cap.isOpened():
            sys.exit(f"camera sensor-id={sid} did not open (cable? jetson-io dual IMX219? another process?)")
        caps.append(cap)
    return caps


def capture(a):
    os.makedirs(a.dir, exist_ok=True)
    for f in glob.glob(os.path.join(a.dir, "*.png")):
        os.remove(f)
    cl, cr = open_cams(a)
    n, last_t, last_c, t_prev = 0, 0.0, None, 0.0
    print(f"capturing {a.pairs} pairs into {a.dir} - move the board slowly (Ctrl+C to stop)")
    try:
        while n < a.pairs:
            okl, l = cl.read()
            okr, r = cr.read()
            if not (okl and okr):
                continue
            now = time.monotonic()
            pl = find_board(l, a.cols, a.rows)
            pr = find_board(r, a.cols, a.rows) if pl is not None else None
            if now - t_prev > 1.0:                                   # preview 1/s
                t_prev = now
                vl, vr = l.copy(), r.copy()
                if pl is not None:
                    cv2.drawChessboardCorners(vl, (a.cols, a.rows), pl, True)
                if pr is not None:
                    cv2.drawChessboardCorners(vr, (a.cols, a.rows), pr, True)
                pv = np.hstack([vl, vr])
                cv2.putText(pv, f"pairs {n}/{a.pairs}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                cv2.imwrite("/dev/shm/stereo_preview.jpg", pv)
            if pl is None or pr is None:
                continue
            c = pl.reshape(-1, 2)
            moved = last_c is None or float(np.abs(c - last_c).mean()) > 25.0
            if moved and now - last_t > 1.0:
                cv2.imwrite(os.path.join(a.dir, f"left_{n:03d}.png"), l)
                cv2.imwrite(os.path.join(a.dir, f"right_{n:03d}.png"), r)
                n, last_t, last_c = n + 1, now, c
                print(f"  pair {n}/{a.pairs}")
    except KeyboardInterrupt:
        pass
    print(f"{n} pairs saved.  Next: python3 {sys.argv[0]} calibrate")


def do_calibrate(a):
    ls = sorted(glob.glob(os.path.join(a.dir, "left_*.png")))
    pairs = [(cv2.imread(f), cv2.imread(f.replace("left_", "right_"))) for f in ls]
    pairs = [(l, r) for l, r in pairs if l is not None and r is not None]
    print(f"{len(pairs)} pairs from {a.dir}")
    c = calibrate(pairs, a.cols, a.rows, a.square)
    print(f"image {c.size[0]}x{c.size[1]}  fx L {c.K1[0, 0]:.1f} R {c.K2[0, 0]:.1f} px  "
          f"baseline {c.baseline * 1000:.1f} mm  stereo RMS {c.rms:.3f} px")
    probs = check_calib(c)
    for p in probs:
        print("PROBLEM:", p)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    c.save(a.out)
    print(f"saved {a.out}" + ("" if not probs else "  (fix the problems above and calibrate again)"))
    st = StereoRectifier(c, c.size)
    l, r = st.rectify(*pairs[len(pairs) // 2])
    v = np.hstack([l, r])
    for y in range(20, v.shape[0], 40):
        cv2.line(v, (0, y), (v.shape[1], y), (0, 200, 0), 1)
    cv2.imwrite("/dev/shm/stereo_rectified.jpg", v)
    print("rectified example: /dev/shm/stereo_rectified.jpg (features on the same green line in both halves)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["capture", "calibrate"])
    ap.add_argument("--left", type=int, default=0)
    ap.add_argument("--right", type=int, default=1)
    ap.add_argument("--flip", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--cols", type=int, default=9)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--square", type=float, default=0.025)
    ap.add_argument("--pairs", type=int, default=30)
    ap.add_argument("--dir", default=os.path.expanduser("~/nidar/calib_pairs"))
    ap.add_argument("--out", default=os.path.expanduser("~/nidar/config/imx219_stereo.yaml"))
    a = ap.parse_args()
    capture(a) if a.mode == "capture" else do_calibrate(a)


if __name__ == "__main__":
    main()
