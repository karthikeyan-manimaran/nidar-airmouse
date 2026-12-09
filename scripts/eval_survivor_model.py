#!/usr/bin/env python3
"""Check the survivor detector on YOUR mannequins before the competition (laptop or Orin).

Takes photos or a video (best: recorded from the drone at 1 m height, camera tilted 30 deg, walking it
through rooms with the mannequins sitting / lying, partly hidden behind walls) and applies exactly the
flight rule (survivor_tracker.group_parts: whole_body / head / torso / limb with per-class minimums,
parts of one person combined).  Prints, per frame, the best candidate evidence and which parts were seen,
plus the share of frames that would count; writes annotated frames.

  scripts/eval_survivor_model.py ~/mannequin_pics                     # folder of images (positives)
  scripts/eval_survivor_model.py walk.mp4 --every 3                   # every 3rd video frame
  scripts/eval_survivor_model.py ~/mannequin_pics --neg ~/empty_rooms # + false alarms on empty scenes
  options: --model models/NIDAR_survivor_FINAL_stageB.pt (or .engine)  --imgsz 640  --out /tmp/eval

Not applied here (needs the camera pose): the in-flight metric size check, which removes e.g. tiny far-away
'bodies' (a 40 px 'whole_body' in an empty office photo counts here, not in flight).
A survivor in flight needs >= 3 counted frames (min_hits) at about the same place; with ~10 detector
frames/s even 30 % counted frames confirm a mannequin in well under a second of view.
"""
import argparse
import glob
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "nidar_nav"))
from nidar_nav.survivor_tracker import DEFAULT_CLASS_MIN, PartBox, group_parts  # noqa: E402

IMG = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def frames(src, every):
    if os.path.isdir(src):
        for f in sorted(glob.glob(os.path.join(src, "*"))):
            if f.lower().endswith(IMG):
                im = cv2.imread(f)
                if im is not None:
                    yield os.path.basename(f), im
        return
    cap = cv2.VideoCapture(src)
    k = 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        if k % every == 0:
            yield f"frame{k:06d}", im
        k += 1


def run(model, src, args, out_dir, tag):
    n = hit = 0
    for name, im in frames(src, args.every):
        r = model.predict(im, imgsz=args.imgsz, conf=0.25, device=args.device, verbose=False)[0]
        boxes = [PartBox(model.names[int(c)], float(s), *map(float, xy))
                 for c, s, xy in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]
        cands = group_parts(boxes, limb_only=args.limb_only)
        best = cands[0] if cands else None
        counted = best is not None and best.score >= args.min_score
        n += 1
        hit += counted
        what = f"{best.score:.2f} {'+'.join(sorted(best.parts))}" if best else "-"
        print(f"{tag} {name:28s} {'COUNT' if counted else '     '}  {what}")
        if out_dir:
            a = r.plot(line_width=2, font_size=10)
            cv2.putText(a, f"{tag} {'COUNT' if counted else 'no'} {what}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0) if counted else (0, 0, 255), 2)
            cv2.imwrite(os.path.join(out_dir, f"{tag}_{os.path.splitext(name)[0]}.jpg"), a)
    return n, hit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="folder of images or a video file WITH mannequins")
    ap.add_argument("--neg", help="folder / video WITHOUT people (empty rooms, chairs, coats) -> false alarms")
    ap.add_argument("--model", default=os.path.expanduser("~/nidar/models/NIDAR_survivor_FINAL_stageB.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="")
    ap.add_argument("--every", type=int, default=1, help="video: use every N-th frame")
    ap.add_argument("--min-score", type=float, default=0.5, help="candidate evidence per frame (nidar.yaml min_score)")
    ap.add_argument("--limb-only", type=float, default=0.8)
    ap.add_argument("--out", default="", help="write annotated frames here")
    args = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(args.model)
    if args.out:
        os.makedirs(args.out, exist_ok=True)
    print(f"rule: per-class minimum {DEFAULT_CLASS_MIN}, limb-only x{args.limb_only}, "
          f"frame counts when evidence >= {args.min_score}")
    n, hit = run(model, args.src, args, args.out, "POS")
    print(f"\nmannequin frames counted: {hit}/{n} ({100.0 * hit / max(n, 1):.0f} %)")
    if args.neg:
        m, fa = run(model, args.neg, args, args.out, "NEG")
        print(f"false-alarm frames:       {fa}/{m} ({100.0 * fa / max(m, 1):.0f} %)")


if __name__ == "__main__":
    main()
