#!/usr/bin/env python3
"""Run watchdog for run_gazebo_sim.sh: ends a run that is going nowhere, so the next one can start.

    setsid sim/gazebo/run_gazebo_sim.sh & python3 sim/gazebo/watchdog.py --pid $!   (own process group)
    options: [--freeze 60] [--stuck 120] [--move 0.7]

Reads <newest out dir>/heartbeat.txt (written by record_video.py every 0.5 s simulated time:
"sim_t state x y z", true pose).  Ends the run (SIGINT -> the launcher's normal cleanup, so the video,
result.txt and the map comparison are still written) when
  * Gazebo froze:  the simulated time did not advance for --freeze s of wall time
                   (or no heartbeat at all --start s after the launch)
  * drone stuck:   in EXPLORE the true position stayed inside a --move m circle for --stuck s of
                   simulated time (hovering in place, or oscillating between two goals)
and writes the reason to <out>/watchdog.txt (+ prints "WATCHDOG: ...").
"""
import argparse
import glob
import math
import os
import signal
import sys
import time


def newest_out(root, after):
    ds = [d for d in glob.glob(os.path.join(root, "*/")) if os.path.getmtime(d) >= after - 5]
    return max(ds, key=os.path.getmtime) if ds else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
    ap.add_argument("--freeze", type=float, default=60.0)
    ap.add_argument("--start", type=float, default=300.0)
    ap.add_argument("--stuck", type=float, default=120.0)
    ap.add_argument("--move", type=float, default=0.7)
    A = ap.parse_args()
    t0 = time.time()
    out, hist = None, []                  # hist: (sim_t, x, y) while exploring
    last_sim, last_sim_wall = None, time.time()

    def end(why):
        msg = f"WATCHDOG: {why} - ending the run"
        print(msg, flush=True)
        if out:
            with open(os.path.join(out, "watchdog.txt"), "a") as f:
                f.write(msg + "\n")
        try:                              # like Ctrl-C in the launcher's terminal: the whole process group
            os.killpg(os.getpgid(A.pid), signal.SIGINT)
        except (ProcessLookupError, PermissionError):
            try:
                os.kill(A.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        sys.exit(0)

    while True:
        time.sleep(2.0)
        try:
            os.kill(A.pid, 0)
        except ProcessLookupError:
            return                        # the run ended by itself
        if out is None:
            out = newest_out(A.root, t0)
        hb = os.path.join(out, "heartbeat.txt") if out else None
        if not hb or not os.path.exists(hb):
            if time.time() - t0 > A.start:
                end(f"no heartbeat {A.start:.0f} s after the launch (Gazebo / recorder stuck at start)")
            continue
        try:
            sim_t, state, x, y, _ = open(hb).read().split()
            sim_t, x, y = float(sim_t), float(x), float(y)
        except (OSError, ValueError):
            continue
        if last_sim is None or sim_t > last_sim + 1e-3:
            last_sim, last_sim_wall = sim_t, time.time()
        elif time.time() - last_sim_wall > A.freeze:
            end(f"simulated time stuck at {sim_t:.1f} s for {A.freeze:.0f} s (Gazebo frozen)")
        if state != "EXPLORE":
            hist = []
            continue
        if not hist or hist[-1][0] < sim_t:
            hist.append((sim_t, x, y))
        hist = [h for h in hist if sim_t - h[0] <= A.stuck]
        if hist and sim_t - hist[0][0] >= A.stuck - 1.0:
            cx = sum(h[1] for h in hist) / len(hist)
            cy = sum(h[2] for h in hist) / len(hist)
            r = max(math.hypot(h[1] - cx, h[2] - cy) for h in hist)
            if r < A.move:
                end(f"drone stuck: stayed within {r:.2f} m of ({cx:.1f}, {cy:.1f}) for {A.stuck:.0f} s "
                    f"simulated time while exploring")


if __name__ == "__main__":
    main()
