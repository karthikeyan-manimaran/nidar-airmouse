"""sim/arena.py: 15 x 15 m with 2 x 2 m rooms -> 42 rooms, all reachable through 1 m doors / corridors."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "sim"))
from arena import make_arena, plan_rows  # noqa: E402


def test_room_count_15m():
    k, m, seq = plan_rows(15.0, 2.0, 1.0)
    assert (k, m) == (3, 6)
    assert abs(sum(b - a for _, a, b in seq) - 15.0) < 1e-9
    occ, rooms, start, info = make_arena(15.0, seed=0, res=0.02)
    assert info["n_rooms"] == 42 and info["cols"] == 7 and info["grid_only"] == 49
    assert len({r.label for r in rooms}) == 42


def test_every_room_reachable_by_the_x500():
    res = 0.02
    occ, rooms, start, info = make_arena(15.0, wall=0.02, seed=1, res=res)
    clear = cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, 5) * res - res / 2
    ok = (clear >= 0.42).astype(np.uint8)                      # drone centre needs 0.42 m to any wall
    n, lab = cv2.connectedComponents(ok, connectivity=8)
    home = lab[int(start[1] / res), int(start[0] / res)]
    assert home > 0
    for r in rooms:
        cx, cy = r.centre
        assert lab[int(cy / res), int(cx / res)] == home, r.label
    # corridors are 1.0 m clear: the centre line of every corridor keeps >= 0.48 m
    for kind, y0, y1 in info["rows_seq"]:
        if kind == "corr":
            row = int((y0 + y1) / 2 / res)
            xs = slice(int(1.5 / res), int(14.5 / res))
            assert clear[row, xs].min() >= 0.47


def test_other_sizes_fit():
    for size in (10.0, 12.0, 15.0):
        occ, rooms, start, info = make_arena(size, res=0.05)
        assert info["n_rooms"] == info["rows"] * info["cols"] > 0
        assert info["spine"] >= 1.0
