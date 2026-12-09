"""NIDAR-style arena generator: square arena of 2 m x 2 m rooms reached through 1 m corridors.

    python3 sim/arena.py                  # 15 x 15 m: room count + layout picture (arena_15m.png)
    python3 sim/arena.py --size 12 --wall 0.05

Layout (for any size): a 1 m ENTRY / SPINE corridor along the left wall (take-off pad at its bottom),
then rows of rooms.  Every room must open onto a corridor, so a corridor serves at most the two room rows
on either side of it: rows = room | corridor | room room | corridor | room room | ... | corridor | room.
The generator picks the number of corridors k and room rows m (m <= 2k) that fit the most rooms:
    15 m:  k = 3 corridors, m = 6 rows: 2+1+2+2+1+2+2+1+2 = 15 m;  columns: (15 - 1) / 2 = 7
           -> 6 x 7 = 42 rooms (a bare 7 x 7 = 49 grid would leave no way to reach most rooms).
Each room has one 1 m door at a random place in its corridor wall.  Walls are `wall` m thick (1 cm =
the worst case for the lidar / SLAM) and drawn INSIDE the room footprint, so corridors stay 1.0 m clear.
"""
import argparse
import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class Room:
    label: str                 # e.g. "R12" (row-major from the bottom left)
    row: int
    col: int
    x0: float
    y0: float
    x1: float
    y1: float
    door_side: str             # "N" or "S" (towards its corridor)
    door: Tuple[float, float]  # door opening x0..x1

    @property
    def centre(self):
        return (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2


def plan_rows(size: float, room: float, corridor: float):
    """-> (k corridors, m rows, y-sequence [(kind, y0, y1)]) maximising the number of room rows."""
    best = None
    for k in range(1, int(size / corridor) + 1):
        m = min(2 * k, int(math.floor((size - k * corridor) / room + 1e-9)))
        if m < 1:
            continue
        # a corridor with only one room row next to it wastes space: prefer the fewest corridors for m
        if best is None or m > best[1] or (m == best[1] and k < best[0]):
            best = (k, m)
    k, m = best
    # sequence: room rows paired around corridors; leftover space widens the corridors
    extra = size - k * corridor - m * room
    cw = corridor + extra / k
    seq, y, rows_left = [], 0.0, m
    # first row against the bottom wall, then (corridor, room, room)*, last row against the top wall
    seq.append(("room", y, y + room)); y += room; rows_left -= 1
    for i in range(k):
        seq.append(("corr", y, y + cw)); y += cw
        n = 2 if (rows_left >= 2 and i < k - 1) else rows_left if i == k - 1 else 1
        n = min(n, rows_left)
        for _ in range(n):
            seq.append(("room", y, y + room)); y += room; rows_left -= 1
    return k, m, seq


def make_arena(size=15.0, room=2.0, corridor=1.0, wall=0.01, door=1.0, seed=0, res=0.01):
    """-> occ (bool, row = y, `res` m cells), rooms, start (x, y), info dict."""
    rng = np.random.default_rng(seed)
    k, m, seq = plan_rows(size, room, corridor)
    spine = size - math.floor((size - corridor) / room + 1e-9) * room      # >= corridor
    cols = int(round((size - spine) / room))
    n = int(round(size / res))
    occ = np.zeros((n, n), bool)
    W = max(1, int(round(wall / res)))

    def c(v):
        return int(round(v / res))

    def hline(y, xa, xb, inside_up):            # wall along y, thickness drawn into the room side
        r0 = c(y) if inside_up else c(y) - W
        occ[max(0, r0):max(0, r0) + W, c(xa):c(xb)] = True

    def vline(x, ya, yb, inside_right):
        c0 = c(x) if inside_right else c(x) - W
        occ[c(ya):c(yb), max(0, c0):max(0, c0) + W] = True

    occ[:W, :] = occ[-W:, :] = occ[:, :W] = occ[:, -W:] = True          # outer walls
    rooms: List[Room] = []
    row = 0
    for i, (kind, y0, y1) in enumerate(seq):
        if kind != "room":
            continue
        below = seq[i - 1][0] if i > 0 else "wall"
        above = seq[i + 1][0] if i + 1 < len(seq) else "wall"
        side = "S" if below == "corr" else "N"                          # the door goes to the corridor
        vline(spine, y0, y1, True)                                       # wall between spine and rooms
        for j in range(cols):
            x0, x1 = spine + j * room, spine + (j + 1) * room
            if j > 0:
                vline(x0, y0, y1, True)                                  # between neighbouring rooms
            off = rng.uniform(0.0, room - door)
            d = (x0 + off, x0 + off + door)
            # corridor-side wall with the door gap; the other side: back-to-back wall or outer wall
            for yy, is_door_side, up in ((y0, side == "S", True), (y1, side == "N", False)):
                if is_door_side:
                    hline(yy, x0, d[0], up)
                    hline(yy, d[1], x1, up)
                elif (yy == y1 and above == "room") or (yy == y0 and below == "room"):
                    hline(yy, x0, x1, up)                                # back-to-back rooms
            rooms.append(Room(label=f"R{len(rooms) + 1}", row=row, col=j, x0=x0, y0=y0, x1=x1, y1=y1,
                              door_side=side, door=d))
        row += 1
    info = dict(size=size, room=room, corridor=corridor, wall=wall, spine=spine, cols=cols, rows=m,
                corridors=k, n_rooms=len(rooms), grid_only=int(size // room) ** 2,
                rows_seq=[(kd, round(a, 2), round(b, 2)) for kd, a, b in seq])
    start = (spine / 2, 0.5)
    return occ, rooms, start, info


def draw(occ, rooms, start, info, res=0.01, px_per_m=60, survivors=(), clutter=()):
    import cv2
    n = occ.shape[0]
    s = px_per_m * res
    m = cv2.resize(occ.astype(np.uint8) * 255, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) > 0
    m = cv2.dilate(m.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0     # 1 cm walls: >= 2 px on screen
    img = np.full(m.shape + (3,), 245, np.uint8)
    wall_px = m[::-1].copy()
    H = img.shape[0]

    def p(x, y):
        return int(x * px_per_m), int(H - y * px_per_m)

    for kd, y0, y1 in info["rows_seq"]:
        if kd == "corr":
            ov = img.copy()
            cv2.rectangle(ov, p(info["spine"], y1), p(info["size"], y0), (215, 235, 250), -1)
            img = cv2.addWeighted(ov, 0.5, img, 0.5, 0)
    ov = img.copy()
    cv2.rectangle(ov, p(0, info["size"]), p(info["spine"], 0), (215, 235, 250), -1)
    img = cv2.addWeighted(ov, 0.5, img, 0.5, 0)
    img[wall_px] = (40, 40, 40)                                         # walls on top of the shading
    for r in rooms:
        cx, cy = r.centre
        cv2.putText(img, r.label, (p(cx, cy)[0] - 14, p(cx, cy)[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (150, 120, 90), 1, cv2.LINE_AA)
    h = 0.305
    cv2.rectangle(img, p(start[0] - h, start[1] + h), p(start[0] + h, start[1] - h), (0, 160, 255), 2)
    cv2.putText(img, "PAD", (p(start[0] - h, 0)[0], p(0, start[1] + h + 0.1)[1]), cv2.FONT_HERSHEY_SIMPLEX,
                0.4, (0, 120, 220), 1, cv2.LINE_AA)
    for (x, y), up in survivors:
        cv2.circle(img, p(x, y), 9, (40, 40, 220), -1, cv2.LINE_AA)
        cv2.circle(img, p(x, y), 12, (40, 40, 220) if up else (255, 255, 255), 2, cv2.LINE_AA)
    for x, y in clutter:
        cv2.rectangle(img, p(x - 0.2, y + 0.2), p(x + 0.2, y - 0.2), (60, 140, 60), -1)
    for i in range(int(info["size"]) + 1):                              # 1 m ticks
        cv2.line(img, p(i, 0), (p(i, 0)[0], p(i, 0)[1] - 6), (0, 0, 0), 1)
        cv2.line(img, p(0, i), (p(0, i)[0] + 6, p(0, i)[1]), (0, 0, 0), 1)
    t1 = (f"{info['size']:g} x {info['size']:g} m arena: {info['n_rooms']} rooms of {info['room']:g} x {info['room']:g} m "
          f"({info['rows']} rows x {info['cols']} columns), one 1 m door each")
    t2 = (f"{info['corridors']} corridors + entry corridor ({info['spine']:.1f} m) on the left, corridors "
          f"{info['corridor']:g} m wide, walls {info['wall'] * 100:g} cm")
    strip = np.full((52, img.shape[1], 3), 255, np.uint8)
    cv2.putText(strip, t1, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(strip, t2, (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    return np.vstack([strip, img])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=float, default=15.0)
    ap.add_argument("--room", type=float, default=2.0)
    ap.add_argument("--corridor", type=float, default=1.0)
    ap.add_argument("--wall", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    occ, rooms, start, info = make_arena(a.size, a.room, a.corridor, a.wall, seed=a.seed)
    print(f"arena {a.size:g} x {a.size:g} m, rooms {a.room:g} x {a.room:g} m, corridors {a.corridor:g} m")
    print(f"  bare grid (no corridors, most rooms unreachable): {int(a.size // a.room)} x {int(a.size // a.room)} "
          f"= {info['grid_only']} rooms")
    print(f"  with corridors to every door: entry corridor {info['spine']:.2f} m + {info['cols']} rooms per row; "
          f"{info['corridors']} corridors serving {info['rows']} rows -> {info['n_rooms']} rooms")
    print("  rows bottom -> top: " + " | ".join(f"{k} {b - a_:.1f}" for k, a_, b in info["rows_seq"]))
    area_r = info["n_rooms"] * a.room ** 2
    print(f"  area: rooms {area_r:.0f} m2, corridors {a.size ** 2 - area_r:.0f} m2 of {a.size ** 2:.0f} m2")
    import cv2
    out = a.out or f"arena_{a.size:g}m.png"
    cv2.imwrite(out, draw(occ, rooms, start, info))
    print("  picture:", out)


if __name__ == "__main__":
    main()
