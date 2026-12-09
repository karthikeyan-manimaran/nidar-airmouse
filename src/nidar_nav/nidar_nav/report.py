"""Mission report: SLAM map with the survivors (and lidar contacts) marked + a CSV (pure numpy/cv2).

Written by explore_node when the flight ends:
  ~/explore_<time>_map.png        map, flown track, take-off pad, survivors (#id, cell), contacts
  ~/explore_<time>_survivors.csv  id, source, map x/y, offset from the take-off point, grid cell
"""
import csv
import math
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

XY = Tuple[float, float]

STATE_COLOR = {          # BGR
    "survivor": (40, 170, 40),
    "look": (0, 140, 255),
    "checked": (150, 150, 150),
    "unreachable": (0, 200, 255),
}
STATE_TEXT = {
    "survivor": "survivor (camera)",
    "look": "lidar contact, NOT checked by the camera",
    "checked": "lidar contact, camera: no person",
    "unreachable": "lidar contact, no view possible",
}


def render_map(grid: np.ndarray, res: float, ox: float, oy: float, home: Optional[XY],
               track: Sequence[XY], survivors: Sequence[dict], contacts: Sequence[dict],
               title: str = "", size_px: int = 900) -> np.ndarray:
    """grid: int8 occupancy (row = y, -1 unknown, 0..100).  survivors: [{id, x, y, cell, conf}],
    contacts: [{id, x, y, state}].  Returns a BGR image (+y up)."""
    occ, free = grid >= 65, (grid >= 0) & (grid < 65)
    ys, xs = np.nonzero(grid >= 0)
    if xs.size == 0:
        img = np.full((200, 400, 3), 60, np.uint8)
        cv2.putText(img, "no map", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2)
        return img
    pad = int(0.8 / res)
    x0, x1 = max(0, xs.min() - pad), min(grid.shape[1], xs.max() + pad + 1)
    y0, y1 = max(0, ys.min() - pad), min(grid.shape[0], ys.max() + pad + 1)
    s = max(2, int(round(size_px / max(x1 - x0, y1 - y0))))      # px per map cell
    base = np.full((y1 - y0, x1 - x0, 3), 200, np.uint8)
    base[free[y0:y1, x0:x1]] = (250, 250, 250)
    base[occ[y0:y1, x0:x1]] = (40, 40, 40)
    img = cv2.resize(base, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)[::-1].copy()
    H = img.shape[0]
    pp = s / res                                                   # px per metre

    def px(x, y):
        return int((x - ox - x0 * res) * pp), int(H - (y - oy - y0 * res) * pp)

    for i in range(int(math.floor(x0 * res + ox)), int(math.ceil(x1 * res + ox)) + 1):   # 1 m grid
        cv2.line(img, px(i, oy + y0 * res), px(i, oy + y1 * res), (225, 215, 205), 1)
    for j in range(int(math.floor(y0 * res + oy)), int(math.ceil(y1 * res + oy)) + 1):
        cv2.line(img, px(ox + x0 * res, j), px(ox + x1 * res, j), (225, 215, 205), 1)
    if len(track) > 1:
        cv2.polylines(img, [np.array([px(*p) for p in track], np.int32)], False, (220, 150, 60), 2, cv2.LINE_AA)
    if home is not None:
        h = 0.305                                                  # 2 ft pad
        a, b = px(home[0] - h, home[1] + h), px(home[0] + h, home[1] - h)
        cv2.rectangle(img, a, b, (0, 190, 255), 2)
        cv2.putText(img, "TAKE-OFF / LANDING", (a[0], a[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 140, 220), 1, cv2.LINE_AA)
    for c in contacts:
        if c["state"] == "survivor":
            continue                                               # drawn as the survivor
        col = STATE_COLOR.get(c["state"], (150, 150, 150))
        p = px(c["x"], c["y"])
        cv2.drawMarker(img, p, col, cv2.MARKER_DIAMOND, 16, 2, cv2.LINE_AA)
        cv2.putText(img, f"L{c['id']}", (p[0] + 9, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    for sv in survivors:
        p = px(sv["x"], sv["y"])
        cv2.circle(img, p, 12, (0, 0, 220), -1, cv2.LINE_AA)
        cv2.circle(img, p, 15, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, str(sv["id"]), (p[0] - 5, p[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        cell = sv.get("cell", "")
        lab = f"#{sv['id']} {cell if cell not in ('?', '-') else ''}".strip()
        cv2.putText(img, lab, (p[0] + 18, p[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 200), 2, cv2.LINE_AA)
    # legend / title strip
    rows = [((0, 0, 220), f"survivor (YOLO, camera): {len(survivors)}")]
    for st in ("look", "checked", "unreachable"):
        n = sum(1 for c in contacts if c["state"] == st)
        if n:
            rows.append((STATE_COLOR[st], f"{STATE_TEXT[st]}: {n}"))
    if img.shape[1] < 640:                                         # room for the legend text
        img = cv2.copyMakeBorder(img, 0, 0, 0, 640 - img.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
    strip = np.full((30 + 22 * len(rows), img.shape[1], 3), 255, np.uint8)
    cv2.putText(strip, title[:110], (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    for k, (col, txt) in enumerate(rows):
        y = 42 + 22 * k
        cv2.circle(strip, (16, y - 5), 7, col, -1, cv2.LINE_AA)
        cv2.putText(strip, txt, (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 30, 30), 1, cv2.LINE_AA)
    bar = np.full((24, img.shape[1], 3), 255, np.uint8)            # 1 m scale bar
    cv2.line(bar, (10, 12), (10 + int(pp), 12), (30, 30, 30), 3)
    cv2.putText(bar, "1 m", (16 + int(pp), 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1, cv2.LINE_AA)
    return np.vstack([strip, img, bar])


def survivor_rows(survivors: Sequence[dict], contacts: Sequence[dict], home: Optional[XY]) -> List[list]:
    rows = []
    hx, hy = home if home is not None else (0.0, 0.0)
    for sv in survivors:
        dx, dy = sv["x"] - hx, sv["y"] - hy
        rows.append([f"S{sv['id']}", "camera (YOLO)", sv.get("cell", ""), f"{sv['x']:.2f}", f"{sv['y']:.2f}",
                     f"{dx:.2f}", f"{dy:.2f}", f"{math.hypot(dx, dy):.2f}", f"{sv.get('conf', 0.0):.2f}"])
    for c in contacts:
        if c["state"] == "survivor":
            continue
        dx, dy = c["x"] - hx, c["y"] - hy
        rows.append([f"L{c['id']}", STATE_TEXT.get(c["state"], c["state"]), "", f"{c['x']:.2f}", f"{c['y']:.2f}",
                     f"{dx:.2f}", f"{dy:.2f}", f"{math.hypot(dx, dy):.2f}", ""])
    return rows


def write_report(prefix: str, grid, res, ox, oy, home, track, survivors, contacts, title=""):
    """-> (png_path, csv_path)"""
    png, csvp = prefix + "_map.png", prefix + "_survivors.csv"
    cv2.imwrite(png, render_map(grid, res, ox, oy, home, track, survivors, contacts, title))
    with open(csvp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "grid_cell", "map_x", "map_y", "from_takeoff_x", "from_takeoff_y",
                    "distance_m", "confidence"])
        w.writerows(survivor_rows(survivors, contacts, home))
    return png, csvp
