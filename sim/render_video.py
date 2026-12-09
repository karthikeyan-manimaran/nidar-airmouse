#!/usr/bin/env python3
"""Top-down video of a recorded simulation (sim/mock_px4_sim.py with REC=...).

    python3 sim/render_video.py rec.pkl out.mp4 [speed]      (speed: 10 = ten times real time)

Shows: SLAM map (black walls / light free / dark unknown), true walls tinted blue, room labels (green
once the camera has looked into the room), the planned path, flown track, lidar hits, the 70 deg camera
view, survivors (red -> green when the camera saw them; upright = lidar-visible), reported survivor
positions (red x #n), lidar contacts (diamonds), clutter boxes, the X500 with its 0.44 m bubble and the
2 ft landing pad.  Also writes <out>_final.png.
"""
import math
import pickle
import sys

import cv2
import numpy as np

D = pickle.load(open(sys.argv[1], "rb"))
OUT = sys.argv[2]
SPEED = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
rec, OCC, T, MR, SURV, START = D["rec"], D["occ"], D["T"], D["MR"], D["surv"], D["start"]
UPRIGHT = D.get("upright", [False] * len(SURV))
CLUTTER = D.get("clutter", [])
ROOMS = D.get("rooms", [])
WORLD = D.get("world", "")
S = OCC.shape[0]
SIZE_M = S * T
PAD = 0.3
PX = 900.0 / (SIZE_M + 2 * PAD)                    # px per metre
MAPW = int(round((SIZE_M + 2 * PAD) * PX))
PANEL = 520
H, W = MAPW, MAPW + PANEL
FPS = 20
COL = dict(unknown=(60, 60, 60), free=(235, 235, 228), occ=(25, 25, 25), path=(40, 170, 40),
           trail=(230, 140, 40), scan=(40, 40, 230), fov=(120, 220, 255), wall=(200, 120, 60),
           text=(240, 240, 240), pad=(80, 200, 255))
CCOL = {"look": (0, 140, 255), "checked": (170, 170, 170), "survivor": (60, 200, 60), "unreachable": (0, 220, 255)}


def w2p(x, y):
    return int((x + PAD) * PX), int(H - (y + PAD) * PX)


wall = cv2.resize(OCC.astype(np.uint8) * 255, (int(SIZE_M * PX), int(SIZE_M * PX)), interpolation=cv2.INTER_AREA)
wall = cv2.dilate((np.flipud(wall) > 0).astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
X0, Y0 = w2p(0, SIZE_M)


def base_map(grid):
    img = np.full((H, MAPW, 3), COL["unknown"], np.uint8)
    if grid is not None:
        g = np.flipud(grid)
        n = g.shape[0]
        big = cv2.resize(g, (int(n * MR * PX), int(n * MR * PX)), interpolation=cv2.INTER_NEAREST)
        rgb = np.zeros(big.shape + (3,), np.uint8)
        rgb[big < 0] = COL["unknown"]
        rgb[big == 0] = COL["free"]
        rgb[big > 50] = COL["occ"]
        oxp, oyp = w2p(0, n * MR)
        h, w = rgb.shape[:2]
        ys, xs = max(0, oyp), max(0, oxp)
        ye, xe = min(H, oyp + h), min(MAPW, oxp + w)
        img[ys:ye, xs:xe] = rgb[ys - oyp:ye - oyp, xs - oxp:xe - oxp]
    sub = img[Y0:Y0 + wall.shape[0], X0:X0 + wall.shape[1]]
    m = wall[:sub.shape[0], :sub.shape[1]]
    sub[m] = (0.45 * sub[m] + 0.55 * np.array(COL["wall"])).astype(np.uint8)
    return img


def text(img, s, x, y, scale=0.55, col=COL["text"], th=1):
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def drone(img, x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    cx, cy = w2p(x, y)
    cv2.circle(img, (cx, cy), int(0.44 * PX), (0, 140, 255), 1, cv2.LINE_AA)
    for a in (45, 135, -135, -45):
        ar = math.radians(a)
        mx, my = 0.25 * math.cos(ar), 0.25 * math.sin(ar)
        px, py = x + c * mx - s * my, y + s * mx + c * my
        cv2.line(img, (cx, cy), w2p(px, py), (30, 30, 30), 2, cv2.LINE_AA)
        cv2.circle(img, w2p(px, py), max(2, int(0.127 * PX)), (90, 90, 90), 1, cv2.LINE_AA)
    cv2.arrowedLine(img, (cx, cy), w2p(x + 0.35 * c, y + 0.35 * s), (0, 0, 220), 2, cv2.LINE_AA, tipLength=0.35)


def person(img, x, y, seen, upright):
    col = (60, 200, 60) if seen else (40, 40, 220)
    px, py = w2p(x, y)
    if upright:
        cv2.circle(img, (px, py - 6), 4, col, -1, cv2.LINE_AA)
        cv2.ellipse(img, (px, py + 3), (6, 7), 0, 0, 360, col, -1, cv2.LINE_AA)
    else:
        cv2.circle(img, (px - 8, py), 4, col, -1, cv2.LINE_AA)
        cv2.ellipse(img, (px + 2, py), (8, 4), 0, 0, 360, col, -1, cv2.LINE_AA)
    cv2.circle(img, (px, py), 13, col, 2, cv2.LINE_AA)


def wrap(s, n=60):
    out, line = [], ""
    for w in s.split():
        if len(line) + len(w) + 1 > n:
            out.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    return out + [line] if line else out


vw = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
dt_rec = rec[1]["t"] - rec[0]["t"]
step = max(1, int(round(SPEED / (FPS * dt_rec))))
trail, min_tip, grid, rooms_ok = [], 9.0, None, [False] * len(ROOMS)
fov = math.radians(70)
t_start = next((q["t"] for q in rec if q["z"] > 0.2), rec[0]["t"])
last = None
for i in range(0, len(rec), step):
    r = rec[i]
    for q in rec[max(0, i - step + 1):i + 1]:
        if q["z"] > 0.2:
            trail.append((q["x"], q["y"]))
            min_tip = min(min_tip, q["tip"])
        if q.get("grid") is not None:
            grid = q["grid"]
        if q.get("rooms") is not None:
            rooms_ok = q["rooms"]
    img = base_map(grid)
    for (lab, x0, y0, x1, y1), ok in zip(ROOMS, rooms_ok):
        p = w2p((x0 + x1) / 2 - 0.25, (y0 + y1) / 2 - 0.1)
        text(img, lab, p[0], p[1], 0.38, (90, 190, 90) if ok else (150, 150, 150), 1)
    for cx, cy in CLUTTER:
        cv2.rectangle(img, w2p(cx - 0.2, cy + 0.2), w2p(cx + 0.2, cy - 0.2), (60, 120, 160), 2)
    h = 0.305
    cv2.rectangle(img, w2p(START[0] - h, START[1] + h), w2p(START[0] + h, START[1] - h), COL["pad"], 2)
    if r["z"] > 0.5:
        ov = img.copy()
        pts = [w2p(r["x"], r["y"])] + [w2p(r["x"] + 3.0 * math.cos(r["yaw"] + a), r["y"] + 3.0 * math.sin(r["yaw"] + a))
                                       for a in np.linspace(-fov / 2, fov / 2, 12)]
        cv2.fillPoly(ov, [np.array(pts)], COL["fov"])
        img = cv2.addWeighted(ov, 0.25, img, 0.75, 0)
    if len(trail) > 1:
        cv2.polylines(img, [np.array([w2p(*p) for p in trail])], False, COL["trail"], 2, cv2.LINE_AA)
    if len(r["path"]) > 1:
        cv2.polylines(img, [np.array([w2p(*p) for p in r["path"]])], False, COL["path"], 2, cv2.LINE_AA)
        cv2.circle(img, w2p(*r["path"][-1]), 6, (200, 0, 200), 2, cv2.LINE_AA)
    if r["scan"] is not None:
        for p in r["scan"][::2]:
            cv2.circle(img, w2p(*p), 1, COL["scan"], -1)
    for (sx, sy), seen, up in zip(SURV, r["seen"], UPRIGHT):
        person(img, sx, sy, seen, up)
    for cx_, cy_, st, lab in r.get("contacts", []):
        col = CCOL.get(st, (170, 170, 170))
        p = w2p(cx_, cy_)
        cv2.drawMarker(img, p, col, cv2.MARKER_DIAMOND, 26, 2, cv2.LINE_AA)
        text(img, lab + ("?" if st == "look" else ""), p[0] + 12, p[1] - 12, 0.42, col, 1)
    for n_, (rx_, ry_) in r.get("reported", []):
        p = w2p(rx_, ry_)
        cv2.drawMarker(img, p, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 12, 2, cv2.LINE_AA)
        text(img, f"#{n_}", p[0] + 7, p[1] + 16, 0.5, (0, 0, 255), 2)
    drone(img, r["x"], r["y"], r["yaw"])
    # side panel
    panel = np.full((H, PANEL, 3), (30, 30, 34), np.uint8)
    text(panel, "NIDAR AirMouse - autonomous exploration", 15, 30, 0.6, (255, 255, 255), 2)
    y = 54
    for line in wrap("SIMULATION: " + WORLD, 62):
        text(panel, line, 15, y, 0.45, (180, 180, 180)); y += 20
    state, detail = r["status"]
    y += 14
    tf = max(0.0, r["t"] - t_start)
    text(panel, f"flight time {int(tf // 60):02d}:{int(tf % 60):02d}   (video {SPEED:.0f}x)", 15, y); y += 30
    text(panel, f"phase: {state or 'IDLE'}", 15, y, 0.7, (120, 230, 255), 2); y += 28
    text(panel, f"PX4 mode: {r['mode']}    height {r['z']:.2f} m", 15, y); y += 24
    for line in wrap(detail, 62)[:6]:
        text(panel, line, 15, y, 0.42, (200, 200, 200)); y += 19
    y += 10
    ns = sum(r["seen"])
    text(panel, f"survivors seen by camera: {ns}/{len(SURV)}", 15, y, 0.6,
         (60, 220, 60) if ns == len(SURV) else COL["text"]); y += 26
    if ROOMS:
        nr = sum(rooms_ok)
        text(panel, f"rooms looked into: {nr}/{len(ROOMS)}", 15, y, 0.6,
             (60, 220, 60) if nr == len(ROOMS) else COL["text"]); y += 26
    cs = r.get("contacts", [])
    text(panel, f"lidar contacts: {len(cs)} (to check {sum(1 for c in cs if c[2] == 'look')}, survivor "
                f"{sum(1 for c in cs if c[2] == 'survivor')}, no person {sum(1 for c in cs if c[2] == 'checked')})",
         15, y, 0.45); y += 24
    text(panel, f"prop tip -> nearest wall: {r['tip'] * 100:5.1f} cm" if r["z"] > 0.2 else
         "prop tip -> nearest wall:   -", 15, y); y += 22
    text(panel, f"closest so far: {min_tip * 100:.1f} cm" if min_tip < 9 else "closest so far: -", 15, y); y += 22
    text(panel, f"optical-flow drift (PX4): {math.hypot(*r['drift']):.2f} m", 15, y); y += 22
    if r.get("loc_err") is not None:
        text(panel, f"fused lidar+camera error: {r['loc_err'] * 100:.0f} cm", 15, y); y += 22
    text(panel, f"distance from take-off pad: {math.dist((r['x'], r['y']), START):.2f} m", 15, y); y += 32
    for col, lab in ((COL["occ"], "SLAM map: wall"), (COL["unknown"], "unknown"), (COL["wall"], "true walls"),
                     (COL["path"], "planned path"), (COL["trail"], "flown track"), (COL["scan"], "lidar hits"),
                     (COL["fov"], "camera view (3 m, 70 deg)"), ((0, 140, 255), "X500 0.44 m bubble, 10\" props"),
                     ((40, 40, 220), "survivor not yet seen (upright = lidar sees it)"),
                     ((60, 200, 60), "survivor seen / room looked into (label)"),
                     ((0, 0, 255), "x #n survivor position on the map"),
                     ((0, 140, 255), "<> lidar contact to check"), ((170, 170, 170), "<> contact checked: no person"),
                     ((60, 120, 160), "clutter box (no survivor)"), (COL["pad"], "2 ft x 2 ft take-off / landing pad")):
        if y > H - 8:
            break
        cv2.rectangle(panel, (15, y - 11), (33, y + 3), col, -1)
        text(panel, lab, 42, y, 0.43, (210, 210, 210)); y += 21
    last = np.hstack([img, panel])
    vw.write(last)
for _ in range(FPS * 3):
    vw.write(last)
vw.release()
cv2.imwrite(OUT.rsplit(".", 1)[0] + "_final.png", last)
print("frames", len(range(0, len(rec), step)), "size", W, H, "min tip", round(min_tip * 100, 1), "cm")
