#!/usr/bin/env python3
"""Gazebo world for the NIDAR exploration test - the SAME arena as the 2D mock simulator (sim/arena.py +
sim/mock_px4_sim.py: same rooms, doors, survivors and clutter for a given seed).

  python3 sim/gazebo/make_world.py                      15 x 15 m arena, 42 rooms 2 x 2 m, 1 m corridors
  python3 sim/gazebo/make_world.py --size 9 --seed 5    smaller arena (faster on a laptop)

Writes into sim/gazebo/generated/ (not in git):
  nidar_arena.sdf      the world (walls 2.44 m high, textured floor for the optical-flow sensor, mannequins,
                       clutter boxes, overhead camera for the video)
  nidar_arena.json     ground truth: start pose, survivors (+ sitting / lying), rooms, clutter
  models/              floor texture + the two mannequin models (Gazebo Fuel 'Rescue Randy', CC-BY 4.0 Open
                       Robotics - downloaded once with `gz fuel download`, see docs/GAZEBO_SIM.md)
"""
import argparse
import glob
import json
import math
import os
import shutil
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from arena import make_arena  # noqa: E402

WALL_H = 2.44            # 8 ft partitions
FUEL = os.path.expanduser("~/.gz/fuel/fuel.gazebosim.org/openrobotics/models")


def rects(occ):
    """Boolean grid -> axis-aligned rectangles (r0, r1, c0, c1), runs merged over identical rows."""
    out, open_ = [], {}
    for r in range(occ.shape[0] + 1):
        runs = set()
        if r < occ.shape[0]:
            row = np.concatenate([[False], occ[r], [False]])
            d = np.flatnonzero(np.diff(row.astype(np.int8)))
            runs = set(zip(d[0::2], d[1::2]))
        for k in list(open_):
            if k not in runs:
                out.append((open_.pop(k), r, k[0], k[1]))
        for k in runs:
            open_.setdefault(k, r)
    return out


def floor_texture(path, n=2048, seed=1):
    """Concrete-like texture with speckles: the downward optical-flow camera needs features."""
    rng = np.random.default_rng(seed)
    img = np.zeros((n, n), np.float32)
    for s, w in ((256, 0.35), (64, 0.3), (16, 0.2), (4, 0.15)):
        img += w * cv2.resize(rng.random((n // s + 1, n // s + 1)).astype(np.float32), (n, n),
                              interpolation=cv2.INTER_CUBIC)
    img = (img - img.min()) / (img.max() - img.min())
    g = (110 + 90 * img).astype(np.uint8)
    col = np.dstack([g * 0.92, g * 0.95, g]).astype(np.uint8)
    for _ in range(9000):                                         # small dark / light speckles
        x, y = rng.integers(0, n, 2)
        c = int(rng.choice([40, 60, 200, 230]))
        cv2.circle(col, (int(x), int(y)), int(rng.integers(1, 4)), (c, c, c), -1)
    cv2.imwrite(path, col)


def mannequin_models(out_dir):
    """Local copies of the Fuel 'Rescue Randy' meshes as two models: lying and sitting (no extra includes)."""
    made = {}
    # link pose per model.  'rescue randy' is a STANDING T-pose mesh (z 0..1.82 m, arms x +-0.68, depth
    # y +-0.18): rotate +90 deg about x to lay it on its back, centred on the model origin (y -0.91..0.91,
    # 0..0.36 m high).  The sitting mesh is ~0.62 m above its origin.
    for name, src_name, pose in (("mannequin_lying", "rescue%20randy", "0 0.91 0.18 1.5708 0 0"),
                                 ("mannequin_sitting", "rescue%20randy%20sitting", "0 0 -0.624 0 0 0")):
        vers = sorted(glob.glob(os.path.join(FUEL, src_name, "*")), key=lambda p: int(os.path.basename(p)))
        if not vers:
            raise SystemExit(f"missing Gazebo Fuel model {src_name.replace('%20', ' ')} - run:\n"
                             f"  gz fuel download -u 'https://fuel.gazebosim.org/1.0/OpenRobotics/models/"
                             f"{src_name}'")
        src = vers[-1]
        dst = os.path.join(out_dir, name)
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(os.path.join(src, "meshes"), os.path.join(dst, "meshes"))
        if os.path.isdir(os.path.join(src, "materials")):
            shutil.copytree(os.path.join(src, "materials"), os.path.join(dst, "materials"))
        tex = os.path.join(dst, "materials", "textures")
        alb = [f for f in glob.glob(os.path.join(tex, "*")) if "albedo" in f.lower() or "diffuse" in f.lower()]
        mat = ""
        if alb:
            mat = (f"<material><diffuse>1 1 1 1</diffuse><specular>0.2 0.2 0.2 1</specular><pbr><metal>"
                   f"<albedo_map>materials/textures/{os.path.basename(alb[0])}</albedo_map>"
                   f"</metal></pbr></material>")
        open(os.path.join(dst, "model.config"), "w").write(
            f"<?xml version='1.0'?><model><name>{name}</name><version>1.0</version>"
            f"<sdf version='1.9'>model.sdf</sdf><author><name>Open Robotics (Rescue Randy, CC-BY 4.0)</name>"
            f"</author><description>Rescue Randy manikin ({name.split('_')[1]})</description></model>")
        open(os.path.join(dst, "model.sdf"), "w").write(f"""<?xml version='1.0'?>
<sdf version='1.9'><model name='{name}'><static>true</static>
  <link name='link'><pose>{pose}</pose>
    <collision name='collision'><geometry><mesh><uri>meshes/rescue_randy.dae</uri></mesh></geometry></collision>
    <visual name='visual'><geometry><mesh><uri>meshes/rescue_randy.dae</uri></mesh></geometry>{mat}</visual>
  </link></model></sdf>
""")
        made[name] = dst
    return made


def box(name, x, y, z, sx, sy, sz, rgb, collide=True):
    col = (f"<collision name='c'><geometry><box><size>{sx:.4f} {sy:.4f} {sz:.4f}</size></box></geometry>"
           f"</collision>") if collide else ""
    r, g, b = rgb
    return (f"<model name='{name}'><static>true</static><pose>{x:.4f} {y:.4f} {z:.4f} 0 0 0</pose>"
            f"<link name='l'>{col}<visual name='v'><geometry><box><size>{sx:.4f} {sy:.4f} {sz:.4f}</size>"
            f"</box></geometry><material><ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse>"
            f"<specular>0.1 0.1 0.1 1</specular></material></visual></link></model>\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--survivors", type=int, default=6)
    ap.add_argument("--clutter", type=int, default=4)
    ap.add_argument("--wall-cm", type=float, default=1.0, help="partition thickness (cm); 1 cm = worst case")
    ap.add_argument("--out", default=os.path.join(HERE, "generated"))
    ap.add_argument("--name", default="nidar_arena")
    A = ap.parse_args()
    os.makedirs(os.path.join(A.out, "models"), exist_ok=True)
    T = 0.01
    occ, rooms, start, info = make_arena(A.size, wall=A.wall_cm / 100.0, seed=A.seed)
    # survivors + clutter: exactly as sim/mock_px4_sim.py does for the same seed
    _r = np.random.default_rng(A.seed + 100)
    surv, upright, clutter = [], [], []
    order = _r.permutation(len(rooms))
    k = 0
    for i in range(A.survivors):
        rm = rooms[order[k]]; k += 1
        up = i < A.survivors // 2
        m = 0.75 if up else 0.35
        surv.append((float(_r.uniform(rm.x0 + m, rm.x1 - m)), float(_r.uniform(rm.y0 + m, rm.y1 - m))))
        upright.append(up)
    for i in range(A.clutter):
        rm = rooms[order[k]]; k += 1
        clutter.append((float(_r.uniform(rm.x0 + 0.6, rm.x1 - 0.6)), float(_r.uniform(rm.y0 + 0.6, rm.y1 - 0.6))))
    yaw_rng = np.random.default_rng(A.seed + 7)

    mannequin_models(os.path.join(A.out, "models"))
    tex_dir = os.path.join(A.out, "models", "nidar_floor", "materials", "textures")
    os.makedirs(tex_dir, exist_ok=True)
    floor_texture(os.path.join(tex_dir, "floor.png"))

    W, wall_rects = [], []
    for i, (r0, r1, c0, c1) in enumerate(rects(occ)):
        wall_rects.append([c0 * T, r0 * T, c1 * T, r1 * T])
        sx, sy = (c1 - c0) * T, (r1 - r0) * T
        W.append(box(f"wall_{i}", (c0 + c1) / 2 * T, (r0 + r1) / 2 * T, WALL_H / 2, sx, sy, WALL_H,
                     (0.93, 0.93, 0.95)))
    for i, (cx, cy) in enumerate(clutter):
        W.append(box(f"clutter_{i}", cx, cy, 0.25, 0.4, 0.4, 0.5, (0.55, 0.4, 0.25)))
    M = []
    surv_out = []
    for i, ((sx, sy), up) in enumerate(zip(surv, upright)):
        yaw = float(yaw_rng.uniform(-math.pi, math.pi))
        model = "mannequin_sitting" if up else "mannequin_lying"
        M.append(f"<include><name>survivor_{i + 1}</name><uri>model://{model}</uri>"
                 f"<pose>{sx:.3f} {sy:.3f} 0 0 0 {yaw:.3f}</pose></include>\n")
        surv_out.append({"id": i + 1, "x": sx, "y": sy, "pose": "sitting" if up else "lying", "yaw": yaw})
    # floor: 4 m tiles with the speckle texture (repeats are fine for flow, it only needs local features)
    tiles = []
    n_t = int(math.ceil((A.size + 4) / 4.0))
    for i in range(n_t):
        for j in range(n_t):
            x, y = -2 + 4 * i + 2, -2 + 4 * j + 2
            tiles.append(f"<visual name='t{i}_{j}'><pose>{x} {y} 0.001 0 0 0</pose><geometry><plane><normal>0 0 1"
                         f"</normal><size>4 4</size></plane></geometry><material><diffuse>1 1 1 1</diffuse>"
                         f"<specular>0.05 0.05 0.05 1</specular><pbr><metal><albedo_map>"
                         f"model://nidar_floor/materials/textures/floor.png</albedo_map><roughness>0.9"
                         f"</roughness></metal></pbr></material></visual>")
    c = A.size / 2
    h_cam = 1.15 * A.size / (2 * math.tan(0.34)) + 2.5
    world = f"""<?xml version="1.0" encoding="UTF-8"?>
<!-- generated by sim/gazebo/make_world.py --size {A.size:g} --seed {A.seed}: {info['n_rooms']} rooms 2 x 2 m,
     1 m corridors, {A.wall_cm:g} cm partitions {WALL_H} m high, {len(surv)} mannequins, {len(clutter)} boxes -->
<sdf version="1.9">
  <world name="{A.name}">
    <physics type="ode"><max_step_size>0.004</max_step_size><real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>250</real_time_update_rate></physics>
    <gravity>0 0 -9.8</gravity>
    <magnetic_field>0 2.3e-05 -4.2e-05</magnetic_field>
    <atmosphere type="adiabatic"/>
    <scene><grid>false</grid><ambient>0.75 0.75 0.75 1</ambient><background>0.8 0.85 0.9 1</background>
      <shadows>false</shadows></scene>
    <gui fullscreen="0">
      <camera name="user_camera"><pose>{c - 9:.1f} {c - 9:.1f} 14 0 0.75 0.785</pose></camera>
    </gui>
    <light name="sun" type="directional"><pose>0 0 30 0 0 0</pose><cast_shadows>false</cast_shadows>
      <diffuse>0.9 0.9 0.9 1</diffuse><specular>0.2 0.2 0.2 1</specular><direction>0.3 0.4 -0.85</direction></light>
    <light name="fill" type="directional"><pose>0 0 30 0 0 0</pose><cast_shadows>false</cast_shadows>
      <diffuse>0.35 0.35 0.35 1</diffuse><specular>0 0 0 1</specular><direction>-0.4 -0.3 -0.8</direction></light>
    <model name="ground_plane"><static>true</static><link name="link">
      <collision name="collision"><geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry></collision>
      <visual name="base"><geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
        <material><ambient>0.45 0.45 0.45 1</ambient><diffuse>0.45 0.45 0.45 1</diffuse></material></visual>
      {''.join(tiles)}
    </link></model>
{''.join(W)}{''.join(M)}
    <model name="overview_camera"><static>true</static>
      <pose>{c:.2f} {c:.2f} {h_cam:.1f} 0 1.5708 1.5708</pose>
      <link name="link"><sensor name="overview" type="camera">
        <topic>/nidar/overview/image</topic><update_rate>2</update_rate><always_on>1</always_on>
        <camera><horizontal_fov>0.68</horizontal_fov><image><width>1080</width><height>1080</height>
          <format>R8G8B8</format></image><clip><near>1</near><far>{h_cam + 5:.0f}</far></clip></camera>
      </sensor></link>
    </model>
    <spherical_coordinates><surface_model>EARTH_WGS84</surface_model><world_frame_orientation>ENU</world_frame_orientation>
      <latitude_deg>47.397971057728974</latitude_deg><longitude_deg>8.546163739800146</longitude_deg>
      <elevation>0</elevation></spherical_coordinates>
  </world>
</sdf>
"""
    path = os.path.join(A.out, f"{A.name}.sdf")
    open(path, "w").write(world)
    truth = {"world": A.name, "size": A.size, "seed": A.seed, "start": list(start), "start_yaw": math.pi / 2,
             "survivors": surv_out, "clutter": [list(p) for p in clutter],
             "rooms": [{"label": r.label, "x0": r.x0, "y0": r.y0, "x1": r.x1, "y1": r.y1} for r in rooms],
             "overview": {"cx": c, "cy": c, "h": h_cam, "hfov": 0.68, "px": 1080},
             "n_walls": len(W) - len(clutter),
             "walls": [[round(v, 3) for v in r] for r in wall_rects]
             + [[cx - 0.2, cy - 0.2, cx + 0.2, cy + 0.2] for cx, cy in clutter]}
    json.dump(truth, open(os.path.join(A.out, f"{A.name}.json"), "w"), indent=1)
    print(f"{path}: {info['n_rooms']} rooms, {truth['n_walls']} wall boxes, {len(surv)} mannequins, "
          f"{len(clutter)} boxes; start {start}")


if __name__ == "__main__":
    main()
