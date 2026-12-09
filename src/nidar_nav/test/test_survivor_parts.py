"""Partial-view survivor (mannequin) detection: part grouping, ranging from a head / legs only, false alarms."""
import math

import numpy as np

from nidar_nav.survivor_tracker import PartBox, SurvivorTracker, group_parts, locate_candidate

W, H = 1280, 720
FX = W / 2 / math.tan(math.radians(73 / 2))          # IMX219-83: 73 deg horizontal FOV
K = (FX, FX, W / 2, H / 2)


def camera(h=1.0, pitch_deg=30.0):
    """map <- optical: camera at (0, 0, h) looking along +x, tilted down (floor at z = 0)."""
    s, c = math.sin(math.radians(pitch_deg)), math.cos(math.radians(pitch_deg))
    T = np.eye(4)
    T[:3, 0] = (0, -1, 0)            # optical x = right
    T[:3, 1] = (-s, 0, -c)           # optical y = down
    T[:3, 2] = (c, 0, -s)            # optical z = forward
    T[:3, 3] = (0, 0, h)
    return T


def project(T, p):
    q = np.linalg.inv(T) @ np.array([*p, 1.0])
    return K[0] * q[0] / q[2] + K[2], K[1] * q[1] / q[2] + K[3], q[2]


def box_of(T, pts, label, score):
    uv = np.array([project(T, p)[:2] for p in pts])
    return PartBox(label, score, *uv.min(0), *uv.max(0))


def head_box(T, centre, score=0.6, width=0.17):
    u, v, z = project(T, centre)
    half = K[0] * width / 2 / z
    return PartBox("head", score, u - half, v - 1.2 * half, u + half, v + 1.2 * half)


def test_parts_inside_a_body_box_are_one_candidate_with_combined_evidence():
    body = PartBox("whole_body", 0.46, 100, 100, 300, 500)
    head = PartBox("head", 0.55, 160, 105, 230, 180)
    torso = PartBox("torso", 0.50, 140, 180, 260, 330)
    other = PartBox("head", 0.70, 800, 200, 860, 270)     # a second mannequin elsewhere in the frame
    c = group_parts([body, head, torso, other])
    assert len(c) == 2
    big = [x for x in c if "whole_body" in x.parts][0]
    assert big.parts == {"whole_body", "head", "torso"}
    assert big.score > 0.85                                 # 1 - 0.54*0.45*0.5
    assert [x for x in c if x is not big][0].parts == {"head"}


def test_touching_loose_parts_merge_far_parts_do_not():
    head = PartBox("head", 0.5, 400, 100, 460, 170)
    torso = PartBox("torso", 0.5, 380, 172, 500, 330)       # 2 px below the chin
    legs = PartBox("limb", 0.6, 900, 500, 1100, 700)
    c = group_parts([head, torso, legs])
    assert sorted(len(x.boxes) for x in c) == [1, 2]
    ht = [x for x in c if len(x.boxes) == 2][0]
    assert ht.parts == {"head", "torso"} and abs(ht.score - 0.75) < 1e-6


def test_weak_boxes_and_lone_chair_leg_are_not_survivors():
    # office-chair base seen as a limb 0.59 + weak body 0.44 (real false alarm of the team model)
    c = group_parts([PartBox("limb", 0.59, 361, 1498, 734, 1761), PartBox("whole_body", 0.44, 324, 798, 1184, 1867)])
    assert all(x.score < 0.5 for x in c)
    # legs of a mannequin are clearly limbs -> still a candidate
    c = group_parts([PartBox("limb", 0.78, 100, 300, 300, 700)])
    assert c[0].score >= 0.5


def test_head_only_range_from_head_size():
    T = camera()
    for centre in ((2.5, 0.3, 0.65), (1.6, -0.4, 0.15), (3.5, 0.8, 0.70)):   # sitting / lying / far
        cand = group_parts([head_box(T, centre)])[0]
        loc = locate_candidate(cand, T, K, W, H, floor_z=0.0)
        assert loc is not None and loc[3] == "head-size"
        assert math.dist(loc[0][:2], centre[:2]) < 0.1 * math.dist((0, 0), centre[:2]) + 0.05


def test_legs_only_range_from_floor_contact():
    T = camera()
    # mannequin lying away from the drone, only the legs (0 .. 0.6 m) in view, feet nearest
    legs = box_of(T, [(2.0, -0.3, 0.0), (2.0, -0.1, 0.0), (2.6, -0.3, 0.12), (2.6, -0.1, 0.12)], "limb", 0.7)
    cand = group_parts([legs])[0]
    p_map, _, anchor, cue = locate_candidate(cand, T, K, W, H, floor_z=0.0)
    assert cue == "floor" and anchor.label == "limb"
    assert math.dist(p_map[:2], (2.3, -0.2)) < 0.25


def test_floor_cue_preferred_over_head_size_and_depth_over_both():
    T = camera()
    body = box_of(T, [(2.0, 0.0, 0.0), (2.0, 0.4, 0.0), (2.0, 0.0, 0.9), (2.0, 0.4, 0.9)], "whole_body", 0.7)
    head = head_box(T, (2.0, 0.2, 0.8))
    cand = group_parts([body, head])[0]
    assert locate_candidate(cand, T, K, W, H, floor_z=0.0)[3] == "floor"
    depth = np.full((H, W), 2.4, np.float32)
    assert locate_candidate(cand, T, K, W, H, depth=depth, floor_z=0.0)[3] == "depth"


def test_tiny_far_body_box_rejected_by_metric_size():
    # 39 x 38 px 'whole_body' 0.67 in an empty office photo (real false alarm) -> < 0.25 m at the floor range
    T = camera()
    cand = group_parts([PartBox("whole_body", 0.67, 620, 380, 659, 418)])[0]
    assert cand.score > 0.6
    assert locate_candidate(cand, T, K, W, H, floor_z=0.0) is None
    assert locate_candidate(cand, T, K, W, H, floor_z=0.0, check_size=False) is not None


def test_tracker_needs_evidence_and_records_parts():
    tr = SurvivorTracker(min_hits=3, min_score=0.5, min_evidence=1.6)
    assert tr.add(1, 1, 0.52, 0.0, {"head"}) is None
    assert tr.add(1.1, 1, 0.52, 0.5, {"limb"}) is None
    assert tr.add(1, 1.1, 0.52, 1.0, {"head"}) is None      # 3 frames but only 1.56 evidence
    got = tr.add(1, 1, 0.75, 1.5, {"head", "torso"})
    assert got is not None and got.parts == {"head", "limb", "torso"} and got.hits == 4


def test_one_mannequin_seen_as_different_parts_while_flying_past_is_one_survivor():
    """Drone passes a sitting mannequin: first only the head over the cubicle wall, then head + torso,
    then the legs - all parts must land on the same track."""
    tr = SurvivorTracker(min_hits=3, min_score=0.5, min_evidence=1.6)
    truth = np.array([2.6, 0.5])
    new = []
    for k, x0 in enumerate(np.linspace(-0.6, 0.6, 7)):           # drone flies along x
        T = camera()
        T[0, 3] = x0
        rel = (truth[0], truth[1], 0.0)
        if k < 3:
            boxes = [head_box(T, (rel[0], rel[1], 0.65))]
        elif k < 5:
            boxes = [head_box(T, (rel[0], rel[1], 0.65)),
                     box_of(T, [(rel[0] - 0.1, rel[1] - 0.2, 0.05), (rel[0] + 0.1, rel[1] + 0.2, 0.55)], "torso", 0.5)]
        else:
            boxes = [box_of(T, [(rel[0] - 0.5, rel[1] - 0.15, 0.0), (rel[0] - 0.05, rel[1] + 0.15, 0.12)], "limb", 0.7)]
        for cand in group_parts(boxes):
            if cand.score < 0.5:
                continue
            loc = locate_candidate(cand, T, K, W, H, floor_z=0.0)
            assert loc is not None
            r = tr.add(float(loc[0][0]), float(loc[0][1]), cand.score, k * 0.3, cand.parts)
            if r is not None:
                new.append(r)
    assert len(tr.tracks) == 1 and len(new) == 1
    assert tr.tracks[0].parts == {"head", "torso", "limb"}
    assert math.dist((tr.tracks[0].x, tr.tracks[0].y), truth) < 0.3


def test_free_range_flags_estimate_behind_wall():
    """A wall 2.0 m ahead: the lidar's free range along the beam is ~2 m, so a floor estimate of 3 m
    (mannequin seen through a door, near part hidden) is behind the wall; sideways the beam is open."""
    import math
    import numpy as np
    from nidar_nav.lidar_refine import free_range
    ys = np.linspace(-1.0, 1.0, 81)
    wall = np.stack([np.full_like(ys, 2.0), ys], axis=1)              # wall x = 2 m, base frame
    fr = free_range(wall, (0.1, 0.0), 0.0)
    assert fr is not None and abs(fr - 1.9) < 0.05
    assert 3.0 > fr + 0.3                                             # -> dropped by the localizer
    assert free_range(wall, (0.1, 0.0), math.radians(90)) is None    # nothing seen sideways
