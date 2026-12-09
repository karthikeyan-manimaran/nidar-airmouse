"""Lidar contacts: a person standing free is found, walls / panel ends / frame legs are not."""
import math

import numpy as np

from nidar_nav.lidar_people import BlobParams, ContactTracker, find_blobs, structure_extent


def cast(segments, circles, n=1440, rmax=12.0, noise=0.0, seed=0):
    """2D ray cast from the origin: segments [(x0,y0,x1,y1)], circles [(cx,cy,r)]."""
    a = -math.pi + np.arange(n) * 2 * math.pi / n
    d = np.stack([np.cos(a), np.sin(a)], 1)
    r = np.full(n, np.inf)
    for x0, y0, x1, y1 in segments:
        e = np.array([x1 - x0, y1 - y0])
        den = d[:, 0] * e[1] - d[:, 1] * e[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (x0 * e[1] - y0 * e[0]) / den
            u = (x0 * d[:, 1] - y0 * d[:, 0]) / den
        hit = (np.abs(den) > 1e-9) & (t > 0) & (u >= 0) & (u <= 1)
        r = np.where(hit, np.minimum(r, t), r)
    for cx, cy, rad in circles:
        b = d[:, 0] * cx + d[:, 1] * cy
        c = cx * cx + cy * cy - rad * rad
        disc = b * b - c
        t = b - np.sqrt(np.maximum(disc, 0))
        r = np.where((disc > 0) & (t > 0), np.minimum(r, t), r)
    r = r + np.random.default_rng(seed).normal(0, noise, n)
    ok = np.isfinite(r) & (r < rmax)
    return np.where(ok, r, np.inf), a, ok


ROOM = [(-4, -4, 4, -4), (4, -4, 4, 4), (4, 4, -4, 4), (-4, 4, -4, -4)]


def test_free_standing_person_is_a_blob():
    r, a, ok = cast(ROOM, [(2.0, 1.0, 0.2)], noise=0.01)
    blobs = find_blobs(r, a, ok)
    assert len(blobs) == 1
    x, y, w = blobs[0]
    assert math.hypot(x - 2.0, y - 1.0) < 0.15 and 0.2 < w < 0.5


def test_person_behind_the_drone_is_found_too():
    r, a, ok = cast(ROOM, [(-2.2, -0.3, 0.2)], noise=0.01)
    blobs = find_blobs(r, a, ok)
    assert len(blobs) == 1 and math.hypot(blobs[0][0] + 2.2, blobs[0][1] + 0.3) < 0.15


def test_walls_panels_and_frame_legs_are_not_blobs():
    segs = ROOM + [(1.0, 1.5, 3.0, 1.5),              # partition panel seen side-on (2 m long)
                   (1.5, -0.5, 3.5, -0.5)]            # panel seen nearly end-on
    legs = [(1.0, -2.0, 0.02), (-1.5, 2.0, 0.025)]    # metal frame legs
    r, a, ok = cast(segs, legs, noise=0.01)
    assert find_blobs(r, a, ok) == []


def test_person_sitting_against_a_wall_is_still_a_contact():
    r, a, ok = cast(ROOM, [(3.78, 0.0, 0.2)], noise=0.005)   # back against the wall at x = 4
    blobs = find_blobs(r, a, ok)                               # the body stands out in front of it
    assert len(blobs) == 1 and abs(blobs[0][0] - 3.75) < 0.15


def test_structure_extent_separates_panel_end_from_person():
    res = 0.05
    occ = np.zeros((120, 120), bool)                  # 6 x 6 m, origin (0, 0)
    occ[60, 20:60] = True                             # panel from x=1.0 to 3.0 at y=3.0
    occ[[29, 29, 30, 30, 31, 31], [89, 90, 89, 90, 89, 90]] = True   # person at (4.5, 1.5)
    assert structure_extent(occ, res, 0.0, 0.0, (2.95, 3.0)) > 1.5   # panel end: whole panel
    assert structure_extent(occ, res, 0.0, 0.0, (4.5, 1.5)) < 0.4


def test_tracker_confirms_persistent_contacts_only():
    tr = ContactTracker(min_hits=4, min_span=0.6)
    ready = []
    for k in range(6):
        ready += tr.add([(2.0 + 0.02 * k, 1.0, 0.3)], t=0.2 * k)
    assert len(ready) >= 1
    assert tr.promote(ready[0], extent=0.3) and ready[0].state == "look" and ready[0].id == 1
    assert len(tr.pending()) == 1
    # a one-scan blob is forgotten
    tr.add([(-3.0, 0.0, 0.3)], t=2.0)
    tr.add([], t=7.0)
    assert all(c.id > 0 or c.t_last > 2.0 for c in tr.items)
    # panel end -> 'wall', never looked at
    c2 = tr.items[0]
    tr2 = ContactTracker()
    assert not tr2.promote(c2, extent=1.4) and c2.state == "wall"
