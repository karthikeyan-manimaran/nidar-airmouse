"""Room-to-turn helpers of explore_node: the wall direction used to square the X frame up to the walls
when there is no room for a full turn (1.0 m corridors)."""
import math

import numpy as np

from nidar_nav.explore_node import local_wall_dir


def _scan(walls, yaw_deg, n=720, noise=0.01, rmax=1.2, seed=0):
    """Ray-cast wall segments (x0, y0, x1, y1) from the origin; drone yawed by yaw_deg -> body-frame points."""
    rng = np.random.default_rng(seed)
    th = math.radians(yaw_deg)
    out = []
    for ang in np.linspace(-math.pi, math.pi, n, endpoint=False):
        d = np.array([math.cos(ang + th), math.sin(ang + th)])
        best = None
        for x0, y0, x1, y1 in walls:
            e = np.array([x1 - x0, y1 - y0])
            M = np.array([d, -e]).T
            if abs(np.linalg.det(M)) < 1e-9:
                continue
            t, u = np.linalg.solve(M, np.array([x0, y0]))
            if t > 0 and 0 <= u <= 1 and (best is None or t < best):
                best = t
        if best is not None and best < rmax:
            r = best + rng.normal(0, noise)
            out.append((r * math.cos(ang), r * math.sin(ang)))
    return np.array(out)


CORRIDOR = [(-3, 0.5, 3, 0.5), (-3, -0.5, 3, -0.5)]
T_JUNCTION = [(-3, 0.5, -0.5, 0.5), (0.5, 0.5, 0.5, 3), (-0.5, 0.5, -0.5, 3), (-3, -0.5, 3, -0.5)]


def test_wall_direction_in_corridor_and_junction():
    for walls in (CORRIDOR, T_JUNCTION):
        for yaw in (0, 12, -25, 38, 90, 135):
            wd = local_wall_dir(_scan(walls, yaw, seed=yaw % 7))
            expect = (-yaw + 45) % 90 - 45                     # turn by this to square up
            assert wd is not None
            assert abs(math.degrees(wd) - expect) < 2.0, (walls is CORRIDOR, yaw, math.degrees(wd))


def test_wall_direction_needs_walls():
    assert local_wall_dir(None) is None
    assert local_wall_dir(np.zeros((3, 2))) is None
    rng = np.random.default_rng(3)
    blob = rng.uniform(-1.0, 1.0, (400, 2))                    # clutter: no single direction
    assert local_wall_dir(blob) is None


def _corridor_pts(width=0.99, offset=0.0, yaw_deg=0.0, length=6.0):
    """Lidar points (body frame) of two straight walls of a corridor along the drone's +x (rotated by
    -yaw: the drone flies with heading yaw_deg relative to the corridor), drone offset sideways."""
    xs = np.arange(-length / 2, length / 2, 0.02)
    pts = np.concatenate([np.c_[xs, np.full_like(xs, width / 2 - offset)],
                          np.c_[xs, np.full_like(xs, -width / 2 - offset)]])
    a = math.radians(-yaw_deg)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return pts @ R.T


def test_x_frame_shape_flies_a_1m_corridor_squared_up_but_not_at_45_deg():
    """Braking with the X-frame shape (props 0.30 m sideways squared up): a 0.99 m corridor is
    passable 8 cm off-centre; the old 0.42 m circle (and the frame at 45 deg) is not."""
    from nidar_nav.reactive import ReactiveParams, reactive_filter, shape_clearance
    shape = ReactiveParams(r_swept=0.42, stop_margin=0.25, rep_speed=0.0, motor_xy=0.177, prop_r=0.127)
    circle = ReactiveParams(r_swept=0.42, stop_margin=0.25, rep_speed=0.0)
    pts = _corridor_pts(offset=0.08)
    vx, vy, info = reactive_filter((0.3, 0.0), pts, shape, vmax=0.3)
    assert math.hypot(vx, vy) > 0.29 and not info["limited"], info
    assert 0.05 < info["min_clear"] < 0.09                  # 0.495 - 0.08 - 0.304 - 0.043 margin = 0.068
    vx, vy, info = reactive_filter((0.3, 0.0), pts, circle, vmax=0.3)
    assert info["min_clear"] < 0                             # the circle already "touches" the wall
    # at 45 deg the props reach 0.377 m sideways: 8 cm off-centre they are inside the margin
    pts45 = _corridor_pts(offset=0.08, yaw_deg=45.0)
    assert shape_clearance(pts45, shape).min() < 0
    # walking into a wall ahead still brakes to a stop before it
    wall = np.c_[np.full(50, 0.60), np.linspace(-0.5, 0.5, 50)]
    vx, vy, info = reactive_filter((0.3, 0.0), wall, shape, vmax=0.3)
    assert math.hypot(vx, vy) < 0.01 and info["limited"]


def test_x_frame_shape_off_is_the_old_circle():
    from nidar_nav.reactive import ReactiveParams, shape_clearance
    pts = np.array([[1.0, 0.0], [0.0, -0.5]])
    assert np.allclose(shape_clearance(pts, ReactiveParams(r_swept=0.44)), [0.56, 0.06])
