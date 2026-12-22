"""Model-free checks of the scoring maths and the polygon clean-up. pytest test_metrics.py"""

import numpy as np
from clouds import register, rotation_z, transform
from metrics import area, match, summarise
from plan import simplify

SQUARE = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0]])


def test_area_and_exact_match() -> None:
    assert area(SQUARE) == 12.0
    pairs, main = match(SQUARE, SQUARE)
    assert main == 4 and pairs == [(0, 0), (1, 1), (2, 2), (3, 3)]


def test_short_walls_are_not_counted_and_far_walls_do_not_match() -> None:
    narrow = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 0.8], [0.0, 0.8]])
    assert match(narrow, narrow)[1] == 2
    pairs, main = match(SQUARE, SQUARE + [0.0, 1.0])
    assert main == 4 and {i for i, _ in pairs} == {1, 3}


def test_one_factor_and_one_known_length_remove_a_pure_scale_error() -> None:
    truth = np.array([4.0, 3.0, 4.0, 3.0])
    result = summarise(truth, 1.25 * truth, 12.0, 12.0 * 1.25**2, fit=0.8)
    assert np.allclose(result["raw"], 0.25)
    assert np.allclose(result["shape"], 0) and np.allclose(result["known"], 0)
    assert np.isclose(result["area_raw"], 0.5625) and np.isclose(result["area_known"], 0)
    assert len(result["known"]) == 3 and len(result["known_every_choice"]) == 12


def test_no_matched_wall() -> None:
    result = summarise(np.array([]), np.array([]), 12.0, 6.0, fit=1.0)
    assert not len(result["raw"]) and np.isclose(result["area_raw"], 0.5)


def test_simplify_removes_a_short_jog() -> None:
    jog = np.array([[0, 0], [2, 0], [2, 0.1], [4, 0.1], [4, 3], [0, 3]], float)
    corners = simplify(jog, 0.3)
    assert len(corners) == 4
    assert np.isclose(area(corners), 12.0, atol=0.25)


def test_register_recovers_scale_turn_and_shift() -> None:
    rng = np.random.default_rng(0)
    # An L-shaped room, so that the yaw is unambiguous.
    outline = np.array([[0, 0], [5, 0], [5, 2], [3, 2], [3, 4], [0, 4]], float)
    ends = np.roll(outline, -1, 0)
    wall = rng.integers(0, len(outline), 20000)
    xy = outline[wall] + rng.random((20000, 1)) * (ends[wall] - outline[wall])
    room = np.c_[xy, rng.random(20000) * 2.4]
    floor = np.c_[rng.random((4000, 2)) * [3, 4], np.zeros(4000)]
    truth = np.concatenate([room, floor])
    moved = (truth @ rotation_z(1.0).T + [2.0, -1.0, 0.0]) / 1.2
    pose = register(moved, truth, scales=np.arange(0.9, 1.5, 0.05))
    assert abs(pose["scale"] - 1.2) < 0.01
    assert np.median(np.linalg.norm(transform(moved, pose) - truth, axis=1)) < 0.03
