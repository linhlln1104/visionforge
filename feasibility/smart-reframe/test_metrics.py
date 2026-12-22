"""Model-free checks of the scoring maths and the path planner.

    python -m pytest feasibility/smart-reframe/test_metrics.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from metrics import bootstrap_interval, holds, iou, jitter, parse_crops  # noqa: E402
from reframe import (  # noqa: E402
    Params,
    best_path,
    crop_boxes,
    ease,
    frame_scores,
    grid,
    shot_starts,
)


def test_iou_counts_pixels_like_the_official_scorer() -> None:
    a = np.array([0, 0, 9, 9])
    assert iou(a, a) == 1.0
    assert np.isclose(iou(a, np.array([5, 0, 14, 9])), 50 / 150)
    assert iou(a, np.array([20, 0, 29, 9])) == 0.0


def test_parse_crops_clips_negative_values() -> None:
    assert parse_crops("-3,0,117,360\r\n5,0,125,360").tolist() == [
        [0, 0, 117, 360],
        [5, 0, 125, 360],
    ]


def test_jitter_ignores_the_jump_at_a_cut() -> None:
    path = np.array([0.2, 0.2, 0.2, 0.8, 0.8, 0.8])
    assert jitter(path, [0, 3]) == (0.0, 0.0, 0.0)
    assert jitter(path, [0])[0] > 0


def test_holds_and_crop_boxes() -> None:
    boxes = crop_boxes(np.array([0.0, 0.5, 1.0]), np.array([640, 360]), 1 / 3)
    assert boxes[:, 0].tolist() == [0, 260, 520]
    assert holds(boxes[1], 270, 370, 0) and not holds(boxes[1], 200, 300, 0)


def test_bootstrap_of_a_constant() -> None:
    assert bootstrap_interval(np.full(20, 0.1)) == (0.1, 0.1) or np.allclose(
        bootstrap_interval(np.full(20, 0.1)), 0.1
    )


def test_path_respects_speed_limit_and_move_cost() -> None:
    centres = grid(0.2)
    scores = np.zeros((60, len(centres)))
    scores[:30, 0] = 1.0
    scores[30:, -1] = 1.0
    path = best_path(scores, centres, max_step=0.03, cost=1.0)
    assert np.abs(np.diff(path)).max() <= 0.03 + 1e-9
    assert np.ptp(best_path(scores, centres, max_step=0.03, cost=1000.0)) == 0.0


def test_ease_keeps_a_still_path_still() -> None:
    assert np.allclose(ease(np.full(40, 0.4), 6.0), 0.4)


def test_shot_starts_needs_a_spike() -> None:
    change = np.full(60, 2.0)
    change[30] = 80.0
    assert shot_starts(change, Params()) == [0, 30]


def test_a_window_edge_through_a_face_costs_score() -> None:
    signals = {
        "size": np.array([1000, 500]),
        "change": np.zeros(1),
        "motion": np.zeros((1, 64)),
        "saliency": np.zeros((1, 64)),
        "boxes": np.zeros((0, 7)),
        "faces": np.array([[0, 450, 100, 550, 200, 0.9]]),
    }
    free = frame_scores(signals, 0.3, Params(split_face=0.0, centre=0.0))[0]
    priced = frame_scores(signals, 0.3, Params(split_face=2.0, centre=0.0))[0]
    halved = int(np.abs(grid(0.3) - 0.35).argmin())  # right edge at the middle of the face
    whole = int(np.abs(grid(0.3) - 0.5).argmin())
    assert priced[halved] < free[halved] - 1.5
    assert np.isclose(priced[whole], free[whole])
