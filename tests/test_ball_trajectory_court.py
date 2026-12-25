"""The court in metres (projects/ball-trajectory/court.py): painted lines are found again while the
camera moves, on drawn courts, and the page turns pictures into places."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import PROJECTS_DIR, load_project_module
from pydantic import ValidationError
from test_ball_trajectory_page import page_data, run

from core.video import VideoWriter

court = load_project_module("ball-trajectory", "court")
NODE = shutil.which("node")
NOBODY = np.empty((0, 4))
FLOOR = np.float32([(0, 0), (9, 0), (9, 12), (0, 12)])
SEEN = np.float32([(440, 200), (850, 205), (1040, 600), (160, 570)])


def view(shift=0.0) -> np.ndarray:
    """Floor -> picture; the camera turns and tilts with ``shift``."""
    moved = SEEN + np.float32([(shift, shift / 2), (1.1 * shift, shift / 2),
                               (1.3 * shift, 0.8 * shift), (1.2 * shift, 0.7 * shift)])
    return cv2.getPerspectiveTransform(FLOOR, moved.astype(np.float32)).astype(float)


def picture(h: np.ndarray, tape: bool = True) -> np.ndarray:
    image = np.full((720, 1280, 3), (120, 160, 190), np.uint8)
    for a, b in [((0, y), (9, y)) for y in (0, 6, 9, 12, 18)] + [((x, 0), (x, 18)) for x in (0, 9)]:
        points = court.project(h, np.linspace(a, b, 60))
        cv2.polylines(image, [np.round(points * 16).astype(np.int32)], False, (245, 245, 245), 3,
                      cv2.LINE_AA, 4)
    if tape:  # the net, bright and nearly parallel to a line
        cv2.line(image, (200, 318), (1100, 330), (250, 250, 250), 5, cv2.LINE_AA)
    return image


def fit(**changes):
    points = [tuple(p) for p in (SEEN / (1280, 720)).tolist()]
    return court.CourtFit(**{"points": points, **changes})


def error(h, truth) -> float:
    """The largest distance in pixels over the visible part of the court."""
    spots = [(x, y) for x in (0, 4.5, 9) for y in (0, 6, 9, 12)]
    away = court.project(h, spots) - court.project(truth, spots)
    return float(np.linalg.norm(away, axis=1).max())


def test_the_lines_are_followed_and_no_movement_is_needed():
    tracker = court.CourtTracker(court.CourtConfig(fits=[fit()]), 30.0)
    for index in range(40):
        truth = view(4.0 * index)  # up to 5 pixels per picture, and the tracker is told "still"
        found = tracker.update(picture(truth), index, np.eye(3), 0, NOBODY)
        assert found is not None and error(found, truth) < 1.5, index
    assert {2, 3, 5, 6} <= set(tracker.seen)


def test_a_rough_mark_is_pulled_onto_the_lines():
    rough = SEEN + np.float32([(4, -3), (-3, 4), (3, 3), (-4, 3)])
    marked = fit(points=[tuple(p) for p in (rough / (1280, 720)).tolist()])
    tracker = court.CourtTracker(court.CourtConfig(fits=[marked]), 30.0)
    assert error(tracker.update(picture(view()), 0, np.eye(3), 0, NOBODY), view()) < 1.5


def test_without_lines_the_camera_movement_holds_for_a_while_only():
    tracker = court.CourtTracker(court.CourtConfig(fits=[fit()], hold_s=0.2), 30.0)
    tracker.update(picture(view()), 0, np.eye(3), 0, NOBODY)
    blank = np.full((720, 1280, 3), 120, np.uint8)
    move = np.array([[1, 0, 9.0], [0, 1, 0], [0, 0, 1]])  # picture -> first picture
    held = tracker.update(blank, 1, move, 0, NOBODY)
    assert court.project(held, [(0, 0)])[0] == pytest.approx(SEEN[0] - (9, 0), abs=1.5)
    results = [tracker.update(blank, k, move, 0, NOBODY) for k in range(2, 12)]
    assert results[4] is not None and results[5] is None and results[-1] is None


def test_a_new_shot_needs_its_own_mark():
    tracker = court.CourtTracker(court.CourtConfig(fits=[fit(time_s=0.1)]), 30.0)
    image = picture(view())
    found = [tracker.update(image, k, np.eye(3), int(k >= 6), NOBODY) is not None
             for k in range(9)]
    assert found == [False] * 3 + [True] * 3 + [False] * 3


def test_points_in_the_wrong_order_are_refused():
    points = fit().points
    with pytest.raises(ValidationError, match="far left"):
        court.CourtFit(points=points[::-1])


def test_the_page_gets_the_court_of_every_picture(tmp_path: Path):
    source = tmp_path / "court.mp4"
    with VideoWriter(source, fps=30, crf=12) as writer:
        for _ in range(8):
            writer.write(picture(view()))
    setup = {"fits": [fit(time_s=0.1).model_dump()]}
    still = {"compensate": False}  # a drawn hall has too few corners to follow
    data = page_data(run(tmp_path, source, camera=still, page={"court": setup})
                     .extras["rally review"])
    assert (data["court"]["width"], data["court"]["length"]) == (9, 18)
    views = data["court"]["views"]
    assert views[:3] == [0, 0, 0]
    assert error(np.reshape(views[5], (3, 3)), view()) < 2
    assert page_data(run(tmp_path, source, page={}).extras["rally review"])["court"] is None


@pytest.mark.skipif(NODE is None, reason="node runs the page's own code")
def test_the_page_says_where_somebody_stands(tmp_path: Path):
    text = (PROJECTS_DIR / "ball-trajectory" / "rally.html").read_text(encoding="utf-8")
    camera = re.search(r"/\* ---- the camera moves.*?(?=/\* everybody within reach)", text, re.S)[0]
    floor = re.search(r"/\* ---- the floor in metres.*?(?=function plan)", text, re.S)[0]
    h = view()
    left, right = court.project(h, [(2, 11)])[0], court.project(h, [(1, 8)])[0]
    boxes = [[float(x - 20), float(y - 90), float(x + 20), float(y)] for x, y in (left, right)]
    cut = [100, 500, 200, 720]
    data = {"height": 720, "views": [0] * 5,
            "people": {str(k): {"from": 0, "box": [b] * 5} for k, b in enumerate([*boxes, cut])},
            "court": {"width": 9, "length": 18, "views": [h.ravel().tolist()] * 4 + [0]}}
    script = tmp_path / "floor.js"
    script.write_text(f"const DATA={json.dumps(data)};{camera}{floor}"
                      "console.log(JSON.stringify([floor(0,2),floor(1,2),floor(2,2),floor(0,4),"
                      "placeText(floor(0,2)),zone([8,17]),zone([4,17]),zone([8,1]),zone([-1,3])]))",
                      encoding="utf-8")
    near, far, feet_cut, no_court, words, *zones = json.loads(subprocess.run(
        [NODE, str(script)], capture_output=True, text=True, check=True, encoding="utf-8").stdout)
    assert near == pytest.approx([2, 11], abs=0.02) and far == pytest.approx([1, 8], abs=0.02)
    assert feet_cut is None and no_court is None
    assert words == "position 4, 2.0 m from the net"
    assert zones == [1, 6, 5, None]  # behind on the right is 1 for the near team, 5 for the far one
