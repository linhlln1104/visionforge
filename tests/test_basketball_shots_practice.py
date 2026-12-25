"""The shooting practice of basketball shots: what the net says, who threw a ball first seen in the
air, the place on the court, a close look at a drawn rim, and a run with the fake model of
``test_basketball_shots.py`` that writes the page (no weights are loaded)."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import PROJECTS_DIR, load_project_module
from test_basketball_shots import (
    BLUE,
    FPS,
    HEIGHT,
    RULES,
    WIDTH,
    YELLOW,
    flight,
    image_flight,
    make_config,
    shot_at,
    texture,
)

from core.config import load_config
from core.runner import run_pipeline
from core.video import VideoWriter

logic = load_project_module("basketball-shots")
log = load_project_module("basketball-shots", "logbook_page")
courts = load_project_module("basketball-shots", "court")
watch = load_project_module("basketball-shots", "rim_watch")
pages = load_project_module("basketball-shots", "practice_page")
project = load_project_module("basketball-shots", "pipeline")

CONFIG = PROJECTS_DIR / "basketball-shots" / "config-workout.yaml"
NET = logic.NetRules()


def only(points: list):
    (shot,) = logic.find_shots(points, RULES)
    return shot


# -- the ball in a long recording --------------------------------------------------------------


def test_the_ball_at_the_rim_is_not_a_fixed_thing_only_because_many_shots_pass_there():
    passes = [logic.Candidate(300 * k, 100, 100, 100, 100, 0.9) for k in range(20)]
    assert logic.static_candidates(passes, 6, 12).all()
    assert not logic.static_candidates(passes, 6, 12, window=150).any()
    fixed = [logic.Candidate(k, 100, 100, 100, 100, 0.9) for k in range(20)]
    assert logic.static_candidates(fixed, 6, 12, window=150).all()


# -- the net -----------------------------------------------------------------------------------


def looks(moves_at: int | None, frames: int = 80, covered: range = range(0)) -> dict:
    """A striped net that is shifted by half a stripe from frame ``moves_at`` on."""
    still = np.tile(np.where(np.arange(26) // 2 % 2, 200, 60).astype(np.uint8), (25, 1))
    moved = np.roll(still, 2, axis=1)
    return {f: logic.NetLook(moved if moves_at is not None and f >= moves_at else still,
                             np.full(still.shape, f in covered)) for f in range(frames)}


def test_the_net_moves_or_stays_or_is_not_seen():
    assert logic.net_change(looks(40), 30, 36, NET) > 1
    assert logic.net_change(looks(None), 30, 36, NET) == 0
    assert logic.net_change(looks(40, covered=range(36, 80)), 30, 36, NET) is None
    assert logic.net_change({}, 30, 36, NET) is None


def test_one_bad_frame_does_not_move_the_net():
    seen = looks(None)
    seen[45] = looks(0)[45]
    assert logic.net_change(seen, 30, 36, NET) == 0


def test_the_curve_of_the_net_has_gaps_where_it_was_covered():
    curve = logic.net_curve(looks(40, covered=range(38, 40)), 30, 36, 41, NET)
    assert curve[:2] == [0.0, 0.0] and curve[2:4] == [None, None] and min(curve[4:]) > 1


@pytest.mark.parametrize(("u", "change", "result"), [
    (0.5, 0.5, logic.MADE),       # through the rim, the net moved
    (0.5, 0.05, logic.MISSED),    # fell in front of the net
    (0.5, None, logic.MADE),      # the net was hidden: the path decides
    (0.0, 0.5, logic.MADE),       # at the edge: the net tells
    (0.0, 0.05, logic.MISSED),
    (1.4, 0.5, logic.MADE),       # came out beside the net it swung to the side
    (2.6, 0.5, logic.MISSED),     # far away: it was something else that moved the net
])
def test_the_net_decides(u: float, change: float | None, result: str):
    shot = only(shot_at(u))
    logic.settle(shot, change, NET)
    assert shot.result == result and shot.net == change


def test_the_page_says_what_the_net_did():
    front, through, lost = only(shot_at(0.5)), only(shot_at(0.5)), \
        only(flight(0, 30, (-6.0, 4.0), (0.5, 0.0), 4.0)[:-2])
    for shot, change in ((front, 0.05), (through, 0.5), (lost, 0.05)):
        logic.settle(shot, change, NET)
    assert log.why(front) == "It fell in front of or behind the net, which did not move"
    assert log.why(through) == "It went through the net, which moved"
    assert log.why(lost) == "It was lost at the rim, and the net did not move"
    assert log.doubt(front, RULES, FPS) == log.doubt(through, RULES, FPS) == ""
    through.net = 0.22
    assert log.doubt(through, RULES, FPS) == "The net moved only a little"


# -- one shot, or none -------------------------------------------------------------------------


def test_a_ball_that_dances_on_the_rim_is_one_shot():
    first, second, later = (only(shot_at(u, t)) for u, t in ((1.9, 0), (0.5, 20), (1.9, 200)))
    first.decided, second.arrival = 32, 40
    joined = logic.join_attempts([first, second, later], 18)
    assert [s.result for s in joined] == [logic.MADE, logic.MISSED]
    assert [s.number for s in joined] == [1, 2]
    assert "after a bounce" in joined[0].reason
    assert [p.frame for p in joined[0].points] == sorted({p.frame for p in joined[0].points})


def test_what_never_was_a_ball_is_no_shot_unless_the_net_moved():
    ghost, close, ball = (only(shot_at(1.9)) for _ in range(3))
    for point in ghost.points:
        point.seen = False
    close.points[-1].size = 1.6
    ball.points[-1].size = 0.5
    assert not logic.at_the_rim(ghost, 1.0) and not logic.at_the_rim(close, 1.0)
    assert logic.at_the_rim(ball, 1.0)
    logic.settle(ghost, 0.5, NET)
    ghost.reason = logic.NET_MOVED
    assert logic.at_the_rim(ghost, 1.0)


# -- the shooter -------------------------------------------------------------------------------


def test_a_ball_fits_only_somebody_as_far_away_as_it_is():
    boxes = np.array([[0, 0, 40, 160], [0, 0, 120, 400]])
    assert logic.fits_hands(20, boxes, (0.07, 0.25)).tolist() == [True, False]
    assert logic.fits_hands(0, boxes, (0.07, 0.25)).tolist() == [True, True]  # size unknown


def thrown(first: int) -> list:
    """A ball thrown at (100, 200) on frame 0, seen from frame ``first`` on."""
    return [logic.Observation(t, 100 + 6 * t, 200 - 14 * t + 0.4 * t * t, 0, 0)
            for t in range(first, 30)]


def test_a_ball_first_seen_in_the_air_is_followed_back_to_the_hands():
    people = {f: {1: (90, 195, 130, 380), 2: (300, 150, 340, 330)} for f in range(-30, 30)}
    frame, person = logic.trace_back(thrown(12), people, 25, 24, (0.07, 0.25), error=5)
    assert person == 1 and -2 <= frame <= 1
    assert logic.trace_back(thrown(12), people, 25, 6, (0.07, 0.25), error=5) is None  # too far
    assert logic.trace_back(thrown(12), people, 90, 24, (0.07, 0.25), error=5) is None  # too big
    assert logic.trace_back(thrown(26), people, 25, 40, (0.07, 0.25), error=5) is None  # too short
    straight = [logic.Observation(t, 100 + 6 * t, 200, 0, 0) for t in range(12, 30)]
    assert logic.trace_back(straight, people, 25, 24, (0.07, 0.25), error=5) is None  # not falling


# -- the court ---------------------------------------------------------------------------------


def court(**extra) -> dict:
    """The floor seen straight from above, 40 pixels to the metre, the hoop at the top."""
    return {"points": [{"image": [40 * x, 360 - 40 * y], "floor": [x, y]}
                       for x, y in ((0, 0), (16, 0), (16, 9), (0, 9))],
            "hoop": [8, 6], "area": [0, 0, 16, 9], **extra}


def test_a_point_of_the_picture_becomes_metres():
    plan = courts.Court(courts.CourtConfig(**court()), WIDTH, HEIGHT)
    assert plan.place(320, 320) == pytest.approx((8, 1))
    assert plan.distance((8, 1)) == pytest.approx(5)
    assert plan.place(320, 400) is None  # outside the area


@pytest.mark.parametrize("wrong", [{"area": [16, 0, 0, 9]}, {"bands": [5.5, 2.5]}, {"bands": []}])
def test_the_court_is_checked(wrong: dict):
    with pytest.raises(ValueError):
        courts.CourtConfig(**court(**wrong))


def test_a_jump_does_not_move_the_feet_away():
    ground, air = (100, 100, 140, 300), (110, 60, 150, 260)
    assert courts.standing([ground, air], WIDTH, HEIGHT) == (130, 300)
    assert courts.standing([], WIDTH, HEIGHT) is None
    assert courts.standing([(100, 100, 140, 359)], WIDTH, HEIGHT) is None  # feet not in the picture
    assert courts.standing([(0, 100, 40, 300)], WIDTH, HEIGHT) is None     # cut off at the side


def test_a_court_needs_a_camera_that_stands_still(tmp_path: Path):
    with pytest.raises(ValueError, match="stands still"):
        make_config(project, tmp_path, court=court())


# -- a close look at the rim -------------------------------------------------------------------


HOOP = np.array([[300.0, 120.0], [340.0, 120.0]])


def test_a_moving_spot_as_large_as_the_ball_is_found_and_a_player_is_not():
    background = texture(3, (HEIGHT, WIDTH))
    eye = watch.RimWatch(FPS)
    nobody = np.empty((0, 4))
    for _ in range(60):
        assert eye.balls(background, HOOP, nobody) == []
    ball = cv2.circle(background.copy(), (270, 90), 10, YELLOW, -1)
    (spot,) = eye.balls(ball, HOOP, nobody)
    assert (spot.x, spot.y) == pytest.approx((270, 90), abs=2)
    assert spot.size == pytest.approx(21, abs=5)
    assert eye.balls(ball, HOOP, np.array([[250, 70, 290, 200]])) == []
    large = cv2.circle(background.copy(), (270, 90), 34, YELLOW, -1)
    assert eye.balls(large, HOOP, nobody) == []
    eye.forget()
    assert eye.balls(ball, HOOP, nobody) == []


def test_the_look_at_the_net_knows_what_is_covered():
    frame = texture(3, (HEIGHT, WIDTH))
    eye = watch.RimWatch(FPS)
    free, half, all_of_it = (eye.net(frame, HOOP, np.array(boxes, dtype=float).reshape(-1, 4))
                             for boxes in ([], [[320, 100, 400, 300]], [[280, 100, 360, 300]]))
    assert not free.covered.any() and all_of_it.covered.all()
    assert half.covered.mean() == pytest.approx(0.5, abs=0.08)
    assert free.picture.shape == free.covered.shape


# -- the run -----------------------------------------------------------------------------------


FRAMES = 330
BALL = {**image_flight(50, 80, (105, 180), (320, 140), 130),       # through the net, which swings
        **{t: (320, 140 + 6 * (t - 80)) for t in range(81, 90)},
        **image_flight(140, 170, (105, 180), (320, 140), 130),     # the same path, the net is still
        **{t: (320, 140 + 6 * (t - 170)) for t in range(171, 180)},
        **image_flight(270, 300, (105, 180), (362, 140), 130)}     # beside the rim


def write_practice(path: Path) -> None:
    background = texture(3, (HEIGHT, WIDTH))
    path.parent.mkdir(parents=True, exist_ok=True)
    with VideoWriter(path, fps=FPS, crf=16) as writer:
        for index in range(FRAMES):
            frame = background.copy()
            cv2.rectangle(frame, (80, 160), (130, 300), BLUE, -1)
            swing = 4 if 82 <= index < 110 else 0
            cv2.rectangle(frame, (298, 122), (342, 172), (40, 40, 40), -1)
            for x in range(300, 340, 8):
                cv2.line(frame, (x, 124), (x + swing, 170), (230, 230, 230), 3)
            cv2.line(frame, (300, 120), (340, 120), (0, 80, 255), 3)
            if index in BALL:
                x, y = BALL[index]
                cv2.circle(frame, (round(x), round(y)), 7, YELLOW, -1)
            writer.write(frame)


def page_data(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    found = re.search(r'const DATA=(\{.*?\}), CLIP="([^"]*)";', text)
    assert found[2]  # the video is in the page
    return json.loads(found[1])


@pytest.fixture(scope="module")
def practice(tmp_path_factory):
    config = make_config(
        project, tmp_path_factory.mktemp("practice"), camera={"compensate": False},
        rim_tracking={"follow": False}, rim_watch={"net": True, "ball": True}, court=court(),
        render={"second_pass": False}, practice={"title": "Monday", "goal": 5, "rest_s": 3})
    write_practice(config.source)
    return run_pipeline(project.BasketballShotsPipeline(config), config.source,
                        config.output_dir)


def test_two_shots_with_the_same_path_are_told_apart_by_the_net(practice):
    assert [s["result"] for s in practice.summary["shots"]] == ["made", "missed", "missed"]
    with practice.extras["shots"].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert float(rows[0]["net"]) > 0.2 > float(rows[1]["net"])
    assert rows[1]["reason"].startswith("fell in front of or behind the net")
    assert float(rows[0]["floor_x_m"]) == pytest.approx(105 / 40, abs=0.2)
    assert float(rows[0]["distance_m"]) == pytest.approx(np.hypot(8 - 105 / 40, 6 - 1.5), abs=0.3)


def test_the_run_writes_the_page_of_the_practice(practice):
    path = practice.extras["practice"]
    assert path.name == "shots_practice.html" and "logbook" not in practice.extras
    data = page_data(path)
    assert (data["title"], data["goal"], data["rest"]) == ("Monday", 5, 3)
    assert data["parts"] == [[0, pytest.approx(FRAMES / FPS), 0]] and data["fps"] == FPS
    assert data["rim"] == [[300, 120], [340, 120]] and data["court"]["hoop"] == [8, 6]
    made, front, wide = data["shots"]
    assert [s["side"] for s in data["shots"]] == ["", "in front or behind", "right"]
    for shot in data["shots"]:
        assert shot["from"] <= shot["at"] <= shot["rim"] <= shot["to"] < FRAMES
        assert all(shot["photos"]) and len(shot["photos"]) == 3
        assert shot["place"] == pytest.approx([2.6, 1.5], abs=0.2)
        assert shot["feet"] == pytest.approx([105, 300], abs=3)
        assert all(len(p) == 4 for p in shot["path"])
    assert max(v or 0 for v in made["curve"]) > data["moved"] > max(v or 0 for v in front["curve"])
    assert made["curveFrom"] <= made["at"] and wide["no"] == 3
    text = path.read_text(encoding="utf-8")
    assert "/*DATA*/" not in text and "/*THEME*/" not in text


def test_the_practice_without_a_court_or_a_shot(tmp_path: Path):
    config = make_config(project, tmp_path, practice={}, render={"second_pass": False})
    config = config.model_copy(update={"rims": []})
    write_practice(config.source)
    result = run_pipeline(project.BasketballShotsPipeline(config), config.source,
                          config.output_dir, max_frames=30)
    data = page_data(result.extras["practice"])
    assert data["shots"] == [] and data["court"] is None and data["rim"] is None
    header = result.extras["shots"].read_text(encoding="utf-8").strip().split(",")
    assert header[-5:] == list(pages.SHOT_COLUMNS)


def test_a_large_video_goes_next_to_the_page(tmp_path: Path):
    config = make_config(project, tmp_path, practice={"embed_mb": 0},
                         render={"second_pass": False})
    write_practice(config.source)
    result = run_pipeline(project.BasketballShotsPipeline(config), config.source,
                          config.output_dir, max_frames=20)
    assert result.extras["practice video"].is_file()


def test_the_config_of_the_sample():
    config = load_config(CONFIG, project.BasketballShotsConfig)
    assert config.source.is_file() and config.source.stat().st_size < 10e6
    assert config.page is None and not config.rim_tracking.follow and config.rim_watch.net
    assert "CC BY-NC-SA 4.0" in config.practice.note
    own = pages.for_own_video(config.practice)
    assert own.note == "" and own.goal == config.practice.goal
    assert pages.for_own_video(None) is None
    plan = courts.Court(config.court, 848, 608)  # corners of the painted court
    for point in config.court.points:
        found = plan.matrix @ np.array([*point.image, 1.0])
        assert found[:2] / found[2] == pytest.approx(point.floor, abs=0.15)
