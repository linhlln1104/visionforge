"""A whole training of the exercise counter: what is measured on a stick figure, what makes a set
and what does not, and a run with a fake pose model that writes the page (no weights are loaded)."""

from __future__ import annotations

import base64
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import supervision as sv
from conftest import PROJECTS_DIR, load_project_module

from core.config import load_config
from core.models import KEYPOINTS
from core.runner import run_pipeline
from core.video import VideoWriter

logic = load_project_module("exercise-counter")
workout = load_project_module("exercise-counter", "workout")
session = load_project_module("exercise-counter", "session")
pages = load_project_module("exercise-counter", "session_page")

FPS = 10.0
CONFIG = PROJECTS_DIR / "exercise-counter" / "config-workout.yaml"
RULES = {name: rule.rule()
         for name, rule in load_config(CONFIG, session.WorkoutConfig).exercises.items()}


def figure(knee: float = 178.0, feet: float = 30.0, arm: float = 5.0, x: float = 160.0,
           y: float = 220.0) -> np.ndarray:
    """Somebody who stands and bends the knees (degrees), the ankles ``feet`` apart, the straight
    arms lifted sideways by ``arm`` degrees. The upper body is 60 long, thigh and shank 40."""
    joints = np.zeros((17, 3))
    joints[:, 2] = 0.9
    half = np.radians(knee / 2)
    hip = y - 80 * np.sin(half)
    for k, side in enumerate((1, -1)):       # the left side is on the right of the picture
        away = x + side * 10
        ankle = x + side * feet / 2
        joints[5 + k, :2] = away, hip - 60
        lift = np.radians(arm)
        for joint, reach in ((7, 25), (9, 50)):
            joints[joint + k, :2] = (away + side * reach * np.sin(lift),
                                     hip - 60 + reach * np.cos(lift))
        joints[11 + k, :2] = away, hip
        joints[15 + k, :2] = ankle, y
        # The knee lies off the line from hip to ankle, by as much as the angle says.
        across = np.hypot(ankle - away, y - hip)
        off = across / 2 / np.tan(half) if knee < 180 else 0.0
        unit = np.array([ankle - away, y - hip]) / across
        joints[13 + k, :2] = (np.array([away, hip]) + unit * across / 2
                              + np.array([-unit[1], unit[0]]) * off)
    joints[:5, :2] = x, hip - 80
    return joints


def dips(n: int, bottom: float = 90.0, length: int = 16, rest: int = 4, top: float = 178.0
         ) -> list[float]:
    """The knee during ``n`` squats."""
    one = bottom + (top - bottom) * (1 + np.cos(np.linspace(0, 2 * np.pi, length, False))) / 2
    return [*(list(one) + [top] * rest) * n]


def stand(seconds: float) -> list[float]:
    return [178.0] * round(seconds * FPS)


def sets_of(poses: list[np.ndarray], rules=RULES, **settings) -> list:
    return workout.find_sets(workout.features(np.stack(poses), FPS), rules, FPS, **settings)


def squats(knees: list[float], **body) -> list:
    return sets_of([figure(knee, **body) for knee in knees])


# ---------------------------------------------------------------- what is measured


def test_angles_and_places_do_not_depend_on_the_distance_to_the_camera():
    pose = figure(knee=100, feet=60, arm=90)
    near = pose * [2.0, 2.0, 1.0]
    for joints in (pose, near):
        seen = workout.features(np.stack([joints] * 30), FPS)
        assert seen["knee"][15] == pytest.approx([100, 100], abs=0.1)
        assert seen["shoulder"][15] == pytest.approx([90, 90], abs=0.1)
        assert seen["elbow"][15] == pytest.approx([180, 180], abs=0.1)
        assert seen["feet"][15] == pytest.approx(1.0)
        assert seen["hands"][15] == pytest.approx((20 + 100) / 60)
        assert seen["hand"][15] == pytest.approx([0, 0], abs=1e-6)
        assert seen["lean"][15] == pytest.approx(0, abs=1e-6)


def test_somebody_who_lies_leans_ninety_degrees():
    pose = figure()
    pose[:, :2] = pose[:, 1::-1]             # turned by a quarter
    assert workout.features(np.stack([pose] * 9), FPS)["lean"][4] == pytest.approx(90, abs=0.1)


def test_a_joint_hidden_for_a_moment_is_filled_in_and_for_long_it_is_not():
    poses = np.stack([figure()] * 60)
    poses[10:14, 13, 2] = 0.1
    poses[30:50, 13, 2] = 0.1
    left, right = workout.features(poses, FPS)["knee"].T
    assert np.isfinite(left[5:20]).all() and np.isnan(left[33:47]).all()
    assert np.isfinite(right).all()
    one = workout.one_side(np.stack([left, right], axis=1), "")
    assert np.isfinite(one).all()            # the other side is still there


def test_nobody_in_the_whole_recording():
    empty = np.full((40, 17, 3), np.nan)
    assert workout.find_sets(workout.features(empty, FPS), RULES, FPS) == []


def test_turning_points_are_at_least_so_far_apart():
    signal = np.array([0, 5, 10, 8, 10.5, 2, 1, 1.5, 9, np.nan, 12, 11], dtype=float)
    assert workout.swings(signal, 5) == [(0, -1), (4, 1), (6, -1), (10, 1)]
    assert workout.swings(signal, 50) == []


def test_who_trains():
    boxes = np.array([[0, 0, 50, 100], [100, 0, 160, 120]], dtype=float)
    scores = np.array([0.9, 0.9])
    assert workout.pick_person(boxes, scores, None) == 1
    assert workout.pick_person(boxes, scores, boxes[0]) == 0        # the one from before stays
    boxes[1, 2:] = 300, 300                                         # unless they are far smaller
    assert workout.pick_person(boxes, scores, boxes[0]) == 1
    assert workout.pick_person(np.zeros((0, 4)), np.zeros(0), None) is None


# ---------------------------------------------------------------- what makes a set


def test_a_set_of_squats():
    found, = squats(stand(3) + dips(8) + stand(3))
    assert (found.exercise, len(found.reps), found.maybe) == ("squat", 8, [])
    assert [rep.odd for rep in found.reps] == [""] * 8
    peaks = [rep.peak for rep in found.reps]
    assert np.diff(peaks) == pytest.approx([20] * 7, abs=1)
    assert found.reps[0].depth == pytest.approx(90, abs=6)          # the smoothing takes a little
    assert 30 <= found.start < peaks[0] < found.reps[0].end < peaks[1]


def test_somebody_who_goes_less_deep_is_counted_too():
    """The counter with fixed thresholds (config.yaml: 155 and 110 degrees) counts none."""
    knees = stand(2) + dips(6, bottom=125) + stand(2)
    old = logic.RepStateMachine(155, 110, FPS, 0.5)
    for index, knee in enumerate(knees):
        old.update(knee, index)
    assert old.count == 0
    found, = squats(knees)
    assert len(found.reps) == 6


def test_moving_about_between_the_sets_is_not_a_set():
    sit = dips(1, bottom=95, length=60)
    about = stand(2) + dips(1, 120) + stand(5) + sit + stand(1) + dips(1, 100, 10) + stand(6)
    old = logic.RepStateMachine(155, 110, FPS, 0.5)
    for index, knee in enumerate(about):
        old.update(knee, index)
    assert old.count == 2
    assert squats(about) == []
    found = squats(dips(5) + stand(4) + about + dips(5) + stand(2))
    assert [len(one.reps) for one in found] == [5, 5]


def test_a_long_pause_ends_a_set_and_a_short_one_does_not():
    assert [len(one.reps) for one in squats(dips(5) + stand(12) + dips(6) + stand(2))] == [5, 6]
    assert [len(one.reps) for one in squats(dips(5) + stand(2) + dips(6) + stand(2))] == [11]


def test_the_feet_tell_a_lunge_from_a_squat():
    knees = stand(2) + dips(5) + stand(2)
    assert squats(knees)[0].exercise == "squat"
    assert squats(knees, feet=100)[0].exercise == "lunge"


def test_arms_that_go_up_during_squats_are_not_lateral_raises():
    knees = stand(2) + dips(6) + stand(2)
    poses = [figure(knee, arm=5 + (178 - knee)) for knee in knees]
    found, = sets_of(poses)
    assert found.exercise == "squat"
    raised = [figure(178, arm=5 + (178 - knee)) for knee in knees]
    found, = sets_of(raised)
    assert (found.exercise, len(found.reps)) == ("lateral raise", 6)


def test_left_and_right_in_turn_are_one_set():
    rule = {"raise": workout.Rule("shoulder", "high", 45, "alternate")}
    lift = np.array(stand(2) + dips(6) + stand(2))
    poses = [figure() for _ in range(len(lift) + 10)]
    for k, knee in enumerate(lift):          # the right arm follows one second behind the left
        up = figure(arm=5 + 178 - knee)
        poses[k][[7, 9], :2] = up[[7, 9], :2]
        poses[k + 10][[8, 10], :2] = up[[8, 10], :2]
    found, = sets_of(poses, rule)
    assert [rep.side for rep in found.reps] == ["left", "right"] * 6
    assert found.side == ""


def test_what_is_worth_a_look():
    knees = stand(2) + dips(3) + dips(1, bottom=125) + dips(4) + stand(2)
    found, = squats(knees)
    assert [rep.odd for rep in found.reps] == ["", "", "", "shallow", "", "", "", ""]
    # One picture sequence with a wrong foot: the repetition stays, with a mark.
    knees = stand(2) + dips(8) + stand(2)
    poses = [figure(knee, feet=100 if 80 <= k < 96 else 30) for k, knee in enumerate(knees)]
    found, = sets_of(poses)
    assert [rep.odd for rep in found.reps].count("position") == 1 and len(found.reps) == 8


def test_who_stays_down_after_the_last_one_is_asked_about():
    down = dips(1)[:9]
    found, = squats(stand(2) + dips(6) + down + [down[-1]] * 80 + stand(2))
    assert len(found.reps) == 6
    assert [rep.odd for rep in found.maybe] == ["stayed"]
    assert 0 < found.maybe[0].peak - found.end < 20                 # not where it was deepest


def test_a_movement_cut_off_by_the_end_of_the_recording_does_not_count():
    found, = squats(stand(2) + dips(6) + dips(1)[:9])
    assert len(found.reps) == 6


def test_a_few_movements_need_an_even_beat():
    def row(*peaks: int) -> list:
        return [workout.Repetition(p - 5, p, p + 5, 90, 80, held=5) for p in peaks]

    assert workout.even(row(10, 30, 50, 70)) and not workout.even(row(10, 30, 65, 85))
    slower = row(10, 30, 52, 76, 104, 136, 172)                     # somebody tires
    assert workout.even(slower)
    assert not workout.even(row(10, 30, 90, 110, 170, 190, 260))


def test_getting_into_the_position_is_not_the_first_repetition():
    reps = [workout.Repetition(p - 5, p, p + 5, 90, 80) for p in (10, 60, 80, 100, 120)]
    assert [rep.peak for rep in workout.trim(reps)] == [60, 80, 100, 120]
    reps[0] = workout.Repetition(17, 22, 27, 90, 80)                # only a short wait
    assert len(workout.trim(reps)) == 5
    reps[0].swing = 200                                             # and far larger
    assert len(workout.trim(reps)) == 4


# ---------------------------------------------------------------- config


@pytest.mark.parametrize("wrong", [
    {"signal": "nose", "towards": "low", "swing": 10},
    {"signal": "knee", "towards": "low", "swing": 10, "rest": {"toes": [0, 1]}},
    {"signal": "knee", "towards": "low", "swing": 10, "far": {"lean": [50, 0]}},
    {"signal": "lean", "towards": "low", "swing": 10, "sides": "one"},
    {"signal": "knee", "towards": "low", "swing": 0},
])
def test_a_rule_is_checked(wrong: dict):
    with pytest.raises(ValueError):
        session.ExerciseRule.model_validate(wrong)


def test_the_config_of_the_sample():
    config = load_config(CONFIG, session.WorkoutConfig)
    assert len(config.exercises) == 10 and config.source.is_file()
    assert config.source.stat().st_size < 10e6
    assert "CC BY 4.0" in config.page.note
    assert pages.for_own_video(config.page).note == "" and pages.for_own_video(None) is None


# ---------------------------------------------------------------- the run


KNEES = stand(2) + dips(6) + stand(8) + dips(2) + dips(1, bottom=125) + dips(3) + stand(2)


class FakePose:
    """One person whose knee the picture tells: its brightness is the angle."""

    device = "cpu"

    def __init__(self, nobody: bool = False) -> None:
        self.nobody, self.calls = nobody, 0

    def predict(self, frame: np.ndarray) -> sv.Detections:
        self.calls += 1
        if self.nobody:
            return sv.Detections.empty()
        joints = figure(float(frame[:40, :40].mean()))[None].astype(np.float32)
        found = sv.Detections(xyxy=np.array([[120, 60, 200, 230]], dtype=np.float32),
                              confidence=np.array([0.9], dtype=np.float32),
                              class_id=np.array([0]))
        found.data[KEYPOINTS] = joints
        return found


def write_training(path: Path, repeat: int = 1) -> None:
    with VideoWriter(path, fps=FPS * repeat, crf=8) as writer:
        for knee in KNEES:
            frame = np.full((240, 320, 3), 60, dtype=np.uint8)
            frame[:60, :60] = round(knee)
            for _ in range(repeat):
                writer.write(frame)


def run(folder: Path, source: Path, model: FakePose | None = None, page: bool = True,
        **overrides):
    config = load_config(CONFIG, session.WorkoutConfig,
                         {"source": str(source), "output_dir": str(folder), **overrides})
    if not page:
        config = config.model_copy(update={"page": None})
    pipeline = session.WorkoutPipeline(config, segmenter=model or FakePose())
    return run_pipeline(pipeline, config.source, config.output_dir)


def page_data(path: Path) -> dict:
    found = re.search(r'^const DATA=(\{.*?\}), CLIP="([^"]*)";', path.read_text("utf-8"), re.M)
    return {**json.loads(found[1]), "clip": found[2]}


@pytest.fixture(scope="module")
def training(tmp_path_factory):
    folder = tmp_path_factory.mktemp("training")
    write_training(folder / "day.mp4")
    return run(folder / "out", folder / "day.mp4")


def test_the_run_finds_the_sets(training):
    assert training.frames == len(KNEES)
    assert [(row["exercise"], row["repetitions"], row["to_check"]) for row in training.table] \
        == [("squat", 6, 0), ("squat", 6, 1)]
    assert training.table[0]["start_s"] == pytest.approx(2.3, abs=0.3)
    assert training.summary["totals"] == {"sets": 2, "repetitions": 12, "to_check": 1}
    assert training.summary["person_seen_share"] == 1
    with training.extras["reps"].open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 12 and [row["check"] for row in rows].count("shallow") == 1


def test_the_page_of_the_training(training):
    text = training.extras["training"].read_text("utf-8")
    assert not any(mark in text for mark in ("/*DATA*/", "/*THEME*/", "/*PLAYER.JS*/", "/*CLIP*/"))
    data = page_data(training.extras["training"])
    assert data["parts"] == [[0, pytest.approx(len(KNEES) / FPS), 0]] and data["plan"] == 10
    first, second = data["sets"]
    assert len(first["reps"]) == 6 and all(rep["in"] and rep["photo"] for rep in first["reps"])
    assert [bool(rep["ask"]) for rep in second["reps"]].count(True) == 1
    for one in data["sets"]:
        assert one["low"] and one["signal"] == "knee" and one["rest"]
        curve, = one["curves"]
        for rep in one["reps"]:
            assert rep["a"] < rep["p"] < rep["b"]
            at = round((rep["p"] - one["from"]) / one["step"])
            assert curve[at] == min(curve[at - 3:at + 4])
    points = np.frombuffer(base64.b64decode(data["pose"]["points"]), "<u2").reshape(-1, 17, 2)
    assert len(points) == len(KNEES)
    assert points[0, 15] / 10 == pytest.approx(figure()[15, :2], abs=0.1)
    assert base64.b64decode(data["clip"])[4:8] == b"ftyp"


def test_a_faster_video_gives_the_same_times(training, tmp_path: Path):
    write_training(tmp_path / "fast.mp4", repeat=3)
    model = FakePose()
    result = run(tmp_path / "out", tmp_path / "fast.mp4", model, **{"sets.analyse_fps": FPS})
    assert model.calls == len(KNEES)         # a third of the pictures
    assert result.table == training.table


def test_nobody_in_the_picture_and_no_page(tmp_path: Path):
    write_training(tmp_path / "empty.mp4")
    result = run(tmp_path / "a", tmp_path / "empty.mp4", FakePose(nobody=True))
    assert result.table == [] and result.summary["person_seen_share"] == 0
    assert page_data(result.extras["training"])["sets"] == []
    assert result.extras["reps"].read_text("utf-8").startswith("set,exercise,repetition")
    result = run(tmp_path / "b", tmp_path / "empty.mp4", page=False)
    assert "training" not in result.extras and len(result.table) == 2


def test_a_large_video_goes_next_to_the_page(tmp_path: Path):
    write_training(tmp_path / "day.mp4")
    result = run(tmp_path / "out", tmp_path / "day.mp4", **{"page.embed_mb": 0})
    assert result.extras["training video"].is_file()
    assert page_data(result.extras["training"])["clip"] == "file:day_training.mp4"


def test_the_options_of_one_exercise_do_not_fit_a_training(monkeypatch, capsys):
    command = load_project_module("exercise-counter", "run")
    assert command.is_workout(CONFIG) and not command.is_workout(CONFIG.with_name("config.yaml"))
    monkeypatch.setattr(sys, "argv", ["run.py", "--config", str(CONFIG), "--exercise", "squat"])
    with pytest.raises(SystemExit):
        command.main()
    assert "the exercises are in the config" in capsys.readouterr().err


def test_every_doubt_has_a_question():
    source = (PROJECTS_DIR / "exercise-counter" / "workout.py").read_text("utf-8")
    assert set(re.findall(r'odd="(\w+)"', source)) == set(pages.DOUBTS)
