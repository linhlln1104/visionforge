"""The training log of the exercise counter: which movements become records, why some did not
count, and the page written by a run with the fake pose model (no network weights are loaded)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from conftest import REPO_ROOT, load_project_module
from test_exercise_counter import (
    FPS,
    FRAMES,
    FakePose,
    count,
    cycles,
    jacks,
    write_synthetic_video,
)
from test_finder import page_data

from core.config import NULL, load_config
from core.runner import run_pipeline

logic = load_project_module("exercise-counter", "logic")
pages = load_project_module("exercise-counter", "logbook_page")
project = load_project_module("exercise-counter", "pipeline")

CONFIG = REPO_ROOT / "projects/exercise-counter/config.yaml"
SQUAT = project.ExercisePreset(joints=("hip", "knee", "ankle"), extended_angle=155,
                               flexed_angle=110, min_rep_seconds=0.5)
JACK = project.ExercisePreset(joints=("hip", "shoulder", "elbow"), extended_angle=110,
                              flexed_angle=40, min_rep_seconds=0.3, rest="flexed",
                              extended_label="up", flexed_label="down")


def samples(series):
    return [pages.Sample(i, angle, (100, 60, 220, 230), "left") for i, angle in enumerate(series)]


def split(series, preset=SQUAT):
    """The attempts in ``series``, with the repetitions the counter itself found."""
    machine = logic.RepStateMachine(preset.extended_angle, preset.flexed_angle, FPS,
                                    preset.min_rep_seconds, rest=preset.rest)
    for index, angle in enumerate(series):
        if angle is not None:
            machine.update(angle, index)
    return pages.attempts(samples(series), machine.reps, preset, FPS), machine


def test_every_counted_repetition_is_a_record_with_the_same_numbers():
    found, machine = split(cycles(4))
    assert [a.rep for a in found] == machine.reps and len(found) == 4
    for attempt in found:
        assert (attempt.start, attempt.end) == (attempt.rep.start_frame, attempt.rep.end_frame)
        assert attempt.peak.angle == attempt.rep.deepest_angle
        assert attempt.start < attempt.peak.frame < attempt.end


@pytest.mark.parametrize(("series", "reason"), [
    (cycles(1, bottom=125.0), "not deep enough: 125°, a repetition needs under 110°"),
    (cycles(1, bottom=110.3), "not deep enough: 110.3°, a repetition needs under 110°"),
    ([170.0] * 5 + [70.0] * 2 + [170.0] * 5, "too fast: 0.1 s, a repetition takes at least 0.5 s"),
    ([80.0] * 30 + [170.0] * 5, "already under way when first seen"),
    ([170.0] * 5 + [80.0] * 30, "not seen to the end"),
])
def test_a_movement_that_did_not_count_says_why(series, reason):
    found, machine = split(series)
    assert machine.count == 0
    assert [a.reason for a in found] == [reason] and found[0].rep is None


@pytest.mark.parametrize("series", [
    cycles(2, bottom=140.0),                            # shifting weight
    [170.0] * 5 + [125.0] * 3 + [170.0] * 5,            # a shallow twitch
    [80.0] * 100,                                       # somebody sitting the whole time
    [170.0] * 100, [],
])
def test_small_movements_and_people_who_do_nothing_give_no_record(series):
    assert split(series)[0] == []


def test_a_jumping_jack_is_read_the_other_way_round():
    found, machine = split(jacks(2) + jacks(1, high=95.0) + jacks(1), JACK)
    assert machine.count == 3
    assert [a.rep is not None for a in found] == [True, True, False, True]
    assert found[0].peak.angle == pytest.approx(135, abs=1)
    assert found[2].reason == "not far enough: 95°, a repetition needs over 110°"
    assert list(pages.facts(found[0], None, JACK, FPS))[:3] == [
        "Range of motion", "Going up", "Going down"]


def test_a_close_call_and_hidden_joints_are_doubtful():
    def reasons(series):
        found, _ = split(series)
        return [pages.doubt(a, samples(series), SQUAT, FPS) for a in found]

    assert reasons(cycles(1)) == [""]
    assert reasons(cycles(1, bottom=107.0)) == [
        "only just deep enough: 107°, a repetition needs under 110°"]
    hidden = cycles(1)
    hidden[24:34] = [None] * 10
    assert reasons(hidden) == ["the knee was not seen for 0.4 s of it"]
    hidden[24:34] = cycles(1)[24:34]
    hidden[24:26] = [None] * 2
    assert reasons(hidden) == [""]


def test_the_curve_breaks_where_a_person_is_away():
    log = pages.AngleLog()
    here = logic.Measurement(1, "left", (11, 13, 15), 170.0, logic.Phase.EXTENDED, 0)
    box = np.array([[1, 2, 3, 4]])
    log.add(0, [here], box)
    for index in (1, 2):
        log.add(index, [], np.empty((0, 4)))
    log.add(3, [here], box)
    assert [(s.frame, s.angle) for s in log.people[1]] == [(0, 170.0), (1, None), (3, 170.0)]


def write(tmp_path: Path, people: dict[int, list[float]], preset=SQUAT, note="") -> dict:
    log, reps = pages.AngleLog(), {}
    for person, series in people.items():
        log.people[person] = samples(series)
        reps[person] = count(series).reps
    frames = max(map(len, people.values()), default=10)
    out = pages.write_page(tmp_path / "a_logbook.html", pages.TrainingPage(title="Log", note=note),
                           "squat", preset, log, reps, FPS, frames, tmp_path / "missing.mp4")
    return page_data(out)


def test_several_people_share_one_chart_and_keep_their_own_records(tmp_path):
    data = write(tmp_path, {n: cycles(n) for n in (1, 2, 3, 4)})
    assert [curve["label"] for curve in data["charts"][0]] == ["Person #2", "Person #3",
                                                               "Person #4"]
    assert [level for level, _ in data["charts"][0][0]["marks"]] == [155, 110]
    assert not data["charts"][0][1]["marks"]
    groups = [entry["group"] for entry in data["entries"]]
    assert [groups.count(f"Person #{n}, set 1") for n in (1, 2, 3, 4)] == [1, 2, 3, 4]
    assert data["entries"] == sorted(data["entries"], key=lambda entry: entry["start"])
    assert len({entry["id"] for entry in data["entries"]}) == 10
    assert data["group"] == "Set" and data["clips"] == []


def test_a_recording_without_anybody_still_gives_a_page(tmp_path):
    data = write(tmp_path, {})
    assert data["entries"] == [] and data["charts"] == []
    assert {total["fixed"] for total in data["totals"]} == {""}
    assert data["note"] == pages.CAVEAT


def run(tmp_path: Path, **overrides):
    source = tmp_path / "synthetic.mp4"
    write_synthetic_video(source)
    config = load_config(CONFIG, project.ExerciseCounterConfig,
                         {"source": str(source), "output_dir": str(tmp_path / "out"),
                          **overrides})
    pipeline = project.ExerciseCounterPipeline(config, segmenter=FakePose(config.model))
    return run_pipeline(pipeline, source, config.output_dir)


def test_a_run_writes_the_log_with_pictures_and_the_annotated_video(tmp_path):
    result = run(tmp_path)
    path = result.extras["logbook"]
    assert path.name == "synthetic_logbook.html"
    text = path.read_text(encoding="utf-8")
    assert 'id="clip-0"' in text and "\r" not in text
    data = page_data(path)
    assert data["length"] == pytest.approx(FRAMES / FPS)
    assert "Taco Fleur" in data["note"] and data["note"].endswith(pages.CAVEAT)
    rows = result.summary["reps"]
    assert [entry["title"] for entry in data["entries"]] == ["Squat 1", "Squat 2", "Squat 3"]
    for entry, row in zip(data["entries"], rows, strict=True):
        assert entry["result"] == "counted" and not entry["doubt"]
        assert entry["start"] == pytest.approx(row["start_s"], abs=0.01)
        assert entry["value"] == pytest.approx(row["deepest_deg"], abs=0.06)
        assert entry["start"] < entry["at"] < entry["end"]
        assert entry["pictures"][0][0] == "Deepest point" and len(entry["pictures"][0][1]) > 500
        assert entry["facts"]["Measured at"] == "left knee"
    assert {total["label"]: total["how"] for total in data["totals"]}["Time per repetition"] \
        == "mean_time"
    lengths = [entry["end"] - entry["start"] for entry in data["entries"]]
    assert np.mean(lengths) == pytest.approx(result.summary["mean_rep_s"], abs=0.01)


def test_without_the_page_section_no_log_is_written(tmp_path):
    result = run(tmp_path, page=NULL)
    assert "logbook" not in result.extras
    assert not list((tmp_path / "out").glob("*.html"))


def test_a_long_rest_starts_the_next_set():
    def move(start, end):
        return pages.Attempt(start, end, pages.Sample(start, 80.0))

    moves = [move(0, 30), move(40, 70), move(670, 700), move(1000, 1030), move(1629, 1660)]
    assert pages.set_numbers(moves, 20.0, 30.0) == [1, 1, 2, 2, 2]
    assert pages.set_numbers([], 20.0, 30.0) == []
