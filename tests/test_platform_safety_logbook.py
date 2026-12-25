"""The edge log of platform-safety: violations apart from boarding, doubts from the program's own
signals, and the page written by a run with the fake model (no network weights are loaded)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import REPO_ROOT, load_project_module
from test_finder import page_data
from test_platform_safety import (
    FPS,
    FRAMES,
    BoxOnlySegmenter,
    events_over_cycle,
    platform_config,
    train_machine,
    write_platform_video,
)

from core.config import ModelConfig, load_config
from core.logbook import LogbookPage
from core.runner import run_pipeline

logic = load_project_module("platform-safety", "logic")
pages = load_project_module("platform-safety", "logbook_page")
project = load_project_module("platform-safety", "pipeline")

CONFIG = REPO_ROOT / "projects/platform-safety/config.yaml"


def train(*parts):
    """A train that was in these states for so many frames, as the state machine reports it."""
    machine = train_machine()
    for state, frames in parts:
        machine.states += [state] * frames
    machine.frames = list(range(len(machine.states)))
    return machine


def event(start, last, ids=(1,), depth=0.5, closed=True):
    return logic.Event(1, list(ids), start, last, depth, (50.0, 90.0), closed)


def why(one, machine, unseen=0.0):
    record = logic.event_record(one, machine, None, FPS)
    return pages.doubt(one, record, machine, unseen, FPS)


CYCLE = (("none", 20), ("arriving", 20), ("standing", 200), ("departing", 20), ("none", 20))


@pytest.mark.parametrize(("start", "last", "reason"), [
    (5, 14, "beyond the line for 1.0 s with no train at the platform"),
    (15, 29, "beyond the line for 0.5 s with no train at the platform and 1.0 s while the train "
             "was arriving"),
    (39, 49, "beyond the line for 0.1 s while the train was arriving; the train stood for the "
             "other 1.0 s"),
    (230, 244, "beyond the line for 0.5 s while the train was leaving; the train stood for the "
               "other 1.0 s"),
])
def test_every_violation_waits_for_an_answer_and_says_what_the_train_did(start, last, reason):
    assert why(event(start, last), train(*CYCLE)) == reason


def test_boarding_is_doubtful_only_where_the_program_is_unsure():
    machine = train(*CYCLE)
    assert why(event(60, 80), machine) == ""
    assert why(event(42, 60), machine) == (
        "stepped over the line 0.2 s after the train stopped: a little earlier and it is a "
        "violation")
    assert why(event(40, 60), machine).startswith("stepped over the line less than 0.1 s after")
    assert why(event(43, 60), machine) == ""
    assert why(event(200, 237), machine) == (
        "stepped back 0.2 s before the train moved off: a little later and it is a violation")
    assert why(event(60, 170), machine).startswith("11 s is long for one person to board")
    assert why(event(60, 80, ids=(1, 7)), machine).startswith("lost and found again")
    assert why(event(60, 80), machine, unseen=1.2) == (
        "the feet were not seen beyond the line for 1.2 s of it")
    assert why(event(60, 80, closed=False), machine) == (
        "still beyond the line when the recording ended")


def test_the_state_of_the_train_in_words():
    assert pages.train_words("standing") == "train standing"
    assert pages.train_words("arriving>standing") == "train arriving, then standing"
    assert pages.train_words("departing>none") == "train leaving, then no train"


def test_the_log_keeps_the_frames_on_which_the_feet_were_seen_beyond():
    log, box = pages.EdgeLog(), np.array([[1, 2, 3, 4]])
    for index, status in enumerate([logic.BEHIND, logic.BEYOND, logic.HIDDEN, logic.BEYOND]):
        log.add(index, [1], box, [status], [0.1 * index])
    log.add(4, [7], box, [logic.BEYOND], [0.9])
    log.add(5, [], np.empty((0, 4)), [], [])
    assert [look.frame for look in log.of(event(1, 4, ids=(1, 7)))] == [1, 3, 4]
    assert [look.frame for look in log.of(event(1, 4))] == [1, 3]


def test_people_at_once_are_counted_by_the_events():
    assert pages.most_at_once([]) == 0
    assert pages.most_at_once([event(0, 9), event(10, 19)]) == 1
    assert pages.most_at_once([event(0, 10), event(10, 19), event(5, 30)]) == 3


def write(tmp_path: Path, events, machine, note="", **options) -> dict:
    log = pages.EdgeLog()
    for one in events:
        log.looks[one.track_ids[0]] = [
            pages.Look(frame, (40, 40, 60, 90), one.max_depth)
            for frame in range(one.start_frame, one.last_frame + 1)]
    records = [logic.event_record(one, machine, None, FPS) for one in events]
    return page_data(pages.write_page(
        tmp_path / "a_logbook.html", LogbookPage(title="Edge", note=note), events, records,
        machine, log, FPS, len(machine.frames), tmp_path / "missing.mp4", **options))


def test_violations_and_boarding_stay_apart(tmp_path):
    machine, events = events_over_cycle()
    data = write(tmp_path, events, machine)
    records = [logic.event_record(one, machine, None, FPS) for one in events]
    assert {record["kind"] for record in records} == {"violation", "boarding"}
    assert [entry["result"] for entry in data["entries"]] == [r["kind"] for r in records]
    assert [entry["value"] for entry in data["entries"]] == [r["closest_pct"] for r in records]
    assert data["lanes"] == "result" and data["addable"]
    assert {r["name"]: r["counts"] for r in data["results"]} == {
        "violation": True, "boarding": False, "no violation": False}
    totals = {total["label"]: (total["how"], total["result"]) for total in data["totals"]}
    assert totals["Violations"] == ("count", "violation")
    assert totals["Boarding"] == ("count", "boarding")
    assert all(entry["doubt"] for entry in data["entries"] if entry["result"] == "violation")
    assert data["clips"] == [] and all(not entry["pictures"] for entry in data["entries"])


def test_the_train_is_the_background_of_the_time_axis(tmp_path):
    data = write(tmp_path, [], train(*CYCLE), note="A platform.")
    assert [(span["label"], span["start"], span["end"]) for span in data["spans"]] == [
        ("train arriving", 2.0, 4.0), ("train standing", 4.0, 24.0), ("train leaving", 24.0, 26.0)]
    assert data["entries"] == [] and data["length"] == 28.0
    assert data["totals"][-1]["fixed"] == "0"
    assert data["note"] == f"{pages.CAVEAT} A platform."
    blind = write(tmp_path, [], train(("none", 10)), blind=True)
    assert blind["note"] == f"{pages.CAVEAT} {pages.BLIND}" and blind["spans"] == []


def run(tmp_path: Path, **updates):
    source = tmp_path / "platform.mp4"
    write_platform_video(source)
    config = platform_config(tmp_path, source, **{"page": LogbookPage(note="Synthetic."),
                                                  **updates})
    return run_pipeline(project.PlatformSafetyPipeline(config), source, config.output_dir)


def test_a_run_writes_the_same_events_with_pictures_and_the_video(tmp_path):
    result = run(tmp_path)
    path = result.extras["logbook"]
    assert path.name == "platform_logbook.html"
    text = path.read_text(encoding="utf-8")
    assert 'id="clip-0"' in text and "\r" not in text
    data = page_data(path)
    assert data["length"] == pytest.approx(FRAMES / FPS)
    assert data["note"].startswith("A demonstration, not a safety system")
    assert len(data["entries"]) == len(result.summary["events"]) == 2
    for entry, row in zip(data["entries"], result.summary["events"], strict=True):
        assert entry["title"] == f"Event {row['event']}" and entry["result"] == row["kind"]
        assert entry["start"] == pytest.approx(row["start_s"], abs=0.006)
        assert entry["end"] == pytest.approx(row["end_s"], abs=0.006)
        assert entry["value"] == row["closest_pct"]
        assert entry["facts"]["Closest to the edge"] == f"{row['closest_edge_m']:.2f} m"
        assert entry["start"] <= entry["at"] <= entry["end"]
        assert [caption for caption, _ in entry["pictures"]] == [
            "Closest to the edge", "Stepping over the line"]
        assert all(len(picture) > 500 for _, picture in entry["pictures"])
    first, second = data["entries"]
    assert first["doubt"].endswith("with no train at the platform")
    assert first["group"] == "no train" and second["group"] == "train standing"
    curve = [v for _, v in data["charts"][0][0]["points"] if v is not None]
    assert round(max(curve)) == max(row["closest_pct"] for row in result.summary["events"])


def test_without_the_page_section_no_log_is_written(tmp_path):
    result = run(tmp_path, page=None)
    assert "logbook" not in result.extras
    assert not list((tmp_path / "out").glob("*.html"))


def test_a_model_without_masks_says_that_no_train_was_watched(tmp_path):
    assert BoxOnlySegmenter  # registers the backend
    result = run(tmp_path, model=ModelConfig(backend="fake-platform-boxes"))
    data = page_data(result.extras["logbook"])
    assert pages.BLIND in data["note"]
    assert {entry["result"] for entry in data["entries"]} == {"violation"}
    for entry in data["entries"]:
        assert entry["doubt"].endswith("; the train was not watched")
        assert entry["group"] == "train not watched" and "Train before it" not in entry["facts"]


@pytest.mark.parametrize(("arguments", "note"), [
    ([], "Shinjuku"), (["--source", "own.mp4"], ""),
    (["--source", "own.mp4", "--set", "page.note=Mine"], "Mine"),
    (["--source", "own.mp4", "--set", "page=null"], None)])
def test_the_note_about_the_sample_is_dropped_for_another_video(monkeypatch, arguments, note):
    runner = load_project_module("platform-safety", "run")
    seen = []

    def capture(config):
        seen.append(config)
        raise SystemExit

    monkeypatch.setattr(runner, "PlatformSafetyPipeline", capture)
    monkeypatch.setattr(sys, "argv", ["run.py", *arguments])
    with pytest.raises(SystemExit):
        runner.main()
    page = seen[0].page
    assert page is None if note is None else (note in page.note and bool(note) == bool(page.note))


def test_the_sample_page_credits_its_author():
    page = load_config(CONFIG, project.PlatformSafetyConfig).page
    assert "E2333333" in page.note and "CC BY 3.0" in page.note
