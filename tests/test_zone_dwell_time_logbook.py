"""The visit log of zone-dwell-time: whole visits and those that were cut off, people who may be
counted twice, and the page written by a run with the fake model (no network weights are loaded)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import supervision as sv
from conftest import REPO_ROOT, load_project_module
from test_finder import page_data
from test_zone_dwell_time import FPS, FRAMES, make_config, write_synthetic_video

from core.config import load_config
from core.logbook import LogbookPage
from core.runner import run_pipeline
from core.video import video_info

logic = load_project_module("zone-dwell-time", "logic")
pages = load_project_module("zone-dwell-time", "logbook_page")
project = load_project_module("zone-dwell-time", "pipeline")

CONFIG = REPO_ROOT / "projects/zone-dwell-time/config.yaml"
WIDTH, HEIGHT = 640, 480
ZONES = [("shelf", np.array([[0, 200], [300, 200], [300, 460], [0, 460]])),
         ("till", np.array([[340, 200], [640, 200], [640, 460], [340, 460]]))]


def footage(people: dict[int, dict[int, float]], frames: int, zones=ZONES):
    """``people``: track number -> frame -> x of the feet (they stand at y = 400, 40 px wide)."""
    analytics = logic.DwellAnalytics(zones, FPS, grace_seconds=1.0, min_dwell_seconds=1.0)
    log = pages.ZoneLog((WIDTH, HEIGHT))
    for index in range(frames):
        here = {number: spots[index] for number, spots in people.items() if index in spots}
        tracked = sv.Detections.empty()
        if here:
            x = np.array(list(here.values()), dtype=np.float32)
            tracked = sv.Detections(
                xyxy=np.stack([x - 20, np.full_like(x, 300), x + 20, np.full_like(x, 400)], 1),
                confidence=np.full(len(x), 0.9 if index % 10 == 5 else 0.6),
                class_id=np.zeros(len(x), dtype=int), tracker_id=np.array(list(here)))
        log.add(index, tracked, analytics.update(tracked, index), analytics.dwell)
    return analytics, log


def stand(x: float, first: int, last: int) -> dict[int, float]:
    return dict.fromkeys(range(first, last + 1), x)


def write(tmp_path: Path, analytics, log, note="") -> dict:
    return page_data(pages.write_page(
        tmp_path / "a_logbook.html", LogbookPage(title="Visits", note=note), analytics.visits(),
        analytics.dwell, log, FPS, tmp_path / "missing.mp4"))


def page_of(tmp_path, people, frames, **options):
    return write(tmp_path, *footage(people, frames, **options))


def test_a_visit_seen_from_beginning_to_end_is_whole(tmp_path):
    data = page_of(tmp_path, {4: {**stand(320, 10, 19), **stand(150, 20, 79),
                                  **stand(320, 80, 99)}}, 100)
    [entry] = data["entries"]
    assert entry["title"] == "Visit 1" and entry["group"] == "shelf"
    assert entry["result"] == "whole visit" and entry["doubt"] == ""
    assert entry["value"] == pytest.approx(60 / FPS)
    assert (entry["start"], entry["end"]) == (20 / FPS, 80 / FPS)
    assert entry["facts"] == {"Came": "from outside the zones", "Went": "left the zones",
                              "Seen there": "100 % of the time", "Number on the video": "#4"}
    assert int(entry["at"] * FPS) % 10 == 5  # the frame the detector was most sure of


def test_a_visit_cut_off_by_the_recording_lasted_at_least_that_long(tmp_path):
    data = page_of(tmp_path, {0: {**stand(150, 1, 49), **stand(320, 50, 60)},
                              1: {**stand(320, 50, 59), **stand(500, 60, 99)}}, 100)
    early, late = data["entries"]
    assert early["result"] == late["result"] == "cut off"
    assert early["doubt"] == "already there when the recording began: stayed at least 2.0 s"
    assert late["doubt"] == "still there when the recording ended: stayed at least 1.6 s"
    assert late["facts"]["Went"] == "was still there at the end"


def test_somebody_who_walks_in_from_the_side_was_not_there_before(tmp_path):
    walk = {frame: 30 + 2.0 * (frame - 20) for frame in range(20, 80)}
    data = page_of(tmp_path, {3: {**walk, **stand(320, 80, 90)}}, 120)
    assert data["entries"][0]["facts"]["Came"] == "walked into the picture"
    assert data["entries"][0]["result"] == "whole visit"


def test_somebody_lost_and_found_again_may_be_one_visit_counted_twice(tmp_path):
    out = stand(320, 170, 180)
    data = page_of(tmp_path, {1: {**stand(320, 5, 9), **stand(150, 10, 69)},
                              2: {**stand(160, 90, 169), **out}}, 200)
    first, second = data["entries"]
    assert first["doubt"] == "lost from view inside the zone: stayed at least 2.4 s"
    assert second["doubt"].startswith("may be the person of visit 1, lost from view just before")
    assert first["result"] == second["result"] == "cut off"
    far = page_of(tmp_path, {1: {**stand(320, 5, 9), **stand(80, 10, 69)},
                             2: {**stand(220, 90, 169), **out}}, 200)
    assert far["entries"][1]["doubt"].startswith("first seen in the middle of the zone")
    late = page_of(tmp_path, {1: {**stand(320, 5, 9), **stand(150, 10, 69)},
                              2: {**stand(160, 150, 200), **stand(320, 201, 205)}}, 240)
    assert late["entries"][1]["doubt"].startswith("first seen in the middle of the zone")


def test_the_way_from_zone_to_zone_and_a_return(tmp_path):
    data = page_of(tmp_path, {5: {**stand(320, 0, 9), **stand(150, 10, 59), **stand(500, 60, 109),
                                  **stand(320, 110, 159), **stand(500, 160, 209),
                                  **stand(320, 210, 220)}}, 240)
    assert [(e["group"], e["facts"]["Came"], e["facts"]["Went"]) for e in data["entries"]] == [
        ("shelf", "from outside the zones", "to till, visit 2"),
        ("till", "from shelf, visit 1", "left, back for visit 3"),
        ("till", "back again after visit 2", "left the zones")]


def test_feet_that_were_often_hidden_are_doubtful(tmp_path):
    spots = {**stand(320, 0, 9), **{f: 150.0 for f in range(10, 90) if f % 3 == 0},
             **stand(320, 90, 99)}
    [entry] = page_of(tmp_path, {1: spots}, 130)["entries"]
    assert entry["doubt"].startswith("seen in the zone only 3")
    assert entry["result"] == "whole visit"


def test_the_curves_follow_the_visits_with_three_zones_in_a_chart(tmp_path):
    zones = [(f"zone {n}", np.array([[100 * n, 200], [100 * n + 90, 200], [100 * n + 90, 460],
                                     [100 * n, 460]])) for n in range(5)]
    spots = {**stand(95, 0, 9), **stand(50, 10, 39), **stand(95, 40, 44), **stand(50, 45, 79),
             **stand(95, 80, 90)}
    data = page_of(tmp_path, {1: spots}, 130, zones=zones)
    assert [len(chart) for chart in data["charts"]] == [3, 2]
    assert [chart[0]["chart"] for chart in data["charts"]] == ["People in each zone",
                                                               "People in each zone (2)"]
    counts = [value for _, value in data["charts"][0][0]["points"]]
    assert counts == [0] * 10 + [1] * 70 + [0] * 50  # a step outside within the grace period


def test_people_who_only_pass_through_are_counted_but_not_listed(tmp_path):
    data = page_of(tmp_path, {1: {**stand(320, 0, 9), **stand(150, 10, 19),
                                  **stand(320, 20, 30)}}, 100)
    assert data["entries"] == []
    fixed = {total["label"]: total["fixed"] for total in data["totals"] if total["fixed"]}
    assert fixed == {"Most at once (shelf)": "0", "Only passed through, not listed": "1"}


def test_long_stays_are_given_in_minutes(tmp_path):
    frames = 400 * FPS
    data = page_of(tmp_path, {1: {**stand(320, 0, 9), **stand(150, 10, 370 * FPS)}}, frames)
    assert data["value"]["unit"] == "min" and data["value"]["fixable"]
    assert data["entries"][0]["value"] == pytest.approx(370 / 60, abs=0.01)
    assert data["entries"][0]["doubt"].endswith("stayed at least 6.2 min")


def test_an_empty_recording_still_gives_a_page(tmp_path):
    data = page_of(tmp_path, {}, 50, zones=ZONES[:1])
    assert data["entries"] == [] and data["length"] == 2.0 and data["lanes"] == ""
    assert data["note"] == pages.CAVEAT


def run(tmp_path: Path, **updates):
    source = tmp_path / "synthetic.mp4"
    write_synthetic_video(source)
    config = make_config(tmp_path, source).model_copy(
        update={"page": LogbookPage(note="Synthetic."), **updates})
    return run_pipeline(project.ZoneDwellPipeline(config), source, config.output_dir)


def test_a_run_writes_the_same_numbers_as_the_summary(tmp_path):
    result = run(tmp_path)
    path = result.extras["logbook"]
    assert path.name == "synthetic_logbook.html"
    text = path.read_text(encoding="utf-8")
    assert 'id="clip-0"' in text and "\r" not in text
    data = page_data(path)
    assert data["length"] == pytest.approx(FRAMES / FPS) == video_info(result.video_path).duration
    assert len(data["entries"]) == len(result.summary["visits"]) == 2
    for entry, visit in zip(data["entries"], result.summary["visits"], strict=True):
        assert entry["group"] == visit["zone"]
        assert entry["value"] == pytest.approx(visit["dwell_seconds"])
        assert entry["start"] == pytest.approx(visit["enter_time"])
        assert entry["end"] == pytest.approx(visit["exit_time"])
        assert entry["pictures"][0][0] == "In the zone" and len(entry["pictures"][0][1]) > 500
        assert ("still there" in entry["doubt"]) == visit["in_progress_at_end"]
    for curve, row in zip(data["charts"][0], result.table, strict=True):
        assert curve["label"] == row["zone"]
        assert max(value for _, value in curve["points"]) == row["peak_occupancy"]
    assert {r["name"]: r["counts"] for r in data["results"]} == {
        "whole visit": True, "cut off": True, "staff": False, "counted twice": False}


def test_without_the_page_section_no_log_is_written(tmp_path):
    result = run(tmp_path, page=None)
    assert result.extras == {} and not list((tmp_path / "out").glob("*.html"))


@pytest.mark.parametrize(("arguments", "note"), [
    ([], "Ljubljana"), (["--source", "own.mp4"], ""),
    (["--source", "own.mp4", "--set", "page.note=Mine"], "Mine"),
    (["--source", "own.mp4", "--set", "page=null"], None)])
def test_the_note_about_the_sample_is_dropped_for_another_video(monkeypatch, arguments, note):
    runner = load_project_module("zone-dwell-time", "run")
    seen = []

    def capture(config):
        seen.append(config)
        raise SystemExit

    monkeypatch.setattr(runner, "ZoneDwellPipeline", capture)
    monkeypatch.setattr(sys, "argv", ["run.py", *arguments])
    with pytest.raises(SystemExit):
        runner.main()
    page = seen[0].page
    assert page is None if note is None else (note in page.note and bool(note) == bool(page.note))


def test_the_sample_page_credits_its_authors():
    note = load_config(CONFIG, project.ZoneDwellConfig).page.note
    assert "Sounds of Changes" in note and "CC BY 3.0" in note
