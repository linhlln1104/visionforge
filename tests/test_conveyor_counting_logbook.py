"""The belt log: items with their gaps, stops that wait for a reason, the two curves, doubts.
Synthetic boxes and the colour-blob segmenter of the pipeline test, no footage."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import PROJECTS_DIR, load_project_module, make_detections
from test_conveyor_counting import FPS, FRAMES, logic, make_config, write_synthetic_video
from test_finder import page_data

from core.config import load_config
from core.counting import Crossing
from core.logbook import LogbookPage
from core.runner import run_pipeline

LINE = ((0, 100), (200, 100))
"""Drawn from left to right: what moves down the picture goes "out"."""


@pytest.fixture(scope="module")
def pages():
    return load_project_module("conveyor-counting", "logbook_page")


def crossing(frame, track, direction="out", class_id=0) -> Crossing:
    return Crossing(track, class_id, direction, frame)


def write(pages, tmp_path, crossings, seconds=40.0, *, seen=None, limit=6.0, window=10.0):
    """The page for ``crossings`` at ten frames a second; ``seen``: changed sightings by number."""
    watch = pages.Watch(LINE, 10.0)
    watch.sightings = [pages.Sighting(max(0, c.frame_index - 40), c.frame_index - 1, 0.8)
                       for c in crossings]
    for number, sighting in (seen or {}).items():
        watch.sightings[number] = sighting
    times = [c.frame_index / 10 for c in crossings]
    return page_data(pages.write_page(
        tmp_path / "a.html", LogbookPage(title="Belt"), watch, crossings,
        logic.stoppages(times, seconds, limit), {0: "suitcase", 1: "bag"}, 10.0, seconds, limit,
        window, 0.4, tmp_path / "missing.mp4"))


def by_id(data) -> dict[str, dict]:
    return {entry["id"]: entry for entry in data["entries"]}


def test_items_stops_and_totals(pages, tmp_path):
    crossings = [crossing(30, 1), crossing(50, 2), crossing(160, 4), crossing(222, 9)]
    data = write(pages, tmp_path, crossings, seconds=26.0)
    assert [e["id"] for e in data["entries"]] == ["i1", "i2", "s1", "i3", "s2", "i4"]
    entries = by_id(data)
    assert [entries[f"i{n}"]["value"] for n in (1, 2, 3, 4)] == [None, 2, 11, 6.2]
    assert {entries[f"i{n}"]["result"] for n in (1, 2, 3, 4)} == {"item"}
    assert entries["i1"]["facts"]["Moved"] == "down the picture"
    assert entries["i1"]["facts"]["In the video"] == "#1" and entries["i1"]["doubt"] == ""
    stop = entries["s1"]
    assert (stop["start"], stop["end"], stop["at"], stop["value"]) == (5, 16, 11, 11)
    assert stop["result"] == "stop" and stop["doubt"] == "no item for 11.0 s, say why"
    assert "may be a normal wait" in entries["s2"]["doubt"]
    results = {r["name"]: (r["open"], r["counts"]) for r in data["results"]}
    assert results["stop"] == (True, True) and results["item"] == (False, False)
    totals = {t["label"]: (t["how"], t["result"], t["fixed"]) for t in data["totals"]}
    assert totals["Items"] == ("count", "item", "") and totals["Stops"] == ("count", "", "")
    assert totals["Mean gap"] == ("mean_gap", "item", "")
    assert totals["Longest gap"] == ("longest_gap", "item", "")
    assert totals["Over the limit of 6 s"][2] == "5.2 s"
    assert data["addable"] and data["value"]["fixable"] and data["lanes"] == "result"
    assert all(e["clip"] is None for e in data["entries"]), "there is no video"


def test_the_curves_are_those_of_the_logic(pages, tmp_path):
    times = [3.0, 5.0, 8.1, 16.1, 29.2, 35.3]
    data = write(pages, tmp_path, [crossing(round(10 * t), n) for n, t in enumerate(times)])
    since, rate = (chart[0] for chart in data["charts"])
    assert since["marks"] == [[6, "Stop after 6 s"]] and since["unit"] == "s"
    assert max(v for _, v in since["points"]) == pytest.approx(max(logic.gaps(times)))
    assert since["points"][-1] == [40, pytest.approx(4.7)]
    assert rate["points"][0][0] == 10, "no rate before a whole window has passed"
    assert max(v for _, v in rate["points"]) == logic.peak_rate(times, 40.0, 10.0)
    for t, v in rate["points"]:  # at a step both sides are drawn
        assert any(v == pytest.approx(logic.rolling_rate(times, t + aside, 10.0))
                   for aside in (-1e-4, 1e-4))
    assert [span["start"] for span in data["spans"]] == pytest.approx([14.1, 22.1, 35.2])


def test_doubts_come_from_how_the_item_was_seen(pages, tmp_path):
    crossings = [crossing(30 * n, n) for n in range(1, 6)] + [crossing(180, 6, "in")]
    data = write(pages, tmp_path, crossings, seconds=20.0, seen={
        1: pages.Sighting(20, 55, 0.9), 2: pages.Sighting(87, 89, 0.9),
        3: pages.Sighting(20, 119, 0.31)})
    doubts = [by_id(data)[f"i{n}"]["doubt"] for n in range(1, 7)]
    assert doubts[0] == doubts[4] == ""
    assert doubts[1].startswith("not seen for 0.5 s as it met the line")
    assert "counted twice" in doubts[2]
    assert doubts[3] == "the model was not sure of it near the line, 0.31 at best"
    assert doubts[5] == "it crossed against the direction of the others"


def test_the_next_item_tells_a_standing_belt_from_an_empty_one(pages, tmp_path):
    data = write(pages, tmp_path, [crossing(100, 1), crossing(200, 2)], seconds=30.0, seen={
        0: pages.Sighting(80, 99, 0.9), 1: pages.Sighting(90, 199, 0.9)})
    facts = [by_id(data)[f"s{n}"]["facts"] for n in (1, 2, 3)]
    assert [f["Next item"] for f in facts] == [
        "in view for the last 2.0 s of it", "in view the whole time", "none came"]
    assert facts[2]["Ended"] == "still going on at the end of the recording"


def test_nothing_crossed(pages, tmp_path):
    data = write(pages, tmp_path, [], seconds=9.0)
    entry, = data["entries"]
    assert (entry["id"], entry["start"], entry["end"]) == ("s1", 0, 9)
    assert entry["facts"]["Next item"] == "none came"
    assert len(data["charts"]) == 1, "shorter than one window: no rate"
    assert write(pages, tmp_path, [], seconds=5.0)["entries"] == []


def test_classes_are_named_only_when_there_are_several(pages, tmp_path):
    data = write(pages, tmp_path, [crossing(30, 1), crossing(60, 2, class_id=1)], seconds=8.0)
    assert [e["title"] for e in data["entries"]] == ["Item 1, suitcase", "Item 2, bag"]


@pytest.mark.parametrize("line, words", [
    (((0, 100), (200, 100)), ("up the picture", "down the picture")),
    (((100, 0), (100, 200)), ("to the right", "to the left"))])
def test_directions_in_words(pages, line, words):
    assert (pages.moved(crossing(1, 1, "in"), line),
            pages.moved(crossing(1, 1, "out"), line)) == words


def test_the_watch_keeps_sightings_and_a_bounded_number_of_pictures(pages):
    watch = pages.Watch(LINE, fps=10.0, most=3)
    frame = np.full((200, 200, 3), 60, np.uint8)
    for index in range(9):
        if index not in (5, 6, 7):  # hidden on its way over the line
            tracked = make_detections({7: (100, 40 + 10 * index, 0)}, confidence=0.5)
            watch.add(index, frame, tracked, [crossing(8, 7)] if index == 8 else [], False)
        else:
            watch.add(index, frame, make_detections({}), [], False)
    assert watch.sightings == [pages.Sighting(0, 4, 0.5)]
    pictures = pages.Pictures(3)
    for number in range(10):
        pictures.add(number, frame)
    assert list(pictures.kept) == [0, 4, 8]


def test_the_page_of_a_run_matches_its_tables(tmp_path):
    project = load_project_module("conveyor-counting", "pipeline")
    source = tmp_path / "belt.mp4"
    write_synthetic_video(source)
    config = make_config(project, tmp_path, source).model_copy(
        update={"page": LogbookPage(title="Belt")})
    result = run_pipeline(project.ConveyorCountingPipeline(config), source, config.output_dir)
    data = page_data(result.extras["logbook"])
    rows = result.summary["crossings"]
    items = [e for e in data["entries"] if e["result"] == "item"]
    assert [round(e["start"], 2) for e in items] == [row["time_s"] for row in rows]
    assert [e["value"] and round(e["value"], 2) for e in items] == [row["gap_s"] for row in rows]
    stop, = [e for e in data["entries"] if e["result"] == "stop"]
    assert round(stop["value"], 2) == result.summary["stoppages"][0]["duration_s"]
    assert all(e["pictures"] and e["clip"] == 0 for e in data["entries"])
    assert data["length"] == data["clips"][0]["duration"] == FRAMES / FPS
    assert data["note"] == ""


def test_the_bundled_config_has_the_page():
    project = load_project_module("conveyor-counting", "pipeline")
    config = load_config(PROJECTS_DIR / "conveyor-counting" / "config.yaml",
                         project.ConveyorCountingConfig)
    assert config.page.title == "Belt log" and "CC BY-SA 4.0" in config.page.note


@pytest.mark.parametrize("flags, note", [
    ([], "Forty seconds"), (["--source", "own.mp4"], ""),
    (["--source", "own.mp4", "--set", "page.note=Belt 3"], "Belt 3"),
    (["--source", "own.mp4", "--set", "page=null"], None)])
def test_the_note_about_the_sample_stays_with_the_sample(monkeypatch, flags, note):
    module = load_project_module("conveyor-counting", "run")
    seen = {}

    def stop(config):
        seen["page"] = config.page
        raise SystemExit

    monkeypatch.setattr(module, "ConveyorCountingPipeline", stop)
    monkeypatch.setattr("sys.argv", ["run.py", *flags])
    with pytest.raises(SystemExit):
        module.main()
    assert seen["page"] is None if note is None else seen["page"].note.startswith(note)
    assert note != "" or seen["page"].note == ""
