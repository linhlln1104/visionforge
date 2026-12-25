"""The logbook of the dish: seeds followed by place, doubts, totals. No TensorFlow, no weights."""

import numpy as np
import pytest
from conftest import load_project_module
from test_finder import page_data

from core.logbook import LogbookPage
from core.paths import ASSETS_DIR
from core.runner import run_pipeline

logic = load_project_module("seed-germination")
book = load_project_module("seed-germination", "logbook_page")
SAMPLE = ASSETS_DIR / "seed-germination" / "sample.mp4"


def seed(place, label=1, score=0.99, shift=0.0):
    """A seed on one of the places 0, 1, 2 ... from left to right."""
    left = 0.05 + 0.25 * place + shift
    return logic.Seed(0.3, left, 0.45, left + 0.15, label, score)


def measure(photos, tips=None, minutes=30):
    dish = logic.Dish(minutes)
    tips = tips or [[] for _ in photos]
    readings = [dish.read(i, boxes) for i, boxes in enumerate(photos)]
    return logic.review_context(readings, photos, tips), photos, tips


def write(tmp_path, monkeypatch, measured, **page):
    readings = measured[0]
    frames = [np.full((120, 160, 3), 20 + i, np.uint8) for i in range(len(readings))]
    monkeypatch.setattr(book, "read_frames", lambda source, count: iter(frames[:count]))
    return page_data(book.write_page(tmp_path / "a.html", LogbookPage(**page), "own.mp4",
                                     *measured))


def test_seeds_are_followed_by_place_and_not_by_the_order_of_the_boxes():
    photos = [[seed(1), seed(0)], [seed(0), seed(1, 2, shift=0.02)], [seed(1, 2)], []]
    readings, *_ = measured = measure(photos)
    left, right = book.follow(photos, measured[2], readings)
    assert (left.number, right.number) == (1, 2)
    assert [box and box.label for box in left.seen] == [1, 1, None, None]
    assert [box and box.label for box in right.seen] == [1, 2, 2, None]
    assert left.first is None and right.first == 1
    assert right.sprouted, "as counted when it was last found"


def test_records_results_and_totals(tmp_path, monkeypatch):
    photos = [[seed(0), seed(1), seed(2), seed(3)] for _ in range(12)]
    for i in range(8, 12):
        photos[i][2] = seed(2, 2)
    for i in range(10, 12):
        photos[i][0] = seed(0, 2)
    data = write(tmp_path, monkeypatch, measure(photos))
    assert [(e["title"], e["value"], e["result"]) for e in data["entries"]] == [
        ("Seed 3", 4.0, "sprouted"), ("Seed 1", 5.0, "sprouted"),
        ("Seed 2", None, "not sprouted"), ("Seed 4", None, "not sprouted")]
    assert data["hours"] and data["length"] == 5.5 * 3600
    assert data["entries"][0]["start"] == 4 * 3600
    totals = {t["label"]: t for t in data["totals"]}
    assert totals["Half of the seeds, as counted"]["fixed"] == "5.0 h"
    assert totals["Sprouted, of 4 seeds"]["result"] == "sprouted"
    # the flat photos before each rise are to be looked at, and belong to the seed that rose
    assert data["entries"][0]["facts"]["Photos to look at"] == "2.0 to 4.0 h"
    assert "photos from 2.0 h on" in data["entries"][0]["doubt"]
    assert [e["doubt"] for e in data["entries"][2:]] == ["", ""]
    assert [caption for caption, _ in data["entries"][0]["pictures"]][0].startswith("The photo b")
    assert [v for _, v in data["charts"][0][0]["points"]][-1] == 2


def test_doubts_come_from_the_programs_own_cues(tmp_path, monkeypatch):
    photos = [[seed(0), seed(1), seed(2), seed(3)] for _ in range(10)]
    tip = photos[3][0]
    for i in (4, 6, 7, 8, 9):  # counted, not counted once, counted again
        photos[i][0] = seed(0, 2)
    photos[5][1] = seed(1, 1, 0.8)  # unsure, never counted
    photos[7][2] = seed(2, 2)  # counted once, not at the end
    tips = [[tip] if i == 3 else [] for i in range(10)]
    data = write(tmp_path, monkeypatch, measure(photos, tips))
    doubts = {e["title"]: e["doubt"] for e in data["entries"]}
    assert doubts["Seed 1"] == ("may have sprouted earlier: possible root tip at 1.5 h; "
                                "then not counted at 2.5 h")
    assert doubts["Seed 2"] == "the program was unsure at 2.5 h, not counted"
    assert doubts["Seed 3"].startswith("counted as sprouted at 3.5 h, but not at the end")
    assert doubts["Seed 4"] == ""
    third = next(e for e in data["entries"] if e["title"] == "Seed 3")
    assert third["result"] == "not sprouted" and third["value"] is None


def test_photos_without_a_count_are_gaps_and_a_lost_seed_is_said(tmp_path, monkeypatch):
    photos = [[seed(0), seed(1)], [seed(0), seed(1)], [seed(0)], [seed(0), seed(1)]]
    data = write(tmp_path, monkeypatch, measure(photos, minutes=60))
    assert [v for _, v in data["charts"][0][0]["points"]] == [0, 0, None, 0]
    assert {"start": 1.5 * 3600, "end": 2.5 * 3600, "label": "no count"} in data["spans"]
    assert [e["doubt"] for e in data["entries"]] == ["", "not found in 1 of 4 photos"]
    assert data["totals"][4]["fixed"] == "not yet"


@pytest.mark.parametrize("photos", [[[]], [[], []]])
def test_an_empty_dish_makes_an_empty_page(tmp_path, monkeypatch, photos):
    data = write(tmp_path, monkeypatch, measure(photos))
    assert data["entries"] == [] and data["note"] == ""


def test_a_seed_that_is_sprouted_from_the_start(tmp_path, monkeypatch):
    data = write(tmp_path, monkeypatch, measure([[seed(0, 2)], [seed(0, 2)]]))
    entry, = data["entries"]
    assert entry["value"] == 0 and entry["start"] == 0 and len(entry["pictures"]) == 3


def test_the_strip_shows_at_most_twelve_photos_with_the_cue_among_them():
    photos = [[seed(0, 1, 0.8 if i == 5 else 0.99)] for i in range(40)]
    for i in range(30, 40):
        photos[i] = [seed(0, 2)]
    readings, _, tips = measure(photos)
    place, = book.follow(photos, tips, readings)
    shown = book.strip_photos(place, 40)
    assert len(shown) == 12 and shown[0] == 4 and shown[-1] == 33


def test_stretches_of_photos_are_spoken():
    readings, *_ = measure([[seed(0)]] * 12)
    assert book.spoken([2, 3, 4, 7], readings) == "1.0 to 2.0, 3.5 h"
    assert book.spoken([0, 2, 4, 6, 8], readings) == "0.0, 1.0, 2.0 h and 2 more"


def test_the_page_is_written_only_when_asked_for(tmp_path):
    project = load_project_module("seed-germination", "pipeline")
    boxes = [[[0, 0, 0.5, 0.5, 1, 0.99]], [[0, 0, 0.5, 0.5, 2, 0.99]], []]
    for page in (None, LogbookPage(title="Dish A")):
        config = project.SeedConfig(source=SAMPLE, output_dir=tmp_path, page=page)
        raw = iter(boxes)
        result = run_pipeline(project.SeedPipeline(config, lambda _, raw=raw: next(raw), {}),
                              SAMPLE, tmp_path, max_frames=3)
        assert ("logbook" in result.extras) == (page is not None)
    data = page_data(result.extras["logbook"])
    assert data["title"] == "Dish A"
    assert [(e["value"], e["result"]) for e in data["entries"]] == [(0.5, "sprouted")]
    assert "not found in 1 of 3 photos" in data["entries"][0]["doubt"]
