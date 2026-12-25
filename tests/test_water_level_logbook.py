"""The logbook of the water level: records, doubts, gaps, pictures. Synthetic staff, no footage."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from conftest import load_project_module
from test_finder import page_data
from test_water_level_monitor import scene, staff

from core.logbook import LogbookPage

GAUGE = dict(units="pixel", start=[125, 20], end=[125, 645], upper_cm=200, lower_cm=100,
             width_px=44)


@pytest.fixture(scope="module")
def book():
    return load_project_module("water-level-monitor", "logbook_page")


def reading(minute, level, **changes):
    """A row as the pipeline writes it, ``minute`` after four o'clock."""
    row = {"frame": minute // 30, "elapsed_s": minute * 60.0,
           "captured_at": f"2023-07-02T{4 + minute // 60:02d}:{minute % 60:02d}:00+08:00",
           "level_cm": level, "status": "estimated", "confidence": "strong",
           "reason": "methods agree", "pattern_drop": 0.8, "contrast_only_cm": level, "match": 0.9}
    if level is None:
        row |= {"status": "unclear edge", "confidence": "none", "reason": "unclear edge",
                "pattern_drop": 0.1, "contrast_only_cm": 157.7}
    return row | changes


def write(book, tmp_path, rows, **page):
    album = SimpleNamespace(low=154.65, high=178.05, pictures={})
    return page_data(book.write_page(tmp_path / "a.html", LogbookPage(**page), rows, album))


def test_records_doubts_and_totals(book, tmp_path):
    data = write(book, tmp_path, [
        reading(0, 161.0),
        reading(30, 163.5, confidence="review", reason="possible reflection",
                contrast_only_cm=160.3),
        reading(60, 162.0, confidence="review", reason="possible reflection",
                contrast_only_cm=None),
        reading(90, 162.4, confidence="review", reason="weak alignment", match=0.6),
        reading(120, None),
        reading(150, 160.0)])
    entries = data["entries"]
    assert [e["value"] for e in entries] == [161.0, 163.5, 162.0, 162.4, None, 160.0]
    assert entries[0]["doubt"] == entries[5]["doubt"] == ""
    assert "second method reads 3.2 cm lower" in entries[1]["doubt"]
    assert "found no waterline" in entries[2]["doubt"]
    assert "hard to make out" in entries[3]["doubt"]
    assert entries[4]["doubt"].startswith("no reading: no clear edge")
    # the cross-check of a photo without a reading never becomes its level
    assert "not used" in entries[4]["facts"]["Second method"]
    assert data["value"]["fixable"] and data["clock"] == "2023-07-02T04:00:00"
    totals = {t["label"]: (t["how"], t["fixed"]) for t in data["totals"]}
    assert totals["Highest"] == ("max", "") and totals["Lowest"] == ("min", "")
    assert totals["Time of the highest"] == ("when_max", "")
    assert totals["Time of the lowest"] == ("when_min", "")
    assert totals["Photos with a level, latest at 06:30"][1] == "5 of 6"
    assert [e["group"][:7] for e in entries] == ["Night, "] * 4 + ["Morning"] * 2


def test_unread_and_missing_photos_are_gaps(book, tmp_path):
    rows = [reading(m, None if m == 60 else 160.0) for m in (0, 30, 60, 90, 210, 240)]
    data = write(book, tmp_path, rows)
    assert [(s["label"], s["start"] / 60, s["end"] / 60) for s in data["spans"]] == [
        ("no reading", 45, 75), ("no photo", 105, 195)]
    points = data["charts"][0][0]["points"]
    assert [t / 60 for t, v in points if v is None] == [60, 150]
    assert data["totals"][-1]["label"].endswith("3 missing")
    assert [level for level, _ in data["charts"][0][0]["marks"]] == [178.05, 154.65]


def test_several_days_are_grouped_by_day(book, tmp_path):
    rows = [reading(0, 160.0), reading(30, 161.0, captured_at="2023-07-03T00:10:00+08:00",
                                      elapsed_s=72600.0)]
    data = write(book, tmp_path, rows)
    assert data["group"] == "Day"
    assert [e["group"] for e in data["entries"]] == ["2 Jul 2023", "3 Jul 2023"]
    assert data["totals"][-1]["label"] == "Photos with a level, latest at 3 Jul, 00:10"


def test_own_video_without_a_clock_or_a_level(book, tmp_path):
    rows = [reading(m, None, captured_at="", elapsed_s=float(m)) for m in (0, 30, 60)]
    data = write(book, tmp_path, rows)
    assert data["clock"] is None and data["group"] == "" and data["note"] == ""
    assert [t["fixed"] for t in data["totals"]] == ["", "0 of 3"]
    assert data["spans"] == [{"start": 0, "end": 60, "label": "no reading"}]
    assert all(e["doubt"] for e in data["entries"])


def test_the_close_up_carries_the_line_and_a_scale(book):
    logic = load_project_module("water-level-monitor")
    found = logic.Reader(staff(), dry_frame=scene(645)[:, :, 0]).read(scene())
    view = book.close_up(scene(), staff(), found, 105, 150)
    assert view.shape == (540, 720, 3)
    # the waterline is in the middle: staff above it, water below
    assert view[255, 360].mean() > view[290, 360].mean()
    assert (view[270, 300 - 60] == book.AGREED).all()
    empty = book.close_up(scene(), staff(), logic.Reading("unclear edge"), 105, 150)
    assert not (empty == book.AGREED).all(axis=2).any()


def test_dark_photos_are_brightened_and_say_so(book):
    album = book.Album(staff(), 105, 150)
    logic = load_project_module("water-level-monitor")
    album.add(0, scene(), logic.Reading("weak match"))
    album.add(1, scene() // 10, logic.Reading("weak match"))
    assert [c for c, _ in album.pictures[0]] == ["The part it can read", "Whole photo"]
    captions = [c for c, _ in album.pictures[1]]
    assert captions == ["The part it can read, brightened", "The part it can read, as taken",
                        "Whole photo, brightened"]
    light, taken = (cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1).mean()
                    for _, jpeg in album.pictures[1][:2])
    assert light > 4 * taken


def test_only_so_many_photos_carry_pictures(book):
    logic = load_project_module("water-level-monitor")
    album = book.Album(staff(), 105, 150, most=3)
    for index in range(9):
        album.add(index, scene(), logic.Reading("weak match"))
    assert list(album.pictures) == [0, 4, 8]


def test_the_page_is_written_only_when_asked_for(tmp_path):
    from core.runner import run_pipeline
    from core.video import VideoWriter

    module = load_project_module("water-level-monitor", "pipeline")
    source = tmp_path / "own.mp4"
    with VideoWriter(source, fps=2) as out:
        for frame in (scene(), np.zeros_like(scene()), scene(y=420)):
            out.write(frame)
    for page in (None, LogbookPage(title="My staff")):
        config = module.WaterConfig(source=source, output_dir=tmp_path, gauge=GAUGE, page=page)
        result = run_pipeline(module.WaterLevelPipeline(config), source, tmp_path)
        assert ("logbook" in result.extras) == (page is not None)
    data = page_data(result.extras["logbook"])
    assert data["title"] == "My staff" and data["length"] == 1.0
    assert data["entries"][0]["value"] < data["entries"][2]["value"]
    assert "contrast only" in data["entries"][0]["doubt"]
    assert data["entries"][1]["value"] is None and data["entries"][1]["pictures"]
