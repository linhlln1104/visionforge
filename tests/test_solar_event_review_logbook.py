"""The logbook of solar-event-review: one record per measured drop, a cause only a person gives."""

from __future__ import annotations

import base64
from datetime import datetime, timedelta

import cv2
import numpy as np
import pytest
from conftest import REPO_ROOT, load_project_module
from test_finder import page_data

from core.config import load_config
from core.logbook import LogbookPage
from core.runner import run_pipeline
from core.video import VideoWriter

PROJECT = "solar-event-review"
logic = load_project_module(PROJECT)
logbook = load_project_module(PROJECT, "logbook_page")
pipeline = load_project_module(PROJECT, "pipeline")
CONFIG = REPO_ROOT / "projects" / PROJECT / "config.yaml"


def make_page(tmp_path, readings, threshold=3.0, **page):
    losses, drops = logic.measure(readings, threshold)
    sky = {i: logbook.sky_photo(np.full((60, 80, 3), min(255, i * 2), np.uint8))
           for drop in drops for i in range(drop.peak, drop.after + 1)}
    out = logbook.write_page(tmp_path / "a_logbook.html", LogbookPage(**page), readings, losses,
                             drops, logic.gaps(readings), sky, threshold)
    return page_data(out)


def series(values, start="2021-06-03T12:00"):
    first = datetime.fromisoformat(start)
    return [logic.Reading(first + timedelta(minutes=i), kw) for i, kw in enumerate(values)]


def picture(entry, number):
    data = np.frombuffer(base64.b64decode(entry["pictures"][number][1]), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def test_the_sample_has_five_drops_and_no_cause(tmp_path):
    config = load_config(CONFIG, pipeline.SolarConfig)
    readings, _ = logic.load_meter(config.meter)
    data = make_page(tmp_path, readings, config.threshold_kw)
    assert data["clock"] == "2017-12-25T11:37:00" and data["length"] == 93 * 60
    assert len(data["charts"]) == 1 and len(data["charts"][0][0]["points"]) == 94
    assert data["spans"] == [] and data["group"] == ""
    entries = data["entries"]
    assert [entry["start"] / 60 for entry in entries] == [35, 43, 50, 55, 71]
    assert all(entry["end"] - entry["start"] == 300 for entry in entries)
    assert [round(entry["value"], 2) for entry in entries] == [4.44, 3.81, 5.65, 4.78, 11.47]
    # the program never names a cause: every drop waits for a person
    assert {entry["result"] for entry in entries} == {"not answered"}
    assert all(entry["doubt"].startswith("a person has to name the cause") for entry in entries)
    assert [("drop 3" in entry["doubt"]) for entry in entries] == [False, False, False, True, False]
    assert [result["name"] for result in data["results"]] == \
        ["not answered", "cloud", "plant or meter", "cannot tell"]
    assert [result["open"] for result in data["results"]] == [True, False, False, False]
    assert not data["value"]["fixable"]  # the meter measured it
    assert entries[4]["facts"] == {
        "Before": "18.07 kW at 12:48", "After": "6.60 kW at 12:53",
        "Lost": "63 % of the power", "3 kW down after": "2 min",
        "Back at that level": "not by 13:10, the end of the data",
        "Steepest minute": "8.00 kW, 12:49 to 12:50", "Camera clock": "2 s ahead of the meter"}
    assert entries[0]["facts"]["Back at that level"] == "12:19, 2 min later"
    assert {total["label"]: total["fixed"] for total in data["totals"]} == {
        "Drops": "", "Largest drop": "", "Cause not named": "", "Power data missing": "none"}


def test_the_first_picture_shows_the_sky_before_and_after_side_by_side(tmp_path):
    entry = make_page(tmp_path, series([9, 9, 9, 9, 9, 9, 7, 6, 5, 4]))["entries"][0]
    assert [caption for caption, _ in entry["pictures"]] == \
        ["Before and after", "Minute by minute", "Before, 12:04", "After, 12:09"]
    pair = picture(entry, 0)
    height, width = pair.shape[:2]
    assert width > 1.7 * height
    left, right = pair[height // 3, width // 4].mean(), pair[height // 3, 3 * width // 4].mean()
    assert left == pytest.approx(8, abs=4) and right == pytest.approx(18, abs=4)
    six = picture(entry, 1)
    assert six[600, 1000].mean() == pytest.approx(18, abs=4)  # the sixth minute, bottom right


def test_missing_minutes_are_shaded_and_break_the_line(tmp_path):
    readings = series([None, 9, 9, 9, 8, 7, 6, 3, 3, 3, None, None, 3, 3, 9.5])
    del readings[12]  # 12:12 has no row at all
    data = make_page(tmp_path, readings)
    assert [(span["start"], span["end"]) for span in data["spans"]] == \
        [(0, 30), (570, 690), (690, 750)]
    assert [span["label"] for span in data["spans"]] == \
        ["No power value", "No power value", "Minutes missing"]
    points = data["charts"][0][0]["points"]
    assert [t for t, kw in points if kw is None] == [0, 600, 660, 720]
    assert data["totals"][3]["fixed"] == "4 min"
    facts = data["entries"][0]["facts"]
    assert facts["Back at that level"] == "12:14, 7 min later, with minutes missing before"
    assert facts["Camera clock"] == "not known"


def test_several_days_are_grouped_by_day(tmp_path):
    values = [9, 9, 9, 8, 7, 3, 3, 3, 3, 9]
    evening, morning = series(values, "2021-06-03T18:00"), series(values, "2021-06-04T07:00")
    data = make_page(tmp_path, evening + morning)
    assert data["group"] == "Day"
    assert [entry["group"] for entry in data["entries"]] == ["3 Jun 2021", "4 Jun 2021"]
    assert data["totals"][3]["fixed"] == "12 h 50 min"
    entry = make_page(tmp_path, series([9] * 5 + [3] * 4) + morning)["entries"][0]
    assert entry["facts"]["Back at that level"] == \
        "07:00 on 4 Jun 2021, 18 h 55 min later, with minutes missing before"


def test_a_quiet_recording_has_a_curve_and_no_record(tmp_path):
    data = make_page(tmp_path, series([5, 5, 6, 6, 5, 5, 5]))
    assert data["entries"] == [] and len(data["charts"][0][0]["points"]) == 7


def write_recording(tmp_path):
    source, meter = tmp_path / "own.mp4", tmp_path / "own.csv"
    rows = ["frame,timestamp,kw"]
    with VideoWriter(source, fps=3) as writer:
        for i, kw in enumerate([9, 9, 7, 6, 5, 4]):
            rows.append(f"{i},2021-06-03T12:0{i},{kw}")
            writer.write(np.full((60, 80, 3), i * 36, np.uint8))
    meter.write_text("\n".join(rows))
    return source, meter


def test_without_a_page_section_no_page_is_written(tmp_path):
    source, meter = write_recording(tmp_path)
    config = pipeline.SolarConfig(source=source, meter=meter, output_dir=tmp_path)
    result = run_pipeline(pipeline.SolarEventPipeline(config), source, tmp_path)
    assert result.summary["events"] == 1
    assert "logbook" not in result.extras and not list(tmp_path.glob("*.html"))


def test_the_command_drops_the_sample_note_for_an_own_recording(tmp_path, monkeypatch, capsys):
    source, meter = write_recording(tmp_path)
    command = ["run.py", "--source", str(source), "--meter", str(meter), "--output-dir",
               str(tmp_path)]
    main = load_project_module(PROJECT, "run").main
    monkeypatch.setattr("sys.argv", command)
    main()
    page = tmp_path / "own_logbook.html"
    assert f"open     {page}" in capsys.readouterr().out
    data = page_data(page)
    assert data["note"] == "" and data["title"] == "Solar plant logbook"
    assert len(data["entries"]) == 1 and len(data["entries"][0]["pictures"]) == 4
    monkeypatch.setattr("sys.argv", [*command, "--set", "page.note=Our own roof"])
    main()
    assert page_data(page)["note"] == "Our own roof"
    page.unlink()
    monkeypatch.setattr("sys.argv", [*command, "--set", "page=null"])
    main()
    assert not page.exists()


def test_the_app_keeps_the_note_for_the_sample_only(tmp_path):
    app = load_project_module(PROJECT, "app")
    sample = app.DEFAULTS
    assert "SKIPP'D" in app.logbook_settings(sample.source, sample.meter).note
    source, meter = write_recording(tmp_path)
    assert app.logbook_settings(source, sample.meter).note == ""
    assert app.logbook_settings(sample.source, meter).note == ""
    assert len(app.clear()) == 8  # one value per output of the app
