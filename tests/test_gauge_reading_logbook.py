"""The gauge log: alarms with their worst moment, regular readings, stretches without a reading,
jumps, several gauges. Drawn dials, no footage."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
from conftest import PROJECTS_DIR, load_project_module
from test_finder import page_data
from test_gauge_reading import CX, CY, H, R, W, dial_image, logic, pipeline_mod

from core.config import load_config
from core.video import VideoInfo

FPS = 10.0
SCALE = logic.Calibration([logic.Mark(225, 0), logic.Mark(135, 10)])
BLANK = None
"""A frame on which the needle is missing."""


def gauge(name="boiler", unit="bar", **changes) -> dict:
    return {"name": name, "unit": unit, "decimals": 2,
            "dial": {"start": [CX, CY], "end": [CX, CY - R], "units": "pixel"},
            "calibration": [{"angle": 225, "value": 0}, {"angle": 135, "value": 10}],
            "alarms": [{"name": "pressure", "above": 7, "clear": 6, "hold_seconds": 0.2}],
            **changes}


def run(tmp_path, values, gauges=None, **config):
    """The files of a run over one drawn dial that shows ``values``, ten a second."""
    config = {"page": {"title": "Boiler"}, "page_every_seconds": 1.0, **config}
    pipe = pipeline_mod.GaugeReadingPipeline(pipeline_mod.GaugeReadingConfig(
        source=tmp_path / "own.mp4", output_dir=tmp_path, gauges=gauges or [gauge()], **config))
    pipe.start(VideoInfo(W, H, FPS, len(values)))
    for index, value in enumerate(values):
        pipe.process(dial_image(0 if value is BLANK else SCALE.angle(value),
                                needle=value is not BLANK), index)
    return pipe, pipe.finish(tmp_path, "own")


def book(tmp_path, values, gauges=None, **config):
    pipe, files = run(tmp_path, values, gauges, **config)
    return pipe, page_data(files["logbook"])


def kinds(data) -> list[tuple[str, str]]:
    return [(entry["title"], entry["result"]) for entry in data["entries"]]


def test_an_alarm_waits_for_an_answer_with_its_worst_moment(tmp_path):
    values = [2.0] * 11 + [4.0, 6.0, 7.5, 8.0, 8.5, 8.0, 7.5, 5.0] + [4.0] * 6
    pipe, data = book(tmp_path, values)
    event, = pipe.event_rows()
    alarm = next(e for e in data["entries"] if e["id"] == "a1")
    assert (alarm["title"], alarm["result"]) == ("Alarm 1, pressure", "new alarm")
    assert round(alarm["value"], 2) == event["peak"] == pytest.approx(8.5, abs=0.05)
    assert (alarm["start"], alarm["end"], alarm["at"]) == (event["start_s"], event["end_s"], 1.5)
    assert alarm["doubt"].startswith("over 7 bar for 0.5 s: real or false?")
    assert alarm["facts"]["Limit"] == "over 7 bar, off again under 6"
    assert [caption for caption, _ in alarm["pictures"]] == ["The worst moment", "The dial alone"]
    waits = {result["name"]: (result["open"], result["counts"]) for result in data["results"]}
    assert waits["new alarm"] == (True, True) and waits["reading"] == (False, False)
    totals = {t["label"]: (t["how"], t["result"], t["fixed"]) for t in data["totals"]}
    assert totals["Alarms"] == ("count", "", "")
    assert totals["Time in alarm"] == ("time", "", "")
    assert totals["Latest reading"] == ("last", "reading", "")
    assert totals["Boiler, max"][2] == f"{pipe.table()[0]['max']:.2f} bar"
    # one gauge: its unit is on every value, and nothing is grouped
    assert data["value"] == {"label": "Reading", "unit": "bar", "digits": 2, "fixable": True}
    assert data["group"] == "" and not any(e["group"] for e in data["entries"])
    assert data["charts"][0][0]["marks"] == [[7, "Pressure over 7"]]


def test_regular_readings_are_those_of_the_table(tmp_path):
    pipe, data = book(tmp_path, [3.0 + 0.02 * k for k in range(35)])
    assert kinds(data) == [(f"Reading {n}", "reading") for n in (1, 2, 3, 4)]
    rows = {row["time_s"]: row["boiler_value"] for row in pipe.rows}
    for entry in data["entries"]:
        assert entry["value"] == pytest.approx(rows[entry["start"]], abs=1e-3)
        assert entry["doubt"] == "" and entry["end"] is None and entry["clip"] is None
        assert entry["facts"]["Read the other way"].endswith("bar by its direction")
        assert len(entry["pictures"]) == 2
    assert [entry["start"] for entry in data["entries"]] == [0, 1, 2, 3]
    assert data["length"] == 3.5 and data["note"] == ""


def test_with_many_readings_every_second_round_is_left_out(tmp_path):
    _, data = book(tmp_path, [3.0] * 30, page_every_seconds=0.1, page_readings=8)
    starts = [entry["start"] for entry in data["entries"]]
    assert len(starts) <= 8
    assert np.diff(starts) == pytest.approx([0.4] * (len(starts) - 1))


def test_a_stretch_without_a_needle_is_a_record_and_a_gap(tmp_path):
    values = [3.0] * 8 + [BLANK] * 5 + [3.0] * 12 + [BLANK] + [3.0] * 4
    _, data = book(tmp_path, values)
    lost = [e for e in data["entries"] if e["title"] == "Not read"]
    assert len(lost) == 1, "a single frame is not worth a record"
    assert (lost[0]["start"], lost[0]["end"], lost[0]["value"]) == (0.8, 1.3, None)
    assert lost[0]["doubt"] and lost[0]["pictures"]
    assert data["spans"] == [{"start": 0.8, "end": 1.3, "label": "Boiler not read"}]
    assert sum(v is None for _, v in data["charts"][0][0]["points"]) == 6
    # the round that fell into the stretch is read as soon as the needle is back
    assert [e["start"] for e in data["entries"] if e["title"] != "Not read"] == [0, 1.3, 2]


def test_nothing_was_ever_read(tmp_path):
    _, data = book(tmp_path, [BLANK] * 12)
    assert [e["title"] for e in data["entries"]] == ["Not read"]
    assert data["entries"][0]["end"] == data["length"] == 1.2
    assert {t["label"]: t["fixed"] for t in data["totals"]}["Boiler, max"] == "none"


def test_a_jump_shows_the_dial_before_and_after(tmp_path):
    _, data = book(tmp_path, [2.0] * 5 + [6.0] * 8)
    jump, = [e for e in data["entries"] if e["title"] == "Jump"]
    assert (jump["start"], jump["end"], jump["at"]) == (0.4, 0.5, 0.5)
    assert jump["value"] == pytest.approx(6, abs=0.05)
    assert jump["doubt"].startswith("jumped from 2.0") and "too fast" in jump["doubt"]
    assert [caption for caption, _ in jump["pictures"]] == ["After the jump", "Before it"]


def test_doubts_come_from_the_marks_and_the_speed(tmp_path):
    # the marks end at 2 bar here, so the needle at 1 is outside them
    short = gauge(calibration=[{"angle": SCALE.angle(2), "value": 2},
                               {"angle": 135, "value": 10}])
    _, data = book(tmp_path, [1.0] * 9 + [1.0 + 0.6 * k for k in range(8)], [short])
    first, second = data["entries"][:2]
    assert first["doubt"].startswith("under 2.00 bar, the last mark it was given")
    assert second["doubt"].endswith("the needle was moving fast, so it can be blurred")


def test_gauges_with_different_units_are_kept_apart(tmp_path):
    other = gauge("PT-7 return", "°C", alarms=[], decimals=1, calibration=[
        {"angle": 225, "value": 0}, {"angle": 135, "value": 100}])
    _, data = book(tmp_path, [3.0] * 12, [gauge(), other])
    assert data["group"] == "Gauge" and data["value"]["unit"] == ""
    assert [e["group"] for e in data["entries"]] == ["Boiler", "PT-7 return"] * 2
    assert [e["unit"] for e in data["entries"]] == ["bar", "°C"] * 2
    assert [[c["unit"] for c in chart] for chart in data["charts"]] == [["bar"], ["°C"]]
    assert "Latest reading" not in {t["label"] for t in data["totals"]}
    # with the same unit they share a chart, and the marks say whose they are
    _, data = book(tmp_path, [3.0] * 12, [gauge(), gauge("return")])
    (chart,) = data["charts"]
    assert [curve["label"] for curve in chart] == ["Boiler", "Return"]
    assert chart[1]["marks"] == [[7, "Return: pressure over 7"]]
    assert data["value"]["unit"] == "bar"


def test_an_alarm_that_is_still_on_and_one_from_below(tmp_path):
    low = gauge(alarms=[{"name": "low", "below": 3}])
    pipe, data = book(tmp_path, [5.0, 4.0, 2.5, 2.0, 2.2], [low])
    alarm = next(e for e in data["entries"] if e["id"] == "a1")
    assert alarm["value"] == pytest.approx(2, abs=0.05) and alarm["at"] == 0.3
    assert alarm["facts"]["At the end"] == "still on" and pipe.event_rows()[0]["open"]
    assert alarm["pictures"] and alarm["doubt"].startswith("under 3 bar")
    assert "Boiler, min" in {t["label"] for t in data["totals"]}


def test_a_swing_that_ends_before_the_hold_time_leaves_nothing(tmp_path):
    pipe, data = book(tmp_path, [6.0, 7.4, 6.0, 5.5, 6.5, 7.2, 7.3, 7.4, 7.2, 5.0])
    assert len(pipe.event_rows()) == 1
    alarm, = [e for e in data["entries"] if e["result"] == "new alarm"]
    assert alarm["at"] == 0.7, "the first swing was as high, but it was no alarm"


def test_the_picture_shows_what_was_read(tmp_path):
    page = load_project_module("gauge-reading", "logbook_page")
    pipe, _ = run(tmp_path, [5.0])
    state = pipe.gauges[0]
    shot = page.Shot(0.0, dial_image(SCALE.angle(5.0)), state.dial, state.reading, state.value,
                     True)
    drawn, plain = page.dial_view(shot, state), page.dial_view(shot, state, drawn=False)
    assert drawn.shape == plain.shape == (540, 720, 3)
    # the needle points straight up: the thin line lies in it and leaves its edges white
    row = drawn[160, 345:376].astype(int)
    assert (np.abs(row - page.SURE).sum(axis=1) < 60).any()
    assert (row.min(axis=1) > 200).any()
    assert (cv2.absdiff(drawn, plain).max(axis=2) > 60).mean() < 0.05


def test_the_page_is_written_only_when_asked_for(tmp_path):
    _, files = run(tmp_path, [3.0] * 3, page=None)
    assert set(files) == {"readings", "events", "chart"}
    config = load_config(PROJECTS_DIR / "gauge-reading" / "config.yaml",
                         pipeline_mod.GaugeReadingConfig)
    assert config.page.title == "Gauge log" and "mixkit.co" in config.page.note
    json.dumps(config.model_dump(mode="json"))  # the app builds its config from this


@pytest.mark.parametrize("flags, note", [
    ([], "A car's dashboard"), (["--source", "own.mp4"], ""),
    (["--source", "own.mp4", "--set", "page.note=Boiler room 2"], "Boiler room 2"),
    (["--source", "own.mp4", "--set", "page=null"], None)])
def test_the_note_about_the_sample_stays_with_the_sample(monkeypatch, flags, note):
    module = load_project_module("gauge-reading", "run")
    seen = {}

    def stop(pipeline, *args, **kwargs):
        seen["page"] = pipeline.config.page
        raise SystemExit

    monkeypatch.setattr(module, "run_pipeline", stop)
    monkeypatch.setattr("sys.argv", ["run.py", *flags])
    with pytest.raises(SystemExit):
        module.main()
    assert seen["page"] is None if note is None else seen["page"].note.startswith(note)
    assert note != "" or seen["page"].note == ""
