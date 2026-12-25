"""The page of a measuring point in ``motion-magnification``: spectrum in pixels, second peak,
packed windows, saved records. Analytic signals and one short synthetic video."""

from __future__ import annotations

import base64
import json
import re
import sys

import cv2
import numpy as np
import pytest
from conftest import PROJECTS_DIR, load_project_module

from core.config import NULL, load_config
from core.runner import run_pipeline
from core.video import VideoWriter

NAME = "motion-magnification"
logic = load_project_module(NAME)
page = load_project_module(NAME, "point_page")
pipeline = load_project_module(NAME, "pipeline")
CONFIG = PROJECTS_DIR / NAME / "config.yaml"


def page_data(path):
    text = path.read_text(encoding="utf-8")
    line = next(line for line in text.splitlines() if line.startswith("const DATA="))
    return json.JSONDecoder().raw_decode(line[len("const DATA="):])[0]


def record(**changes):
    return {"kind": page.KIND, "take": "abc", "name": "Pump 3", "hz": 2.0, "px": 0.4,
            "rate": 30.0, "seconds": 20.0, "roi": [0.1, 0.2, 0.3, 0.4], "band": [0.5, 6],
            "spectrum": {"hz": [1.0, 2.0], "px": [0.01, 0.4]}} | changes


def test_the_spectrum_is_in_pixels_and_agrees_with_the_measured_peak():
    t = np.arange(300) / 30
    x = 5 + 0.02 * t + 0.4 * np.sin(2 * np.pi * 2.5 * t) + 0.1 * np.cos(2 * np.pi * 6 * t)
    amplitude = page.swings(t, x, np.array([2.5, 6.0, 4.0]))
    assert amplitude == pytest.approx([0.4, 0.1, 0], abs=0.01)
    fit = logic.measure(t, x, 11, 0.5, 8, 4)
    assert page.swings(t, x, np.array([fit.hz]))[0] == pytest.approx(fit.peak_px, abs=1e-6)


def test_thinning_never_loses_the_peak():
    frequency = np.round(np.arange(0.4, 8, 0.001), 3)
    values = np.where(np.isclose(frequency, 3.217), 1.0, 0.01)
    values[np.isclose(frequency, 3.218)] = 2.0  # the neighbour is higher
    hz, px = page.thinned(frequency, values, 3.217)
    assert len(hz) <= page.BINS + 1 and hz == sorted(hz)
    assert px[hz.index(3.217)] == 1.0 and px[hz.index(3.218)] == 2.0
    assert page.thinned(np.array([]), np.array([]), None) == ([], [])


def test_a_second_movement_is_told_from_a_copy_of_the_main_one():
    even = np.arange(400) / 20
    two = 5 + 0.4 * np.sin(2 * np.pi * even) + 0.2 * np.sin(2 * np.pi * 5 * even)
    fit = logic.measure(even, two, 11, 0.4, 8, 6)
    second = page.second_peak(fit, page.swings(fit.time, fit.x, fit.frequency))
    assert second["hz"] == pytest.approx(5, abs=0.01)
    assert second["left"] == pytest.approx(second["px"], abs=0.01)
    # gaps of 34 and 69 ms in turn, like the sample: one sine shows a copy near 8 Hz
    uneven = np.cumsum(np.resize([0.034, 0.069], 400))
    fit = logic.measure(uneven, 5 + 0.4 * np.sin(2 * np.pi * uneven), 11, 0.4, 8.8, 6)
    second = page.second_peak(fit, page.swings(fit.time, fit.x, fit.frequency))
    assert second["hz"] > 8 and second["px"] > 0.05 and second["left"] < 0.001


def make_video(path, swing=0.6, frames=100):
    """A bright vertical line that swings at 2 Hz, 25 frames a second."""
    with VideoWriter(path, fps=25) as writer:
        for index in range(frames):
            xx = np.arange(160)
            x = 80 + swing * np.sin(2 * np.pi * 2 * index / 25)
            row = 30 + 180 * np.exp(-0.5 * ((xx - x) / 1.5) ** 2)
            frame = np.tile(row.astype(np.uint8), (96, 1))
            writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    return path


def run(tmp_path, source, **changes):
    config = pipeline.MotionConfig(source=source, output_dir=tmp_path, roi=(70, 30, 90, 50),
                                   units="pixel", low_hz=0.8, high_hz=6, **changes)
    return run_pipeline(pipeline.MotionMagnificationPipeline(config), source, tmp_path)


def test_a_run_writes_what_was_measured(tmp_path):
    result = run(tmp_path, make_video(tmp_path / "line.mp4"),
                 page={"title": "T", "earlier": [record()]})
    data = page_data(result.extras["measuring point"])
    assert data["hz"] == result.summary["frequency_hz"] == pytest.approx(2, abs=0.02)
    assert data["px"] == pytest.approx(result.summary["peak_px"], abs=1e-5)
    assert data["share"] == pytest.approx(result.summary["max_power"], abs=1e-4)
    peak = data["spectrum"]["hz"].index(data["hz"])
    assert data["spectrum"]["px"][peak] == pytest.approx(data["px"], abs=2e-4)
    assert len(data["times"]) == len(data["x"]) == len(data["wave"]) == 100
    width, height, code = data["patch"]
    assert (width, height) == (21, 21) and data["box"] == [70, 30, 90, 50]
    patches = np.frombuffer(base64.b64decode(code), np.uint8).reshape(100, height, width)
    assert np.ptp(patches[:, 10].argmax(axis=1)) >= 1  # the line moves inside the window
    assert data["most"] > data["gain"] == 6 and data["why"] == ""
    assert data["earlier"][0]["name"] == "Pump 3"
    # the window is found again from the saved fractions
    again = pipeline.MotionConfig(source="x.mp4", roi=data["roi"], units="relative",
                                  output_dir=tmp_path)
    assert again.pixels(160, 96) == (70, 30, 90, 50)


def test_a_withheld_result_says_why_and_offers_nothing_to_enlarge(tmp_path):
    result = run(tmp_path, make_video(tmp_path / "still.mp4", swing=0), page={})
    data = page_data(result.extras["measuring point"])
    assert data["hz"] is None and data["px"] is None and data["halves"] is None
    assert data["most"] == 1 and data["second"] is None and not any(data["wave"])
    assert data["why"] in page.REASONS.values()


def test_no_page_section_means_no_page(tmp_path):
    result = run(tmp_path, make_video(tmp_path / "line.mp4", frames=40))
    assert "measuring point" not in result.extras
    assert load_config(CONFIG, pipeline.MotionConfig, {"page": NULL}).page is None


def test_records_are_checked(tmp_path):
    saved = tmp_path / "pump.json"
    saved.write_text(json.dumps(record(turns=1480, later_key=1)))
    assert page.read_record(saved).turns == 1480
    for bad in (record(kind="other"), record(spectrum={"hz": [1], "px": []}), {"a": 1}):
        saved.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="not a saved measuring point"):
            page.read_record(saved)


def test_point_measures_the_same_window_and_drops_the_sample_note(tmp_path, monkeypatch, capsys):
    source = make_video(tmp_path / "next.mp4")
    saved = tmp_path / "pump.json"
    saved.write_text(json.dumps(record(roi=[70 / 159, 30 / 95, 90 / 159, 50 / 95])))
    cli = load_project_module(NAME, "run")
    monkeypatch.setattr(sys, "argv", ["run.py", "--source", str(source), "--point", str(saved),
                                      "--output-dir", str(tmp_path / "out")])
    cli.main()
    assert "open    " in capsys.readouterr().out
    data = page_data(tmp_path / "out" / "next_point.html")
    assert data["box"] == [70, 30, 90, 50] and data["band"] == [0.5, 6]
    assert data["title"] == data["note"] == "" and len(data["earlier"]) == 1


def test_the_sample_page_names_its_source():
    config = load_config(CONFIG, pipeline.MotionConfig)
    assert "Darklanlan" in config.page.note and "CC0" in config.page.note
    assert config.page.for_other_video({"page.title"}).title == config.page.title


def test_the_template_has_every_element_it_looks_for():
    text = (PROJECTS_DIR / NAME / "point.html").read_text(encoding="utf-8")
    player = (PROJECTS_DIR.parent / "core/player.js").read_text(encoding="utf-8")
    ids = set(re.findall(r'\bid="([\w-]+)"', text + player))
    assert set(re.findall(r'\$\("([\w-]+)"\)', text + player)) <= ids
    assert "\r" not in text and not re.search(r"""(src|href)=["']https?://""", text)
