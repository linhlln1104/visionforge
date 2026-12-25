"""The specimen page of ``strain-map``: bands, packed grid, gauges and what is dropped for another
video. Synthetic grids and one short synthetic video; no model is involved."""

from __future__ import annotations

import base64
import json
import re

import cv2
import numpy as np
import pytest
from conftest import PROJECTS_DIR, load_project_module

from core.config import NULL, load_config
from core.runner import run_pipeline
from core.video import VideoInfo, VideoWriter

NAME = "strain-map"
logic = load_project_module(NAME)
bands = load_project_module(NAME, "bands")
page = load_project_module(NAME, "specimen_page")
pipeline = load_project_module(NAME, "pipeline")
RULES = bands.BandRules(frames=5, growth=0.7, places=4)


def page_data(path):
    text = path.read_text(encoding="utf-8")
    line = next(line for line in text.splitlines() if line.startswith("const DATA="))
    return json.JSONDecoder().raw_decode(line[len("const DATA="):])[0]


def unpack(code, kind):
    return np.frombuffer(base64.b64decode(code), kind)


def field(frames=80, step=2.0, pace=1, start=20, places=range(23)):
    """Every place grows by ``step`` within 4 frames; the next place starts ``pace`` later."""
    local = np.zeros((frames, 23, 9))
    for order, place in enumerate(places):
        ramp = np.clip((np.arange(frames) - start - order * pace) / 4, 0, 1) * step
        local[:, place] = ramp[:, None]
    return local


def test_a_band_that_runs_along_the_strip_is_one_record():
    found = bands.find_bands(field(), RULES)
    assert len(found) == 1
    band = found[0]
    assert band["places"] == [0, 22] and band["way"] == "right" and not band["open"]
    assert 20 <= band["start"] <= 24 and 44 <= band["end"] <= 48
    assert band["grew"] == pytest.approx(2.0) and band["fastest"] == pytest.approx(2.0)
    assert [place for _, place in band["path"]] == list(range(23))
    back = bands.find_bands(field(places=range(22, -1, -1)), RULES)
    assert back[0]["way"] == "left"


def test_even_growth_short_pieces_and_a_band_that_stays():
    even = np.tile(np.linspace(0, 10, 100)[:, None, None], (1, 23, 9))  # 0.5 points in 5 frames
    assert bands.find_bands(even, RULES) == []
    assert bands.find_bands(np.zeros((3, 23, 9)), RULES) == []
    assert bands.find_bands(field(places=range(10, 13)), RULES) == []  # three places only
    stays = bands.find_bands(field(places=range(10, 16), pace=0, start=74), RULES)
    assert stays[0]["way"] == "stays" and stays[0]["open"]


def test_places_with_too_few_cells_break_a_band():
    local = field()
    local[:, 11, :5] = np.nan  # four of nine cells left
    found = bands.find_bands(local, RULES)
    assert [band["places"] for band in found] == [[0, 10], [12, 22]]
    assert np.isnan(bands.along(local)[:, 11]).all()
    empty = np.full((20, 23, 9), np.nan)
    assert bands.find_bands(empty, RULES) == []


@pytest.fixture
def recorded(tmp_path):
    """Six frames: the grid shifts by 3 px and stretches by 1 % per frame; the last is lost."""
    image = np.zeros((1000, 400), np.uint8)
    image[:, 100:300] = 100
    origin = logic.initial_grid(image)
    settings = page.SpecimenPage(title="T", gauges=[
        {"name": "A", "kind": "area", "at": [[0.2, 0], [0.4, 1]]}])
    info = VideoInfo(width=400, height=1000, fps=20, total_frames=6)
    recorder = page.SpecimenRecorder(settings, info)
    rows, readings, points = [], [], []
    for index in range(6):
        grid = origin * (1, 1 + 0.01 * index) + (0, 3 * index)
        good = np.ones(len(origin), bool)
        good[:5] = index != 4
        reading = logic.measure(origin, grid, good, index == 5) if index else None
        recorder.add(image, index, grid, good)
        points.append(grid)
        readings.append(reading)
        rows.append({"frame": index, "status": reading.status if reading else "reference",
                     "valid_cells": reading.valid if reading else None,
                     "gauge_percent": reading.gauge if reading else None})
    written = recorder.finish(tmp_path, "s", rows, readings)
    return page_data(written["specimen page"]), np.array(points), readings, written


def test_the_page_holds_the_measured_grid(recorded):
    data, points, readings, written = recorded
    assert set(written) == {"specimen page"}
    assert (data["rows"], data["cols"], data["width"], data["height"]) == (25, 9, 1000, 400)
    moved = unpack(data["moved"], "<i2").reshape(6, 225, 2) * data["unit"]
    lying = np.array(data["origin"]) + moved
    np.testing.assert_allclose(lying[..., 0], points[..., 1], atol=0.005)  # the strip lies flat
    np.testing.assert_allclose(lying[..., 1], 399 - points[..., 0], atol=0.005)
    cells = unpack(data["cells"], "<u2").reshape(6, 23, 9)
    assert (cells[0] == 5000).all()
    np.testing.assert_allclose(cells[3] / 1000 - 5, readings[3].local, atol=0.0006)
    assert (cells[4] == page.LOST).sum() == np.isnan(readings[4].local).sum() == 5
    good = np.unpackbits(unpack(data["good"], "u1").reshape(6, -1), axis=1)[:, :225]
    assert good.sum(axis=1).tolist() == [225, 225, 225, 225, 220, 225]


def test_the_page_starts_at_the_last_reading_and_says_why_one_is_missing(recorded):
    data, _, _, _ = recorded
    assert data["overall"][0] is None and data["overall"][3] == pytest.approx(3, abs=0.01)
    assert data["overall"][4] is None and data["overall"][5] is None
    assert data["status"] == ["reference", *["measured"] * 3, "few_spans", "dark_gap"]
    assert set(data["status"][4:]) <= set(data["reasons"])
    assert data["start"] == pytest.approx(3 / 20)
    assert data["gauges"][0]["at"] == [[0.2, 0], [0.4, 1]]


def test_gauges_are_checked_and_read_back(tmp_path):
    with pytest.raises(ValueError, match="expected 2 place"):
        page.Gauge(name="A", kind="extensometer", at=[[0, 0]])
    with pytest.raises(ValueError):
        page.Gauge(name="A", kind="point", at=[[0, 1.2]])
    saved = tmp_path / "gauges.json"
    saved.write_text('{"gauges": [{"name": "P", "kind": "point", "at": [[0.5, 0.25]]}]}')
    assert page.read_gauges(saved) == [{"name": "P", "kind": "point", "at": [[0.5, 0.25]]}]
    saved.write_text('{"something": 1}')
    with pytest.raises(ValueError, match="not a gauge file"):
        page.read_gauges(saved)


def test_the_sample_note_is_dropped_for_another_video():
    config = load_config(PROJECTS_DIR / NAME / "config.yaml", pipeline.StrainConfig)
    assert "10.5281/zenodo.1312836" in config.page.note and len(config.page.gauges) == 2
    other = config.page.for_other_video()
    assert (other.title, other.note, other.gauges) == ("", "", [])
    assert other.bands == config.page.bands
    kept = config.page.for_other_video({"page.note"})
    assert kept.note == config.page.note and not kept.gauges
    without = load_config(PROJECTS_DIR / NAME / "config.yaml", pipeline.StrainConfig,
                          {"page": NULL})
    assert without.page is None


def speckled(path):
    """Three equal frames of a speckled strip on a dark ground."""
    rng = np.random.default_rng(4)
    speckle = np.zeros((900, 420), np.uint8)
    speckle[:, 70:350] = rng.integers(45, 170, (900, 280), dtype=np.uint8)
    speckle = cv2.GaussianBlur(speckle, (5, 5), 1)
    with VideoWriter(path, fps=12) as writer:
        for _ in range(3):
            writer.write(cv2.cvtColor(speckle, cv2.COLOR_GRAY2BGR))
    return path


def test_the_app_shows_the_page_without_the_sample_note(tmp_path):
    app = load_project_module(NAME, "app")
    demo = app.build_demo()
    shown = next(fn for fn in demo.fns.values() if fn.api_name == "map_extension").outputs
    results = app.analyse(str(speckled(tmp_path / "own.mp4")), True,
                          progress=lambda *args, **kwargs: None)
    assert len(results) == len(app.reset()) == len(shown)
    assert results[-1].startswith('<iframe title="Specimen"') and "Reyne" not in results[-1]


def test_a_run_writes_the_page_only_when_asked(tmp_path):
    source = speckled(tmp_path / "test.mp4")
    plain = pipeline.StrainConfig(source=source, output_dir=tmp_path)
    result = run_pipeline(pipeline.StrainPipeline(plain), source, tmp_path / "a")
    assert "specimen page" not in result.extras
    config = plain.model_copy(update={"page": page.SpecimenPage()})
    result = run_pipeline(pipeline.StrainPipeline(config), source, tmp_path / "b")
    data = page_data(result.extras["specimen page"])
    assert len(data["overall"]) == 3 and data["bands"] == [] and data["note"] == ""
    assert data["overall"][2] == pytest.approx(result.table[2]["gauge_percent"], abs=1e-5)


def test_the_template_has_every_element_it_looks_for():
    text = (PROJECTS_DIR / NAME / "specimen.html").read_text(encoding="utf-8")
    player = (PROJECTS_DIR.parent / "core/player.js").read_text(encoding="utf-8")
    ids = set(re.findall(r'\bid="([\w-]+)"', text + player))
    assert set(re.findall(r'\$\("([\w-]+)"\)', text + player)) <= ids
    assert "\r" not in text and not re.search(r"""(src|href)=["']https?://""", text)
