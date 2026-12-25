"""The crowd plan: people found twice without a model, then the page from a fake detector."""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import PROJECTS_DIR, load_project_module
from test_crowd_map import (
    PX_PER_M,
    SYN_FPS,
    SYN_FRAMES,
    SYN_H,
    SYN_W,
    ColourSegmenter,
    synthetic_config,
)

from core.config import ModelConfig, load_config
from core.runner import run_pipeline
from core.video import VideoWriter

page = load_project_module("crowd-map", "plan_page")


def page_data(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    return json.loads(re.search(r'const DATA=(\{.*?\}), CLIP="([^"]*)";', text)[1])


def track(x: float, frames: int = 30, jump: dict[int, float] | None = None) -> dict:
    return {k: np.array([x + (jump or {}).get(k, 0.0), 0.0]) for k in range(frames)}


# -- one person found twice -------------------------------------------------------------------


def test_two_dots_that_stay_together_are_one_question():
    assert page.twins({1: track(0), 2: track(0.2), 3: track(2)}, 0.3, 12) == [(1, 2, 0.2, 0)]


def test_a_dot_that_jumps_for_one_picture_is_no_question():
    assert page.twins({1: track(0), 2: track(1, jump={7: -0.9})}, 0.3, 12) == []


def test_people_together_for_less_than_the_window_are_no_question():
    assert page.twins({1: track(0), 2: track(0.1, frames=8)}, 0.3, 12) == []


# -- another video ----------------------------------------------------------------------------


def test_what_belongs_to_the_sample_is_dropped_for_another_video():
    sample = page.PlanPage(title="Crowd plan", note="A crossing.", limit_pm2=1.1,
                           distance_error=0.05, density_error=0.08,
                           places=[{"name": "Kerb", "points": [[0, 0], [1, 0], [1, 1]]}])
    other = sample.without_sample()
    assert (other.title, other.note, other.places, other.limit_pm2) == ("Crowd plan", "", [], 1.1)
    assert other.distance_error is None and other.density_error is None
    assert sample.without_sample({"note"}).note == "A crossing."


# -- the page ---------------------------------------------------------------------------------


def run(tmp_path: Path, **options):
    project = load_project_module("crowd-map", "pipeline")
    config = synthetic_config(project, tmp_path, **options)
    return run_pipeline(project.CrowdMapPipeline(config, segmenter=ColourSegmenter()),
                        config.source, config.output_dir)


def test_the_page_has_everybody_where_they_stood(tmp_path: Path):
    result = run(tmp_path, page={"title": "Crowd plan", "note": "A test.", "places": [
        {"name": "Left half", "points": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]}]})
    data = page_data(result.extras["crowd plan"])
    assert (data["title"], data["note"], data["frames"]) == ("Crowd plan", "A test.", SYN_FRAMES)
    rows = list(csv.DictReader(result.extras["frames"].open(encoding="utf-8")))
    on_plan = [sum(p["from"] <= k < p["from"] + len(p["box"]) and p["box"][k - p["from"]] != 0
                   for p in data["people"]) for k in range(SYN_FRAMES)]
    assert on_plan == [int(row["people"]) for row in rows]
    assert [round(m2, 1) for m2 in data["m2"]] == [float(r["visible_area_m2"]) for r in rows]
    red = min(data["people"], key=lambda p: p["xy"][0])
    last = len(red["box"]) - 1
    x, y = red["xy"][2 * last], red["xy"][2 * last + 1]
    # plan metres start half a metre outside the mapped area
    assert x == pytest.approx((40 + 1.2 * (red["from"] + last)) / PX_PER_M + 0.5, abs=0.06)
    assert y == pytest.approx(100 / PX_PER_M + 0.5, abs=0.06)
    assert red["v"][2 * last:] == pytest.approx([1.5, 0], abs=0.08)
    assert set(red["est"]) == {"0"} and data["twins"] == []
    [place] = data["places"]
    assert place["name"] == "Left half"
    width = max(p[0] for p in place["points"]) - min(p[0] for p in place["points"])
    assert width == pytest.approx((SYN_W - 1) / PX_PER_M / 2, abs=0.03)
    # the plan goes back onto the picture
    a = np.array(data["to_video"][last]).reshape(3, 3) @ [x, y, 1]
    assert a[0] / a[2] == pytest.approx(red["box"][last][0] + 5, abs=1.5)
    assert a[1] / a[2] == pytest.approx(red["box"][last][3], abs=1.5)


def test_every_row_of_cells_in_view_is_one_stretch(tmp_path: Path):
    data = page_data(run(tmp_path, page={}).extras["crowd plan"])
    assert len(data["mask"]) == SYN_FRAMES and len(data["masks"]) == 1
    stretches = np.array(data["masks"][0]).reshape(-1, 2)
    assert len(stretches) == data["rows"] and stretches.max() < data["columns"]
    cells = sum(b - a + 1 for a, b in stretches if b >= a)
    assert cells * data["cell"] ** 2 == pytest.approx(data["m2"][0], rel=0.05)


def test_without_speeds_the_page_knows(tmp_path: Path):
    data = page_data(run(tmp_path, page={}, speed={"enabled": False}).extras["crowd plan"])
    assert data["speeds"] is False
    assert all(v is None for person in data["people"] for v in person["v"])


def test_without_the_section_there_is_no_page(tmp_path: Path):
    result = run(tmp_path)
    assert "crowd plan" not in result.extras
    assert not list((tmp_path / "out").glob("*.html"))


def test_nobody_found_still_gives_a_page(tmp_path: Path):
    project = load_project_module("crowd-map", "pipeline")
    source = tmp_path / "empty.mp4"
    with VideoWriter(source, fps=SYN_FPS) as writer:
        for _ in range(5):
            writer.write(np.zeros((SYN_H, SYN_W, 3), dtype=np.uint8))
    config = project.CrowdMapConfig(
        source=source, output_dir=tmp_path / "out", model=ModelConfig(backend="none"),
        calibration={"points": [[0, 0], [1, 0], [1, 1], [0, 1]], "width_m": 16, "length_m": 12},
        page={})
    result = run_pipeline(project.CrowdMapPipeline(config, segmenter=ColourSegmenter()), source,
                          config.output_dir)
    data = page_data(result.extras["crowd plan"])
    assert data["people"] == [] and data["twins"] == [] and data["frames"] == 5
    assert data["start"] == 0


def test_the_sample_config_writes_the_page():
    project = load_project_module("crowd-map", "pipeline")
    config = load_config(PROJECTS_DIR / "crowd-map" / "config.yaml", project.CrowdMapConfig)
    assert config.page.title == "Crowd plan" and "Pexels License" in config.page.note
    assert [place.name for place in config.page.places] == ["Lower crossing", "Upper crossing"]


def config_of(monkeypatch, *arguments: str):
    """The config that ``run.py`` would run with, without loading a model."""
    run_module = load_project_module("crowd-map", "run")

    class Stop(Exception):
        pass

    def stop(config):
        raise Stop(config)

    monkeypatch.setattr(run_module, "CrowdMapPipeline", stop)
    monkeypatch.setattr(sys, "argv", ["run.py", *arguments])
    with pytest.raises(Stop) as stopped:
        run_module.main()
    return stopped.value.args[0]


def test_run_drops_what_is_about_the_sample_for_an_own_video(monkeypatch):
    assert config_of(monkeypatch).page.distance_error == 0.05
    for change in (["--source", "mine.mp4"], ["--size", "4", "6"]):
        mine = config_of(monkeypatch, *change).page
        assert (mine.title, mine.note, mine.places) == ("Crowd plan", "", [])
        assert mine.distance_error is None and mine.density_error is None
    kept = config_of(monkeypatch, "--source", "mine.mp4", "--set", "page.distance_error=0.02").page
    assert (kept.distance_error, kept.density_error) == (0.02, None)
    assert config_of(monkeypatch, "--source", "mine.mp4", "--set", "page=null").page is None
