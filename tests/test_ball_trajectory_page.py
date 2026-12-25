"""The rally review: doubts and gaps without a model, then the page from a fake model."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import PROJECTS_DIR, load_project_module
from test_ball_trajectory import FPS, FRAMES, RALLY, START, texture, write_rally

from core.config import ModelConfig, load_config
from core.runner import run_pipeline
from core.video import VideoWriter

logic = load_project_module("ball-trajectory")
page = load_project_module("ball-trajectory", "rally_page")


def page_data(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    return json.loads(re.search(r'const DATA=(\{.*?\}), CLIP="([^"]*)";', text)[1])


def flight(first: int, last: int, start: str = "contact", end: str = "contact", player=3,
           found: float = 1.0, shot: int = 0):
    points = [logic.BallPoint(k, 10.0 * k, 50.0, 10.0 * k, 50.0, k - first < found
                              * (last - first + 1)) for k in range(first, last + 1)]
    ends = [logic.FlightEnd(point.frame, kind, point.x, point.y,
                            player if kind == "contact" else None)
            for kind, point in ((start, points[0]), (end, points[-1]))]
    return logic.Flight(1, shot, *ends, points)


# -- what is asked ----------------------------------------------------------------------------


def test_players_in_reach_are_listed_nearest_first():
    boxes = [[0, 0, 40, 100], [60, 0, 100, 100], [130, 0, 170, 100]]
    assert page.in_reach(50, 50, boxes, [7, 8, 9], 0.2) == [7, 8]
    assert page.in_reach(58, 50, boxes, [7, 8, 9], 0.2) == [8, 7]
    assert page.in_reach(50, 50, np.empty((0, 4)), [], 0.2) == []


def test_a_clear_contact_gives_no_doubt():
    assert page.doubts(flight(0, 9), flight(9, 19), [3], 0.5) == []


def test_a_second_player_and_a_hardly_seen_ball_are_doubts():
    reasons = page.doubts(flight(0, 9), flight(9, 18, found=0.3), [3, 7], 0.5)
    assert reasons == ["#7 was within reach too",
                       "The ball was found on only 3 of the 10 pictures of the flight after it"]
    assert page.doubts(flight(0, 9), flight(9, 18), [3, 7, 8], 0.5) == \
        ["#7 and #8 were within reach too"]


def test_flights_joined_by_a_contact_are_one_run():
    one, two = flight(5, 15, start="appears"), flight(15, 30, end="lost")
    three = flight(60, 70, start="appears", end="lost")
    assert page.runs([one, two, three]) == [[one, two], [three]]


def test_gaps_are_the_long_stretches_without_the_ball():
    flights = [flight(5, 15, start="appears"), flight(15, 30, end="lost"),
               flight(60, 70, start="appears", end="lost")]
    assert page.gaps(flights, [(0, 99)], 10) == [(30, 60), (70, 99)]
    assert page.gaps(flights, [(0, 99)], 4) == [(0, 5), (30, 60), (70, 99)]
    assert page.gaps(flights, [(0, 99), (100, 150)], 40) == [(100, 150)]


# -- the page ---------------------------------------------------------------------------------


def run(tmp_path: Path, source: Path, **options):
    project = load_project_module("ball-trajectory", "pipeline")
    config = project.BallTrajectoryConfig(
        source=source, output_dir=tmp_path / "out", model=ModelConfig(backend="fake-ball"),
        **options)
    return run_pipeline(project.BallTrajectoryPipeline(config), config.source, config.output_dir)


def test_the_page_has_the_flights_and_the_contact(tmp_path: Path):
    source = tmp_path / "rally.mp4"
    write_rally(source)
    result = run(tmp_path, source, time_scale=0.5, time_scale_note="test",
                 page={"title": "Rally review", "note": "A test."})
    data = page_data(result.extras["rally review"])
    assert (data["title"], data["note"], data["scale"]) == ("Rally review", "A test.", 0.5)
    first, second = result.table
    [contact] = data["contacts"]
    assert contact["f"] / FPS == pytest.approx(second["start_s"], abs=0.01)
    assert f"#{contact['player']}" == first["end"]
    assert contact["near"] == [contact["player"]] and contact["doubts"] == []
    assert len(contact["photos"]) == 3
    [rally] = data["runs"]
    assert (rally["start"], rally["end"]) == ("appears", "lost")
    assert (rally["from"], rally["to"]) == (min(RALLY), max(RALLY))
    assert data["shots"] == [[0, FRAMES - 1]]
    assert data["gaps"] == [[0, START], [START + 60, FRAMES - 1]]
    marked = {k: point for k, point in enumerate(data["ball"]) if point}
    assert set(marked) == set(RALLY)
    top = min((k for k in marked if k <= contact["f"]), key=lambda k: marked[k][1])
    assert marked[top][0] == pytest.approx(first["apex_x"], abs=1)
    assert marked[top][1] == pytest.approx(first["apex_y"], abs=1)
    player = data["people"][str(contact["player"])]
    assert player["from"] + len(player["box"]) <= FRAMES


def test_without_the_section_there_is_no_page(tmp_path: Path):
    source = tmp_path / "rally.mp4"
    write_rally(source)
    result = run(tmp_path, source)
    assert "rally review" not in result.extras
    assert not list((tmp_path / "out").glob("*.html"))


def test_no_ball_still_gives_a_page_and_one_stretch_to_look_through(tmp_path: Path):
    source = tmp_path / "empty.mp4"
    with VideoWriter(source, fps=FPS, crf=16) as writer:
        for _ in range(60):
            writer.write(texture(3))
    data = page_data(run(tmp_path, source, page={}).extras["rally review"])
    assert data["contacts"] == [] and data["runs"] == [] and not any(data["ball"])
    assert data["gaps"] == [[0, 59]] and data["scale"] is None


def test_the_sample_config_writes_the_page():
    project = load_project_module("ball-trajectory", "pipeline")
    config = load_config(PROJECTS_DIR / "ball-trajectory" / "config.yaml",
                         project.BallTrajectoryConfig)
    assert config.page.title == "Rally review" and "Pexels License" in config.page.note


def config_of(monkeypatch, *arguments: str):
    """The config that ``run.py`` would run with, without loading a model."""
    run_module = load_project_module("ball-trajectory", "run")

    class Stop(Exception):
        pass

    def stop(config):
        raise Stop(config)

    monkeypatch.setattr(run_module, "BallTrajectoryPipeline", stop)
    monkeypatch.setattr(sys, "argv", ["run.py", *arguments])
    with pytest.raises(Stop) as stopped:
        run_module.main()
    return stopped.value.args[0]


def test_run_drops_what_is_about_the_sample_for_an_own_video(monkeypatch):
    assert config_of(monkeypatch).page.note
    page_of_mine = config_of(monkeypatch, "--source", "mine.mp4").page
    assert (page_of_mine.title, page_of_mine.note, page_of_mine.court) == ("Rally review", "", None)
    kept = config_of(monkeypatch, "--source", "mine.mp4", "--set", "page.note=My rally")
    assert kept.page.note == "My rally"
    assert config_of(monkeypatch, "--source", "mine.mp4", "--set", "page=null").page is None
