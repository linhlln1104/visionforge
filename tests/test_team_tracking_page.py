"""The match review: which tracks are probably one player, and the page from a fake model."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import PROJECTS_DIR, load_project_module
from test_team_tracking import FPS, FRAMES, GRASS, write_match

from core.config import ModelConfig, load_config
from core.runner import run_pipeline
from core.video import VideoInfo, VideoWriter

page = load_project_module("team-tracking", "match_page")


def page_data(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    return json.loads(re.search(r'const DATA=(\{.*?\}), CLIP="([^"]*)";', text)[1])


def piece(track: int, first: int, last: int, x: float, team: int = 0, step: float = 0.0,
          tall: float = 60):
    """Somebody whose box starts at ``x`` and moves ``step`` px a frame."""
    frames = np.arange(first, last + 1)
    left = x + step * (frames - first)
    return page.Piece(track, team, frames,
                      np.stack([left, left * 0 + 100, left + 24, left * 0 + 100 + tall], axis=1))


def joins(pieces, seconds: float = 1.5, heights: float = 0.7) -> list[tuple[int, int]]:
    return [(pieces[i].track, pieces[j].track)
            for i, j, *_ in page.suggest_joins(pieces, 10, seconds, heights)]


# -- which tracks are one player --------------------------------------------------------------


def test_a_track_that_begins_where_another_ended_is_suggested():
    assert joins([piece(1, 0, 20, 100), piece(2, 25, 40, 110)]) == [(1, 2)]
    [(_, _, gap, away)] = page.suggest_joins([piece(1, 0, 20, 100), piece(2, 25, 40, 112)],
                                             10, 1.5, 0.7)
    assert gap == 0.5 and away == pytest.approx(12 / 60)


@pytest.mark.parametrize("other", [
    piece(2, 25, 40, 200),              # far away
    piece(2, 40, 60, 100),              # two seconds later
    piece(2, 15, 40, 100),              # both seen at once
    piece(2, 25, 40, 100, team=1),      # the other team
    piece(2, 25, 40, 100, tall=130),    # twice as tall
])
def test_what_is_not_suggested(other):
    assert joins([piece(1, 0, 20, 100), other]) == []


def test_every_end_is_joined_once_with_the_nearest_beginning():
    near, far = piece(2, 25, 40, 103), piece(3, 25, 40, 125)
    assert joins([piece(1, 0, 20, 100), far, near]) == [(1, 2)]
    assert joins([piece(1, 0, 20, 100), near, piece(4, 45, 60, 103)]) == [(1, 2), (2, 4)]


def test_the_movement_of_the_camera_is_taken_out():
    """Three others move 60 px while the player is lost: so did the picture."""
    others = [piece(k, 0, 40, 300 + 100 * k, step=6) for k in (5, 6, 7)]
    lost, again = piece(1, 0, 20, 100, step=6), piece(2, 30, 40, 280, step=6)
    assert joins([lost, again]) == []
    assert joins([lost, again, *others]) == [(1, 2)]


# -- the page ---------------------------------------------------------------------------------


def run(tmp_path: Path, source: Path, **options):
    project = load_project_module("team-tracking", "pipeline")
    config = project.TeamTrackingConfig(
        source=source, output_dir=tmp_path / "out", model=ModelConfig(backend="fake-team"),
        teams={"fit_seconds": 0.8, "min_track_seconds": 0.5}, **options)
    return run_pipeline(project.TeamTrackingPipeline(config), config.source, config.output_dir)


def test_the_page_has_a_record_for_everybody_followed(tmp_path: Path):
    source = tmp_path / "match.mp4"
    write_match(source)
    result = run(tmp_path, source, page={"title": "Match review", "note": "A test."})
    file = result.extras["match review"]
    assert file.name == "match_match.html"
    data = page_data(file)
    assert (data["title"], data["note"]) == ("Match review", "A test.")
    assert data["fps"] == pytest.approx(FPS) and data["min_seconds"] == 0.5
    assert data["parts"] == [[0, pytest.approx(FRAMES / FPS), 0]]
    teams = [p["team"] for p in data["pieces"]]
    counted = {row["team"]: row["players_tracked"] for row in result.table}
    assert {team: teams.count(team) for team in ("A", "B", "other")} == counted
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    for team in ("A", "B"):
        assert data["kits"][team]["colour"] == summary["teams"][team]["kit_colour"]
        assert {int(p["id"]) for p in data["pieces"] if p["team"] == team} == \
            set(summary["teams"][team]["track_ids"])
    for record in data["pieces"]:
        assert record["share"] == 1.0 and record["after"] == ""
        assert record["from"] + len(record["box"]) <= FRAMES
        assert 1 <= len(record["photos"]) <= 2
    assert data["joins"] == []


def test_without_the_section_there_is_no_page(tmp_path: Path):
    source = tmp_path / "match.mp4"
    write_match(source)
    result = run(tmp_path, source)
    assert "match review" not in result.extras
    assert not list((tmp_path / "out").glob("*.html"))


def test_nobody_found_still_gives_a_page(tmp_path: Path):
    source = tmp_path / "empty.mp4"
    with VideoWriter(source, fps=FPS, crf=16) as writer:
        for _ in range(10):
            writer.write(np.full((240, 320, 3), GRASS, dtype=np.uint8))
    data = page_data(run(tmp_path, source, page={}).extras["match review"])
    assert data["pieces"] == [] and data["joins"] == [] and data["start"] == 0


def test_a_number_given_to_somebody_else_gets_its_own_record():
    """The tracker keeps number 1 while the person under it changes from one team to the other."""
    recorder = page.MatchRecorder.__new__(page.MatchRecorder)
    recorder.page, recorder.info = page.MatchPage(), VideoInfo(100, 100, 10, 20)
    recorder.frames = 20
    recorder.clip = type("Clip", (), {"every": 1, "scale": 1.0, "fps": 10, "width": 100,
                                      "height": 100})()
    box = np.array([10.0, 10, 20, 40])
    recorder.rows = [(k, 1, box, None) for k in range(20)]
    recorder.pictures = {(1, half): (1.0, half * 5, b"x") for half in range(4)}
    data = recorder.page_data(lambda track, frame: int(frame >= 8), None, {"A": {}, "B": {}}, 1.0)
    assert [(p["id"], p["after"], p["team"], p["from"], len(p["box"])) for p in data["pieces"]] \
        == [("1", "", "A", 0, 8), ("1b", "1", "B", 8, 12)]
    assert all(p["share"] is None for p in data["pieces"])


def test_the_sample_config_writes_the_page():
    project = load_project_module("team-tracking", "pipeline")
    config = load_config(PROJECTS_DIR / "team-tracking" / "config.yaml",
                         project.TeamTrackingConfig)
    assert config.page.title == "Match review" and "CC BY-SA 4.0" in config.page.note


def config_of(monkeypatch, *arguments: str):
    """The config that ``run.py`` would run with, without loading a model."""
    run_module = load_project_module("team-tracking", "run")

    class Stop(Exception):
        pass

    def stop(config):
        raise Stop(config)

    monkeypatch.setattr(run_module, "build_pipeline", stop)
    monkeypatch.setattr(sys, "argv", ["run.py", *arguments])
    with pytest.raises(Stop) as stopped:
        run_module.main()
    return stopped.value.args[0]


def test_run_drops_what_is_about_the_sample_for_an_own_video(monkeypatch):
    assert config_of(monkeypatch).page.note
    page_of_mine = config_of(monkeypatch, "--source", "mine.mp4").page
    assert (page_of_mine.title, page_of_mine.note) == ("Match review", "")
    kept = config_of(monkeypatch, "--source", "mine.mp4", "--set", "page.note=My match")
    assert kept.page.note == "My match"
    assert config_of(monkeypatch, "--source", "mine.mp4", "--set", "page=null").page is None
