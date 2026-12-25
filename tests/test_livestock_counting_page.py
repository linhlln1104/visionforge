"""The count sheet of livestock-counting, from the synthetic herd of its other tests."""

from __future__ import annotations

from conftest import PROJECTS_DIR, load_project_module
from test_livestock_counting import make_config, write_synthetic_video
from test_tally import sheet_data

from core.config import NULL, load_config
from core.runner import run_pipeline
from core.tally import TallyPage

project = load_project_module("livestock-counting", "pipeline")
page = load_project_module("livestock-counting", "sheet_page")


def run(tmp_path, **changes):
    write_synthetic_video(tmp_path / "synthetic.mp4")
    config = make_config(project, tmp_path, **{"page": TallyPage(expected=4), **changes})
    result = run_pipeline(project.LivestockCountingPipeline(config), config.source,
                          config.output_dir)
    return result, sheet_data(result.extras["count sheet"])


def test_the_animals_that_crossed_and_how_many_there_should_be(tmp_path):
    result, data = run(tmp_path, line={"start": (0.5, 0.0), "end": (0.5, 1.0)})
    counted = [t for t in data["things"] if t["counted"]]
    assert len(counted) == result.summary["headline"]["crossed_line"] == 2
    assert {(t["kind"], t["way"]) for t in counted} == {("cow", "in")}
    assert data["expect"] == "Animals expected" and data["expected"] == 4
    assert max(n for _, n in data["level"]) == result.summary["headline"]["peak_simultaneous"]
    sheep = [t for t in data["things"] if t["kind"] == "sheep"]
    assert len(sheep) == 1 and not sheep[0]["counted"], "the one that grazes is listed apart"


def test_without_a_line_the_different_animals_count(tmp_path):
    result, data = run(tmp_path)
    kinds = sorted(t["kind"] for t in data["things"] if t["counted"])
    assert kinds == ["cow", "cow", "sheep"]
    assert len(kinds) == result.summary["headline"]["unique_ids_estimate"]


def test_what_the_animals_are_called():
    assert page.noun({19: "cow"}) == ("cow", "cows")
    assert page.noun({18: "sheep"}) == ("sheep", "sheep")
    assert page.noun({18: "sheep", 19: "cow"}) == ("animal", "animals")


def test_the_config_of_the_sample():
    path = PROJECTS_DIR / "livestock-counting" / "config.yaml"
    assert "creativecommons.org" in load_config(path, project.LivestockCountingConfig).page.note
    assert load_config(path, project.LivestockCountingConfig, {"page": NULL}).page is None
