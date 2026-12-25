"""The count sheet of fruit-counting, from the synthetic conveyor of its other tests."""

from __future__ import annotations

from conftest import PROJECTS_DIR, load_project_module
from test_fruit_counting import make_config, write_conveyor_video
from test_tally import sheet_data

from core.config import NULL, load_config
from core.runner import run_pipeline
from core.tally import TallyPage

project = load_project_module("fruit-counting", "pipeline")
page = load_project_module("fruit-counting", "sheet_page")


def run(tmp_path, line):
    write_conveyor_video(tmp_path / "conveyor.mp4")
    config = make_config(tmp_path, line).model_copy(update={"page": TallyPage()})
    result = run_pipeline(project.FruitCountingPipeline(config), config.source,
                          config.output_dir)
    return result, sheet_data(result.extras["count sheet"])


def test_without_a_line_every_different_fruit_is_on_the_sheet(tmp_path):
    result, data = run(tmp_path, None)
    kinds = sorted(t["kind"] for t in data["things"] if t["counted"])
    assert kinds == ["apple", "apple", "apple", "lemon"]
    assert len(kinds) == result.table[-1]["unique"]
    assert data["still"] is True and data["scan"] is None
    assert max(n for _, n in data["level"]) == result.table[-1]["peak_in_view"]
    assert data["expect"] == "Fruit expected" and data["fields"] == ["Tree or crate"]


def test_with_a_line_it_is_a_conveyor(tmp_path):
    result, data = run(tmp_path, {"start": (0.5, 0.0), "end": (0.5, 1.0)})
    assert sum(t["counted"] for t in data["things"]) == result.table[-1]["crossed"] == 3
    assert data["still"] is False and data["scan"]["columns"] > 0


def test_what_the_fruit_is_called():
    names = [page.noun({0: name})[1] for name in ("lemon", "peach", "cherry", "tomato")]
    assert names == ["lemons", "peaches", "cherries", "tomatoes"]
    assert page.noun({0: "apple", 1: "lemon"}) == ("fruit", "fruit")


def test_the_config_of_the_sample():
    path = PROJECTS_DIR / "fruit-counting" / "config.yaml"
    assert "creativecommons.org" in load_config(path, project.FruitCountingConfig).page.note
    assert load_config(path, project.FruitCountingConfig, {"page": NULL}).page is None
