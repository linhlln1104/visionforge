"""The count sheet of count-by-example, from the synthetic conveyor of its other tests."""

from __future__ import annotations

from conftest import PROJECTS_DIR, load_project_module
from test_count_by_example import TemplateMatcher, make_config, project, write_conveyor
from test_tally import sheet_data

from core.config import NULL, load_config
from core.runner import run_pipeline
from core.tally import TallyPage

page = load_project_module("count-by-example", "sheet_page")


def run(tmp_path, matcher=None, **changes):
    write_conveyor(tmp_path / "conveyor.mp4")
    config = make_config(tmp_path).model_copy(update={"page": TallyPage(), **changes})
    result = run_pipeline(project.CountByExamplePipeline(config,
                                                         segmenter=matcher or TemplateMatcher()),
                          config.source, config.output_dir)
    return result, sheet_data(result.extras["count sheet"])


def test_the_pieces_that_crossed_beside_the_example(tmp_path):
    result, data = run(tmp_path)
    counted = [t for t in data["things"] if t["counted"]]
    assert len(counted) == result.table[0]["crossed"] == 2
    assert {t["way"] for t in counted} == {"in"} and not any(t["doubt"] for t in counted)
    assert data["noun"] == ["bar", "bars"] and data["batch"] == "Bars per batch"
    assert data["labels"]["score"] == "Likeness"
    assert [caption for caption, _ in data["shown"]] == ["shown as example"]
    assert max(n for _, n in data["level"]) == result.table[0]["peak_in_view"]
    rest = [t for t in data["things"] if not t["counted"]]
    assert [t["facts"]["Not counted"] for t in rest] == [
        "already past the line when it was first seen"]


def test_without_a_line_the_distinct_objects_count(tmp_path):
    result, data = run(tmp_path, line=None)
    assert sum(t["counted"] for t in data["things"]) == result.table[0]["unique"] == 3
    assert data["line"] is None and data["where"] == "different ones seen"


def test_nothing_that_looks_like_it(tmp_path):
    result, data = run(tmp_path, matcher=TemplateMatcher(1.01))
    assert data["things"] == [] and result.table[0]["crossed"] == 0


def test_the_names_of_products():
    assert [page.plural(word) for word in ("bar", "box", "cherry", "tray", "brush")] == [
        "bars", "boxes", "cherries", "trays", "brushes"]


def test_the_config_of_the_sample():
    path = PROJECTS_DIR / "count-by-example" / "config.yaml"
    assert "creativecommons.org" in load_config(path, project.CountByExampleConfig).page.note
    assert load_config(path, project.CountByExampleConfig, {"page": NULL}).page is None
