"""The decision bench of the model comparison: every model with its count, events and boxes, the
published times with their source, and no time of a run unless it is asked for."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
from conftest import PROJECTS_DIR, load_project_module
from test_bench import needs_node, page_data, run_page_code
from test_model_comparison import FRAMES, BlobModel, write_video

from core.config import NULL, ModelConfig, TrackerConfig, load_config
from core.runner import run_pipeline

CONFIG = PROJECTS_DIR / "model-comparison" / "config.yaml"


@pytest.fixture(scope="module")
def project():
    return load_project_module("model-comparison", "pipeline")


def config_for(project, folder: Path, **changes):
    source = folder / "walk.mp4"
    if not source.exists():
        write_video(source)
    values = {
        "source": source, "output_dir": folder / "out", "models": ["n", "s"], "warmup": 0,
        "model": ModelConfig(weights="blob26n-seg.pt"),
        "tracker": TrackerConfig(track_activation_threshold=0.5),
        "count": {"line": {"start": (0.5, 0.0), "end": (0.5, 1.0)}},
        "truth": {"count": (3, 3), "source": "drawn"}, "page": {"title": "Which model"}}
    return project.ModelComparisonConfig(**{**values, **changes})


def run(project, config):
    pipeline = project.ModelComparisonPipeline(config, factory=BlobModel)
    return run_pipeline(pipeline, config.source, config.output_dir, stem="walk"), pipeline


def test_the_page_says_what_the_run_measured(project, tmp_path):
    result, pipeline = run(project, config_for(project, tmp_path))
    page = result.extras["page"]
    assert page.name == "walk_bench.html"
    data = page_data(page)
    assert [(o["id"], o["label"], o["note"]) for o in data["options"]] == [
        ("n", "Nano", "blob26n-seg.pt"), ("s", "Small", "blob26s-seg.pt")]
    [scene] = data["scenes"]
    assert (scene["id"], scene["title"], scene["truth"]) == ("walk", "walk", [3, 3])
    assert scene["frames"] == FRAMES and scene["tolerance"] == 10
    for row, key in zip(result.table, ("n", "s"), strict=True):
        outcome = scene["outcomes"][key]
        assert outcome["count"] == row["count"] == len(outcome["events"])
        assert outcome["parts"] == {"in": row["in"], "out": row["out"]}
        assert outcome["values"] == {"breaks": row["breaks"]}  # no such weights file, no time
        assert all(box is not None for *_, box in outcome["events"])
    assert [m["key"] for m in data["measures"]] == ["breaks"]


@needs_node
def test_the_page_finds_the_square_that_only_one_model_sees(project, tmp_path):
    result, _ = run(project, config_for(project, tmp_path))
    data = page_data(result.extras["page"])
    found = run_page_code(data, "differences(D.scenes[0], 'n', 's')", tmp_path)
    assert [(d["type"], d["who"]) for d in found] == [("found", 1), ("count", 1)]
    assert found[1]["frame"] == 17  # it is on the line at 1.7 s


@needs_node
def test_the_page_matches_events_like_the_project(project, tmp_path):
    logic = load_project_module("model-comparison", "logic")
    rng = random.Random(4)
    for _ in range(6):
        sides = [sorted(({"tracker_id": i, "frame_index": rng.randrange(120),
                          "direction": rng.choice(["in", "out"])}
                         for i in range(rng.randrange(4, 25))), key=lambda e: e["frame_index"])
                 for _ in range(2)]
        want = logic.compare_events(*sides, 10, 10)
        rows = [[[e["frame_index"], e["tracker_id"], e["direction"], None] for e in side]
                for side in sides]
        got = run_page_code({"sides": rows}, "matchEvents(...D.sides, 10, false)", tmp_path)
        assert len(got["both"]) == len(want["matched"])
        for mine, theirs in (("a", "lost"), ("b", "added")):
            assert sorted(e[:2] for e in got[mine]) == sorted(
                [e["frame_index"], e["tracker_id"]] for e in want[theirs])


def test_times_of_a_run_are_shown_only_when_asked_for(project, tmp_path):
    result, _ = run(project, config_for(project, tmp_path, page={"run_times": True}))
    data = page_data(result.extras["page"])
    shown = {m["key"]: m for m in data["measures"]}
    assert "not known" in shown["run_ms"]["source"]
    assert data["scenes"][0]["outcomes"]["n"]["values"]["run_ms"] == pytest.approx(
        result.table[0]["ms_model"], abs=0.1)


def test_no_section_no_page(project, tmp_path):
    result, pipeline = run(project, config_for(project, tmp_path, page=None))
    assert "page" not in result.extras and pipeline.bench is None
    assert not list((tmp_path / "out").glob("*.html"))
    assert load_config(CONFIG, project.ModelComparisonConfig, {"page": NULL}).page is None


def test_published_times_belong_to_the_samples(project):
    page = load_config(CONFIG, project.ModelComparisonConfig).page
    values, sources = page.published_values("footfall-heatmap", "n")
    assert round(values["cpu"], 1) == 17.2 and "i5-14600K" in sources["cpu"]
    assert page.published_values("vehicle-counting", "n") == ({}, {})
    config = load_config(CONFIG, project.ModelComparisonConfig)
    assert set(page.scenes) == set(config.clips) and all(s.credit for s in page.scenes.values())
    other = page.other_video("my note")
    assert (other.note, other.published, other.scenes, other.run_times) == ("my note", [], {}, True)


def test_several_runs_share_one_page(project, tmp_path):
    shares = []
    for name in ("one", "two"):
        folder = tmp_path / name
        folder.mkdir()
        config = config_for(project, folder)
        config.source = config.source.rename(folder / f"{name}.mp4")
        pipeline = project.ModelComparisonPipeline(config, factory=BlobModel)
        pipeline.own_page = False
        result = run_pipeline(pipeline, config.source, config.output_dir, stem=name)
        assert "page" not in result.extras
        shares.append(project.share(pipeline))
    files = project.write_page(tmp_path / "bench.html", config.page, shares)
    data = page_data(files["page"])
    assert [s["id"] for s in data["scenes"]] == ["one", "two"] and len(data["options"]) == 2
