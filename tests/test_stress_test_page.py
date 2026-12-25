"""The decision bench of the stress test: every level with its count and what it lost, the
picture it got, and several runs put together to one grid."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import PROJECTS_DIR, load_project_module
from test_bench import needs_node, page_data, run_page_code
from test_stress_test import FRAMES, make_config, write_video

from core.config import NULL, load_config
from core.runner import run_pipeline

CONFIG = PROJECTS_DIR / "stress-test" / "config.yaml"


@pytest.fixture(scope="module")
def project():
    return load_project_module("stress-test", "pipeline")


def run(project, folder: Path, degradation="resolution", levels=(120, 60, 8), *, frames=None,
        own_page=True, **changes):
    source = folder / "walk.mp4"
    if not source.exists():
        write_video(source)
    config = make_config(project, source, folder / "out", degradation=degradation,
                         levels={degradation: list(levels)}, **{"page": {}, **changes})
    pipeline = project.StressTestPipeline(config)
    pipeline.own_page = own_page
    return run_pipeline(pipeline, source, config.output_dir, stem="walk",
                        max_frames=frames), pipeline


def test_the_page_says_what_every_level_counted(project, tmp_path):
    result, _ = run(project, tmp_path)
    data = page_data(result.extras["page"])
    assert data["baseline"] == "clean" and data["measures"] == []
    [condition], [scene] = data["conditions"], data["scenes"]
    assert condition["levels"] == [["resolution/120", "120 lines"], ["resolution/60", "60 lines"],
                                   ["resolution/8", "8 lines"]]
    assert scene["frames"] == FRAMES and scene["truth"] == [3, 3]
    keys = ["clean", *(key for key, _ in condition["levels"])]
    for row, key in zip(result.table, keys, strict=True):
        outcome = scene["outcomes"][key]
        assert outcome["count"] == row["count"] == len(outcome["events"])
        assert outcome["parts"] == {"in": row["in"], "out": row["out"]}
        assert outcome["spread"] is None
        assert bool(outcome["look"]) == (key != "clean")  # the clean one is the video itself
        assert outcome["close"]
    clean, gone = scene["outcomes"]["clean"], scene["outcomes"]["resolution/8"]
    assert set(gone["looks"]) == {f"{e[0]}:{e[1]}" for e in clean["events"]}  # all three lost
    assert scene["outcomes"]["resolution/120"]["looks"] == {}


@needs_node
def test_the_page_draws_the_line_where_the_project_does(project, tmp_path):
    result, _ = run(project, tmp_path)
    data = page_data(result.extras["page"])
    level = load_config(CONFIG, project.StressTestConfig).page
    need = f"{{off: {level.within}, percent: {level.percent}}}"
    code = f"acceptance(D.scenes[0], D.conditions[0], 'clean', {need})"
    found = run_page_code(data, code, tmp_path)
    broken = [row["broken"] == "BROKEN" for row in result.table[1:]]
    assert [not state["ok"] for state in found["state"]] == broken
    assert found["first"] == 2 and found["last"] == 1


def test_a_lower_frame_rate_keeps_its_boxes_and_the_picture_it_got(project, tmp_path):
    result, pipeline = run(project, tmp_path, "framerate", (5,))
    outcome = page_data(result.extras["page"])["scenes"][0]["outcomes"]["framerate/5"]
    assert outcome["step"] == 5 and outcome["look"]
    assert len(pipeline.bench.rows[pipeline.runs[1]]) <= FRAMES / 5
    assert outcome["count"] == result.table[1]["count"]


def test_repeated_noise_gives_a_range(project, tmp_path):
    result, _ = run(project, tmp_path, "noise", (10,), seeds=[0, 1])
    data = page_data(result.extras["page"])
    counts = [row["count"] for row in result.table[1:]]
    assert len(counts) == 2 and len(data["options"]) == 2  # one level, shown once
    outcome = data["scenes"][0]["outcomes"]["noise/10"]
    assert outcome["spread"] == [min(counts), max(counts)] and outcome["count"] == counts[0]


def test_runs_over_several_degradations_make_one_grid(project, tmp_path):
    parts = []
    for degradation, levels in (("noise", (10,)), ("resolution", (60,)), ("resolution", (120, 8)),
                                ("jpeg", (5, 50))):
        result, pipeline = run(project, tmp_path, degradation, levels, own_page=False)
        assert "page" not in result.extras
        parts.append(project.part(pipeline))
    data = page_data(project.write_page(tmp_path / "bench.html", pipeline.config.page,
                                        parts)["page"])
    assert len(data["scenes"]) == 1  # one clip: its video is in the page once
    grid = {c["name"]: [name for _, name in c["levels"]] for c in data["conditions"]}
    assert list(grid) == ["noise", "resolution", "jpeg"]
    assert grid["resolution"] == ["120 lines", "60 lines", "8 lines"]  # mild to severe
    assert grid["jpeg"] == ["quality 50", "quality 5"]
    assert set(data["scenes"][0]["outcomes"]) == {o["id"] for o in data["options"]}


def test_nothing_counted_is_a_page_too(project, tmp_path):
    result, _ = run(project, tmp_path, levels=(8,), frames=5)  # nobody is at the line yet
    data = page_data(result.extras["page"])
    outcomes = data["scenes"][0]["outcomes"]
    assert [o["count"] for o in outcomes.values()] == [0, 0]
    assert outcomes["resolution/8"]["look"] and not outcomes["resolution/8"]["close"]


def test_no_section_no_page(project, tmp_path):
    result, pipeline = run(project, tmp_path, levels=(60,), page=None)
    assert "page" not in result.extras and pipeline.bench is None
    assert load_config(CONFIG, project.StressTestConfig, {"page": NULL}).page is None


def test_level_names_and_the_words_of_every_degradation(project):
    page = load_project_module("stress-test", "bench_page")
    assert set(page.WORDS) == set(page.DEGRADATIONS)
    names = [page.level_name(name, spec.levels[0]) for name, spec in page.DEGRADATIONS.items()]
    assert names == ["1 px", "1/4 light", "noise 10", "540 lines", "quality 50", "1 in 2"]
    config = load_config(CONFIG, project.StressTestConfig)
    assert set(config.page.scenes) == set(config.clips)
