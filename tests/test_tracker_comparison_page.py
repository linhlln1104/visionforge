"""The decision bench of the tracker comparison: every tracker with its count, events with their
moment (crossings, movements between gates, distinct ids) and boxes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from conftest import PROJECTS_DIR, load_project_module
from test_bench import needs_node, page_data, run_page_code
from test_tracker_comparison import write_video

from core.config import NULL, ModelConfig, TrackerConfig, load_config
from core.runner import run_pipeline

CONFIG = PROJECTS_DIR / "tracker-comparison" / "config.yaml"
LINE = {"line": {"start": (0.5, 0.0), "end": (0.5, 1.0)}}
GATES = {"gates": [{"name": "left", "points": [[0, 0], [0.3, 0], [0.3, 1], [0, 1]]},
                   {"name": "right", "points": [[0.7, 0], [1, 0], [1, 1], [0.7, 1]]}],
         "gate_anchor": "center"}


@pytest.fixture(scope="module")
def project():
    return load_project_module("tracker-comparison", "pipeline")


def bench(project, folder: Path, **changes):
    source = folder / "walk.mp4"
    write_video(source)
    values = {"source": source, "output_dir": folder / "out", "settings": ["matched"],
              "model": ModelConfig(backend="fake-tracker-comparison-blobs"),
              "trackers": ["bytetrack", "sort"], "count": LINE, "page": {},
              "tracker": TrackerConfig(track_activation_threshold=0.5)}
    config = project.TrackerComparisonConfig(**{**values, **changes})
    pipeline = project.TrackerComparisonPipeline(config)
    result = run_pipeline(pipeline, source, config.output_dir, stem="walk")
    return result, page_data(result.extras["page"]) if config.page else None


def test_the_page_says_what_the_run_measured(project, tmp_path):
    result, data = bench(project, tmp_path, settings=["matched", "defaults"],
                         truth={"count": (3, 3), "source": "drawn"})
    assert [(o["id"], o["label"]) for o in data["options"]] == [
        ("bytetrack/matched", "ByteTrack, matched"), ("sort/matched", "SORT, matched"),
        ("bytetrack/defaults", "ByteTrack, defaults"), ("sort/defaults", "SORT, defaults")]
    [scene] = data["scenes"]
    assert scene["truth"] == [3, 3] and len(scene["lines"]) == 1 and not scene["by_place"]
    rows = {f"{row['tracker'].lower()}/{row['settings']}": row for row in result.table}
    for key, outcome in scene["outcomes"].items():
        row = rows[key]
        assert outcome["count"] == row["count"] == len(outcome["events"]) == 3
        assert outcome["parts"] == {"in": row["in"], "out": row["out"]}
        assert outcome["values"] == {"breaks": row["breaks"], "ids": row["ids"]}


def test_one_settings_is_not_named(project, tmp_path):
    _, data = bench(project, tmp_path)
    assert [o["label"] for o in data["options"]] == ["ByteTrack", "SORT"]


def test_a_movement_counts_when_the_last_gate_is_reached(project, tmp_path):
    _, data = bench(project, tmp_path, count=GATES)
    [scene] = data["scenes"]
    assert len(scene["areas"]) == 2 and not scene["lines"]
    outcome = scene["outcomes"]["bytetrack/matched"]
    assert outcome["parts"] == {"left->right": 2, "right->left": 1}
    for _, _, kind, box in outcome["events"]:
        middle = (box[0] + box[2]) / 2 / scene["width"]
        assert 0.7 <= middle < 0.75 if kind == "left->right" else 0.25 < middle <= 0.3


def test_the_arrival_is_the_one_of_the_last_visit():
    page = load_project_module("tracker-comparison", "bench_page")
    logic = load_project_module("tracker-comparison", "logic")
    rng = np.random.default_rng(5)
    for _ in range(200):
        gates = np.repeat(rng.integers(-1, 3, 12), rng.integers(1, 6, 12)).tolist()
        visits = logic.gate_visits(gates, 3)
        if len(visits) < 2:
            continue
        at = page.arrival(gates, range(len(gates)), 3)
        assert gates[at] == visits[-1] == gates[at + 2]
        assert at == 0 or gates[at - 1] != gates[at]


def test_without_a_line_a_thing_counts_when_its_id_is_old_enough(project, tmp_path):
    _, data = bench(project, tmp_path, count={"distinct_min_frames": 5})
    [scene] = data["scenes"]
    assert scene["by_place"] and not scene["lines"] and scene["truth"] is None
    events = scene["outcomes"]["sort/matched"]["events"]
    assert len(events) == 3 and all(kind == "" and box for *_, kind, box in events)
    assert all(4 <= frame <= 7 for frame, *_ in events)


@needs_node
def test_trackers_that_agree_have_no_differences(project, tmp_path):
    _, data = bench(project, tmp_path)
    code = ("(l => [l.length, l.same])"
            "(differences(D.scenes[0], 'bytetrack/matched', 'sort/matched'))")
    assert run_page_code(data, code, tmp_path) == [0, 3]


def test_no_section_no_page(project, tmp_path):
    result, _ = bench(project, tmp_path, page=None)
    assert "page" not in result.extras
    assert load_config(CONFIG, project.TrackerComparisonConfig, {"page": NULL}).page is None


def test_published_times_belong_to_the_samples(project):
    config = load_config(CONFIG, project.TrackerComparisonConfig)
    values, sources = config.page.published_values("footfall-heatmap", "botsort/matched")
    assert values == {"ms": 11.7} and "nearly idle" in sources["ms"]
    assert config.page.published_values("fruit-counting", "botsort/matched") == ({}, {})
    assert set(config.page.scenes) == set(config.clips)
    other = config.page.other_video()
    assert other.run_times and not other.published and not other.scenes and not other.note
