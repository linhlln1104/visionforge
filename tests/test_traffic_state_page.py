"""The road board of traffic-state without a model: what the page knows about every vehicle and
lane, that it agrees with the summary, and that its script names the states exactly as ``logic.py``
does when a limit is moved."""

from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from conftest import PROJECTS_DIR, load_project_module
from test_traffic_state import (
    SYN_FPS,
    SYN_FRAMES,
    SYN_H,
    SYN_W,
    BlobSegmenter,
    write_synthetic_video,
)

from core.config import NULL, ModelConfig, load_config
from core.runner import run_pipeline
from core.video import VideoWriter

page = load_project_module("traffic-state", "road_page")
logic = load_project_module("traffic-state", "logic")
NODE = shutil.which("node")


def page_data(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    line = next(line for line in text.splitlines() if line.startswith("const DATA="))
    return json.JSONDecoder().raw_decode(line[line.index("{"):])[0]


def synthetic_config(source: Path, output_dir: Path, **changes):
    project = load_project_module("traffic-state", "pipeline")
    return project.TrafficStateConfig(**{
        "source": source, "output_dir": output_dir, "model": ModelConfig(backend="none"),
        "calibration": {"points": [[0, 240], [320, 240], [320, 0], [0, 0]], "units": "pixel",
                        "width_m": 32, "length_m": 24},
        "carriageways": [{"name": "towards", "travel": "towards"},
                         {"name": "away", "travel": "away", "panel": "top-right"}],
        "lanes": [{"name": "T1", "carriageway": "towards", "x": [2, 14]},
                  {"name": "A1", "carriageway": "away", "x": [18, 30]}],
        "measure": {"line_y_m": 12, "stretch_m": [4, 20], "bin_seconds": 1.0},
        "state": {"window_seconds": 1.0, "queue_density": 100},
        "page": {"title": "Test road", "width": 160, "fps": 12.5}, **changes})


def run(config, frames: int | None = None):
    project = load_project_module("traffic-state", "pipeline")
    return run_pipeline(project.TrafficStatePipeline(config, segmenter=BlobSegmenter()),
                        config.source, config.output_dir, max_frames=frames)


@pytest.fixture(scope="module")
def road(tmp_path_factory):
    folder = tmp_path_factory.mktemp("road")
    write_synthetic_video(folder / "synthetic.mp4")
    result = run(synthetic_config(folder / "synthetic.mp4", folder / "out"))
    return result, page_data(result.extras["road board"])


def test_every_crossing_is_a_record_and_agrees_with_the_table(road):
    result, data = road
    with result.extras["crossings"].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    lanes = {lane["index"]: lane["name"] for r in data["roads"] for lane in r["lanes"]}
    assert [(lanes[v["lane"]], str(v["id"])) for v in data["vehicles"]] == [
        (r["lane"], r["tracker_id"]) for r in rows]
    for vehicle, row in zip(data["vehicles"], rows, strict=True):
        assert vehicle["at"] == pytest.approx(float(row["time_s"]), abs=0.001)
        assert (vehicle["gap"] is None) == (row["headway_s"] == "")
        assert vehicle["kind"] == "car" and vehicle["picture"]
    second = next(v for v in data["vehicles"] if v["gap"] is not None)
    first = next(v for v in data["vehicles"] if v["id"] == second["leader"])
    assert second["gap"] == pytest.approx(second["at"] - first["at"], abs=0.002)
    assert second["leader_speed"] == first["speed"]
    assert data["start"] == second["at"]  # the only gap is short, so the page opens there


def test_the_lanes_carry_the_values_of_the_summary_table(road):
    result, data = road
    table = {(r["carriageway"], r["lane"]): r for r in result.table}
    for group in data["roads"]:
        for lane, values in [("all", group), *((r["name"], r) for r in group["lanes"])]:
            row = table[group["name"], lane]
            assert (values["vehicles_at_line"], values["flow_veh_h"], values["speed"]) == (
                row["vehicles"], row["flow_veh_h"], row["speed_kmh"])
            assert values["density_veh_km"] == row["density_veh_km"]
    assert data["seconds"] == SYN_FRAMES / SYN_FPS and data["title"] == "Test road"


def test_boxes_and_outlines_are_in_the_pixels_of_the_smaller_video(road):
    _, data = road
    assert (data["width"], data["height"], data["fps"]) == (160, 120, 12.5)
    assert len(data["frames"]) == SYN_FRAMES
    assert all(len(values) == SYN_FRAMES for values in data["live"].values())
    assert all(len(values) == SYN_FRAMES // 2 for values in data["lane_live"])
    car = data["vehicles"][0]
    boxes = data["boxes"][str(car["id"])]
    assert all(b[3] - b[1] == pytest.approx(15, abs=1) for b in boxes)  # 31 px in the source
    assert {b[7] for b in boxes} <= {-1, car["lane"]}
    line = np.array(data["shapes"]["line"]["towards"])
    assert line[:, 1] == pytest.approx(60, abs=0.6)  # road y = 12 m, half way down
    assert set(data["shapes"]["tags"]) == {"T1", "A1"}


def script() -> str:
    text = page.TEMPLATE.read_text(encoding="utf-8")
    return re.search(r"/\* <rule>.*?/\* </rule> \*/", text, re.DOTALL).group(0)


def asked(code: str):
    done = subprocess.run([NODE, "-"], input=(script() + code).encode(), capture_output=True,
                          check=True)
    return json.loads(done.stdout)


def python_states(live, frames, fps, state) -> list[list]:
    limits = logic.StateThresholds(**{k: state[k] for k in (
        "free_kmh", "dense_density", "queue_kmh", "queue_density")})
    tracker = logic.StateTracker(limits, state["hold_seconds"], state["margin"])
    for index, (speed, density) in zip(frames, live, strict=True):
        now = index / fps
        covered = now - max(frames[0] / fps, now - state["window_seconds"] + 1 / fps)
        if covered + 1 / fps >= state["warmup_seconds"] - 1e-9:
            tracker.update(now, speed, density)
    return [[s["state"], round(s["from_s"], 2), round(s["to_s"], 2)] for s in tracker.timeline]


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_page_names_the_same_states_as_the_program(road):
    result, data = road
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    pages = asked(f"""const D={json.dumps(data)};
console.log(JSON.stringify(Object.fromEntries(D.roads.map(r=>[r.name,
  timeline(D.live[r.name],D.frames,D.frame_s,D.state).map(s=>[D.states[s.level],s.from,s.to])]))));""")
    for name, group in summary["carriageways"].items():
        assert [s for s, _, _ in pages[name]] == [s["state"] for s in group["state_timeline"]]
        for (_, a, b), segment in zip(pages[name], group["state_timeline"], strict=True):
            assert (a, b) == pytest.approx((segment["from_s"], segment["to_s"]), abs=0.001)
    assert len(pages["away"]) == 2


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_moved_limits_give_the_states_of_logic_py_on_random_traffic():
    rng = np.random.default_rng(4)
    cases = []
    for _ in range(40):
        n = 300
        speed = 60 + np.cumsum(rng.normal(0, 3, n))
        density = np.abs(25 + np.cumsum(rng.normal(0, 1.5, n)))
        live = [[None if d < 4 else float(s), float(d)]
                for s, d in zip(speed, density, strict=True)]
        state = {"window_seconds": 5.0, "warmup_seconds": 1.0,
                 "free_kmh": float(rng.integers(50, 90)),
                 "dense_density": float(rng.integers(10, 30)), "queue_density": 45.0,
                 "queue_kmh": float(rng.integers(20, 45)), "margin": 0.1,
                 "hold_seconds": float(rng.choice([0.0, 0.5, 1.0]))}
        cases.append({"live": live, "state": state, "frames": list(range(n))})
    pages = asked(f"""const C={json.dumps(cases)}, names={json.dumps(list(logic.STATES))};
console.log(JSON.stringify(C.map(c=>timeline(c.live,c.frames,1/25,c.state)
  .map(s=>[names[s.level],s.from,s.to]))));""")
    changes = 0
    for case, answer in zip(cases, pages, strict=True):
        wanted = python_states(case["live"], case["frames"], 25, case["state"])
        assert [[s, round(a, 2), round(b, 2)] for s, a, b in answer] == wanted
        changes += len(wanted) - 1
    assert changes > 40  # the cases do change state


def test_an_empty_road_still_gives_a_page(tmp_path: Path):
    source = tmp_path / "empty.mp4"
    with VideoWriter(source, fps=SYN_FPS) as writer:
        for _ in range(5):
            writer.write(np.zeros((SYN_H, SYN_W, 3), dtype=np.uint8))
    data = page_data(run(synthetic_config(source, tmp_path / "out")).extras["road board"])
    assert data["vehicles"] == [] and data["boxes"] == {} and data["start"] == 0.0
    assert all(group["speed"] is None for group in data["roads"])


def test_no_page_section_no_page(tmp_path: Path):
    write_synthetic_video(tmp_path / "synthetic.mp4")
    result = run(synthetic_config(tmp_path / "synthetic.mp4", tmp_path / "out", page=None), 10)
    assert "road board" not in result.extras
    assert not list((tmp_path / "out").glob("*.html"))


def test_the_config_names_the_sample_and_can_leave_the_page_out():
    project = load_project_module("traffic-state", "pipeline")
    path = PROJECTS_DIR / "traffic-state" / "config.yaml"
    shown = load_config(path, project.TrafficStateConfig).page
    assert "CC BY 3.0" in shown.note and "https://commons.wikimedia.org/" in shown.note
    assert load_config(path, project.TrafficStateConfig, {"page": NULL}).page is None


def test_the_page_loads_nothing_from_elsewhere(road):
    result, _ = road
    text = result.extras["road board"].read_text(encoding="utf-8")
    assert not re.search(r"""(?:src|href)=["']?https?://""", text)
    assert "/*DATA*/null" not in text and "\r" not in page.TEMPLATE.read_bytes().decode()
