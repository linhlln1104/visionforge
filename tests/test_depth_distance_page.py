"""The close approaches page of depth-distance without a model: what it knows about every object,
that it agrees with the summary, and that its script reports exactly the alarms of ``logic.py`` for
every limit a person may choose."""

from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import PROJECTS_DIR, load_project_module
from test_depth_distance import (
    SYN_FPS,
    SYN_FRAMES,
    SYN_H,
    SYN_W,
    ColourSegmenter,
    SizeDepth,
    make_config,
    write_synthetic_video,
)

from core.config import NULL, load_config
from core.runner import run_pipeline
from core.video import VideoInfo, VideoWriter

page = load_project_module("depth-distance", "approach_page")
logic = load_project_module("depth-distance", "logic")
NODE = shutil.which("node")
PAGE = {"title": "Test yard", "width": 160, "fps": 12.5, "depth_width": 160}


def page_data(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    line = next(line for line in text.splitlines() if line.startswith("const DATA="))
    return json.JSONDecoder().raw_decode(line[line.index("{"):])[0]


def run(folder: Path, frames: int | None = None, **updates):
    project = load_project_module("depth-distance", "pipeline")
    source = folder / "synthetic.mp4"
    if not source.exists():
        write_synthetic_video(source)
    config = make_config(project, source, folder / "out", **{"page": PAGE, **updates})
    pipeline = project.DepthDistancePipeline(config, ColourSegmenter(), SizeDepth())
    return run_pipeline(pipeline, config.source, config.output_dir, max_frames=frames)


@pytest.fixture(scope="module")
def yard(tmp_path_factory):
    result = run(tmp_path_factory.mktemp("yard"))
    return result, page_data(result.extras["approach page"])


def test_every_object_is_a_record_with_the_numbers_of_the_table(yard):
    result, data = yard
    assert [o["id"] for o in data["objects"]] == [r["tracker_id"] for r in result.table]
    for record, row in zip(data["objects"], result.table, strict=True):
        assert (record["kind"], record["closest"], record["mean"], record["near_s"]) == (
            row["class"], row["min_distance_m"], row["mean_distance_m"], row["near_s"])
        assert record["at"] == pytest.approx(row["closest_at_s"], abs=0.006)
        assert record["picture"] and not record["brief"]
    car = next(o for o in data["objects"] if o["kind"] == "car")
    assert data["start"] == car["at"]  # the page opens at the closest point of all
    assert (data["unit"], data["limit"], data["margin"], data["near"]) == ("m", 25, 2, 30)


def test_boxes_are_in_the_pixels_of_the_smaller_video_with_the_distance_shown(yard):
    _, data = yard
    assert (data["width"], data["height"], data["fps"]) == (SYN_W // 2, SYN_H // 2, 12.5)
    truck = next(o for o in data["objects"] if o["kind"] == "truck")
    boxes = data["boxes"][str(truck["id"])]
    assert len(boxes) == len({b[0] for b in boxes}) >= SYN_FRAMES // 2 - 2
    for _, x0, y0, x1, y1, cut, distance in boxes:
        assert (x0, y0, x1, y1) == pytest.approx((115, 30, 125, 40), abs=1) and cut == 0
        assert distance == pytest.approx(60, abs=1)
    assert len(data["frames"]) == len(data["seen"]) == SYN_FRAMES
    assert data["depth"]  # the depth maps as a second small video


def test_an_object_at_the_border_counts_as_cut_and_keeps_its_closest_picture():
    recorder = page.ApproachRecorder(page.ApproachPage(**PAGE), VideoInfo(320, 240, 25, None))
    depth = np.full((240, 320), 20.0, np.float32)
    log = logic.ObjectLog(1 / 25)
    for index, (top, distance) in enumerate([(100, 9.0), (150, 7.0), (190, 6.0), (190, 6.5)]):
        frame = np.full((240, 320, 3), 40 * (index + 1), np.uint8)
        box = np.array([[100, top, 150, min(240, top + 60)]], float)
        recorder.add(frame, index, [3], box, {3: distance}, 1.0, depth)
        log.update(index / 25, 3, 0, distance, None)
    data = recorder.data(log.records(), {0: "person"}, 1.0, "", 8.0, 0.5, 0.5, 10.0, 5)
    (person,) = data["objects"]
    assert (person["closest"], person["at"], person["cut"]) == (6.0, 0.08, True)
    assert person["brief"] and data["unit"] == ""  # four frames, and no metres
    picture = cv2.imdecode(np.frombuffer(base64.b64decode(person["picture"]),
                                         np.uint8), cv2.IMREAD_COLOR)
    assert picture.mean() == pytest.approx(120, abs=2)  # the third frame


def test_the_number_the_alarm_went_by_is_kept_while_the_scale_settles():
    recorder = page.ApproachRecorder(page.ApproachPage(**PAGE), VideoInfo(320, 240, 25, None))
    log, depth = logic.ObjectLog(1 / 25), np.full((240, 320), 20.0, np.float32)
    for index, scale in enumerate([6.6, 6.0]):
        recorder.add(np.zeros((240, 320, 3), np.uint8), index, [1],
                     np.array([[10, 10, 60, 60]], float), {1: 7.0 * scale}, scale, depth)
        log.update(index / 25, 1, 2, 7.0, None)
    data = recorder.data(log.records(), {2: "car"}, 6.0, "m", 42, 2, 0.5, 50, 1)
    assert data["objects"][0]["closest"] == 42.0 and data["objects"][0]["shown"] == 46.2


def script() -> str:
    text = page.TEMPLATE.read_text(encoding="utf-8")
    return re.search(r"/\* <rule>.*?/\* </rule> \*/", text, re.DOTALL).group(0)


def asked(code: str):
    done = subprocess.run([NODE, "-"], input=(script() + code).encode(), capture_output=True,
                          check=True)
    return json.loads(done.stdout)


def python_alarms(data: dict, limit: float) -> list[list[float]]:
    monitor = logic.AlertMonitor(limit, data["margin"], data["max_gap"])
    for index, row in zip(data["frames"], data["seen"], strict=True):
        monitor.update(index / data["source_fps"], {int(i): d for i, d in row})
    return [[e.tracker_id, e.start_s, e.end_s, e.min_distance, e.min_time_s]
            for e in monitor.events]


def page_alarms(data: dict, limits: list[float]) -> list:
    return asked(f"""const D={json.dumps(data)};
console.log(JSON.stringify({json.dumps(limits)}.map(l=>alarms(D,l)
  .map(e=>[e.id,e.from,e.to,e.least,e.at]))));""")


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_page_reports_the_alarms_of_the_summary(yard):
    result, data = yard
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    (events,) = page_alarms(data, [25])
    assert [(e[0], round(e[1], 2), round(e[2], 2), round(e[3], 1)) for e in events] == [
        (e["tracker_id"], e["start_s"], e["end_s"], e["min_distance_m"])
        for e in summary["alert_events"]]
    assert len(events) == 1


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_a_moved_limit_gives_the_alarms_of_a_run_with_that_limit(tmp_path: Path, yard):
    _, data = yard
    for limit, wanted in zip((22, 50, 70), page_alarms(data, [22, 50, 70]), strict=True):
        summary = run(tmp_path, alert={"distance": limit}).summary
        assert [(e[0], round(e[1], 2), round(e[2], 2)) for e in wanted] == [
            (e["tracker_id"], e["start_s"], e["end_s"]) for e in summary["alert_events"]]


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_alarms_on_random_distances_with_gaps_match_logic_py():
    rng = np.random.default_rng(7)
    walks = {i: 40 + np.cumsum(rng.normal(0, 1.2, 400)) for i in range(6)}
    there = {i: np.repeat(rng.random(40) > 0.25, 10) for i in range(6)}
    data = {"frames": list(range(400)), "source_fps": 30.0, "margin": 2.0, "max_gap": 0.5,
            "seen": [[[i, float(walks[i][k])] for i in walks if there[i][k]]
                     for k in range(400)]}
    limits = [25.0, 32.5, 40.0, 47.5]
    answers = page_alarms(data, limits)
    assert answers == [python_alarms(data, limit) for limit in limits]
    assert sum(map(len, answers)) > 30


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_answers_split_the_alarms_into_right_needless_and_missed():
    code = """const events=[{id:1},{id:2},{id:2},{id:3}];
const j=judge(events,{1:"yes",2:"no",3:"wrong",4:"yes",5:"no"});
console.log(JSON.stringify([j.events.length,j.right,j.needless,j.missed]));"""
    assert asked(code) == [3, 1, 1, 1]  # object 3 was measured wrong and leaves the count


def test_nothing_in_view_and_alarms_turned_off_still_give_a_page(tmp_path: Path):
    with VideoWriter(tmp_path / "synthetic.mp4", fps=SYN_FPS) as writer:
        for _ in range(5):
            writer.write(np.zeros((SYN_H, SYN_W, 3), dtype=np.uint8))
    data = page_data(run(tmp_path, alert={"distance": None}).extras["approach page"])
    assert data["objects"] == [] and data["start"] == 0.0 and data["limit"] is None


def test_no_page_section_no_page(tmp_path: Path):
    result = run(tmp_path, 10, page=None)
    assert "approach page" not in result.extras
    assert not list((tmp_path / "out").glob("*.html"))


def test_what_belongs_to_the_sample_can_be_dropped_for_another_camera():
    project = load_project_module("depth-distance", "pipeline")
    path = PROJECTS_DIR / "depth-distance" / "config.yaml"
    shown = load_config(path, project.DepthDistanceConfig).page
    assert "CC BY 3.0" in shown.note and "https://commons.wikimedia.org/" in shown.note
    assert [c.reads[0] for c in shown.checked] == sorted(c.reads[0] for c in shown.checked)
    other = shown.for_another_camera()
    assert (other.title, other.note, other.checked, other.width) == ("", "", [], shown.width)
    assert load_config(path, project.DepthDistanceConfig, {"page": NULL}).page is None
    with pytest.raises(ValueError, match="smaller"):
        page.Checked(reads=(50, 45), really=(37, 46), checks=1, objects=1)


def test_the_page_says_what_it_is_and_loads_nothing_from_elsewhere(yard):
    result, _ = yard
    text = result.extras["approach page"].read_text(encoding="utf-8")
    assert "A demonstration, not a safety system" in text
    assert not re.search(r"""(?:src|href)=["']?https?://""", text)
    assert "/*DATA*/null" not in text and "\r" not in page.TEMPLATE.read_bytes().decode()
