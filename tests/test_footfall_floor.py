"""Floor report: who stays and who passes, the areas by the clock and the page - without a model.
People are 100 px high boxes, two pictures a second."""

from __future__ import annotations

import base64
import csv

import numpy as np
import pytest
import supervision as sv
from conftest import REPO_ROOT, load_project_module
from pydantic import ValidationError
from test_queue_visits import page_data

from core.config import load_config
from core.models import Segmenter
from core.video import VideoInfo

logic = load_project_module("footfall-heatmap", "logic")
floor = load_project_module("footfall-heatmap", "floor_page")
project = load_project_module("footfall-heatmap", "pipeline")

CONFIG = REPO_ROOT / "projects/footfall-heatmap/config-hour.yaml"
STEP = 0.5
AREAS = [{"name": "left", "points": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]},
         {"name": "right", "points": [[0.5, 0], [1, 0], [1, 1], [0.5, 1]]}]


def moments(*people, length: int = 40):
    """``people``: functions of the moment that give ``(x, y, height)`` or nothing."""
    return [np.array([p for p in (person(k) for person in people) if p], float).reshape(-1, 3)
            for k in range(length)]


def standing(x: float, first: int = 0, last: int = 39):
    return lambda k: (x, 300, 100) if first <= k <= last else None


def walking(x0: float, speed: float):
    return lambda k: (x0 + speed * k, 300, 100)


def test_somebody_who_stands_stays_and_somebody_who_walks_passes():
    found = logic.staying(moments(standing(100), walking(200, 40)), STEP, 4, 0.15)
    assert all(row.tolist() == [True, False] for row in found)


def test_a_stop_counts_from_its_first_to_its_last_moment():
    def stops(k):
        return (min(k, 10) * 60 + max(0, k - 25) * 60, 300, 100)

    found = [bool(row[0]) for row in logic.staying(moments(stops), STEP, 4, 0.15)]
    assert found == [10 <= k <= 25 for k in range(40)]


def test_too_short_a_stop_is_still_passing():
    found = logic.staying(moments(standing(100, 10, 16)), STEP, 4, 0.15)  # 3 s
    assert not any(row.any() for row in found)
    found = logic.staying(moments(standing(100, 10, 18)), STEP, 4, 0.15)  # 4 s
    assert sum(int(row.sum()) for row in found) == 9


def test_somebody_who_is_lost_for_a_second_still_stays():
    def flickers(k):
        return None if k in (12, 13) else (100, 300, 100)

    assert all(row.all() for row in logic.staying(moments(flickers), STEP, 4, 0.15))


def test_feet_that_come_and_go_behind_a_table_do_not_make_somebody_walk():
    def sits(k):
        return (100, 300, 100) if k % 3 else (100, 250, 50)  # the same head, half the body

    assert all(row.all() for row in logic.staying(moments(sits), STEP, 4, 0.15))


# -- the recorder and its page -----------------------------------------------------------


def boxes(*feet, height: float = 100):
    return np.array([[x - 20, y - height, x + 20, y] for x, y in feet], float).reshape(-1, 4)


def recorder(people, length: float, bin_seconds: float = 60, **options):
    """``people(seconds)`` gives the feet of everybody at that moment."""
    config = floor.FloorConfig(areas=AREAS, **options)
    info = VideoInfo(width=800, height=400, fps=2, total_frames=round(length * 2))
    record = floor.FloorRecorder(config, info, bin_seconds)
    picture = np.zeros((400, 800, 3), np.uint8)
    for index in range(round(length / STEP)):
        record.add(picture, index, boxes(*people(index * STEP)))
    return record


def test_person_minutes_per_area_start_on_the_clock_and_stop_at_a_break():
    record = recorder(lambda t: [(100, 300)] if t < 90 else [(700, 300), (600, 300)], 150,
                      clock=[{"at": 0, "time": "09:00:30"}, {"at": 90, "time": "10:00:00"}])
    rows = [r for r in record.table() if r["area"] != floor.EVERYWHERE]
    assert [(r["from"], r["to"], r["area"], r["staying_min"]) for r in rows] == [
        ("9:00:30", "9:01:00", "left", 0.5), ("9:00:30", "9:01:00", "right", 0),
        ("9:01:00", "9:02:00", "left", 1), ("9:01:00", "9:02:00", "right", 0),
        ("10:00:00", "10:01:00", "left", 0), ("10:00:00", "10:01:00", "right", 2)]
    summary = record.summary()
    assert summary["whole floor"] == {"passing_min": 0, "staying_min": 3.5,
                                      "busiest": "10:00:00", "people_peak": 2}
    assert rows[5]["people_mean"] == 2


def test_the_unmeasured_part_is_left_out_and_cut_off_feet_stay_on_the_picture():
    record = recorder(lambda t: [(100, 300), (700, 460)], 10,
                      unmeasured=[{"name": "sofas",
                                   "points": [[0, 0], [0.3, 0], [0.3, 1], [0, 1]]}])
    assert all(len(sample) == 1 for sample in record.samples)
    assert record.samples[0][0].tolist() == [700, 399, 100]


def test_the_page_can_read_the_feet_back(tmp_path):
    record = recorder(lambda t: [(100, 300)] + ([(400 + 60 * t, 300)] if t < 5 else []), 20)
    files = record.finish(tmp_path, "shop", np.full((400, 800, 3), 80, np.uint8))
    data, clip = page_data(files["floor"])
    counts = np.frombuffer(base64.b64decode(data["counts"]), "<u2")
    points = np.frombuffer(base64.b64decode(data["points"]), "<u2").reshape(-1, 2)
    assert counts.tolist() == [2] * 10 + [1] * 30
    assert len(points) == counts.sum()
    assert points[0].tolist() == [100, 300 + floor.STAYS]
    assert points[1].tolist() == [400, 300]
    assert base64.b64decode(clip)[4:8] == b"ftyp"
    assert base64.b64decode(data["room"])[:2] == b"\xff\xd8"
    assert [area["name"] for area in data["areas"]] == ["left", "right"]
    with files["areas"].open(encoding="utf-8") as handle:
        assert [row["area"] for row in csv.DictReader(handle)] == ["whole floor", "left", "right"]


class Walker(Segmenter):
    """Three people: one walks a body's width between two pictures, one stands and is half hidden
    from the sixth picture on, and one is hardly seen at all."""

    device = "cpu"
    class_names = {0: "person"}

    def __init__(self) -> None:
        self.index = -1

    def predict(self, frame: np.ndarray) -> sv.Detections:
        self.index += 1
        xyxy = boxes((60 + 45 * self.index, 300), (700, 300), (760, 380)).astype(np.float32)
        confidence = np.array([0.9, 0.9 if self.index < 6 else 0.2, 0.2], np.float32)
        return sv.Detections(xyxy=xyxy, confidence=confidence, class_id=np.zeros(3, int),
                             mask=np.zeros((3, 400, 800), bool))


def test_people_who_walk_too_fast_for_the_tracker_are_on_the_map():
    config = load_config(CONFIG, project.FootfallConfig, {"floor.unmeasured": []})
    pipeline = project.FootfallPipeline(config, segmenter=Walker())
    pipeline.start(VideoInfo(width=800, height=400, fps=2, total_frames=12))
    for index in range(12):
        pipeline.process(np.zeros((400, 800, 3), np.uint8), index)
    # The third one was never sure enough to be followed, so it is no person.
    assert [sample[:, 0].tolist() for sample in pipeline.floor.samples] == [
        [60 + 45 * k, 700] for k in range(12)]
    assert pipeline.table()[0]["area"] == floor.EVERYWHERE
    summary = pipeline.summary()
    assert "line" not in summary and "whole floor" in summary["floor"]


def test_the_hour_config_loads_and_mistakes_in_it_are_named():
    config = load_config(CONFIG, project.FootfallConfig)
    assert config.source.is_file() and config.line is None
    with pytest.raises(ValidationError, match="give a line"):
        project.FootfallConfig.model_validate({**config.model_dump(), "floor": None})
    with pytest.raises(ValidationError, match="different names"):
        floor.FloorConfig(areas=[AREAS[0], AREAS[0]])
