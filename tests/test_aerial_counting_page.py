"""The survey sheet of aerial-counting: the page of a synthetic run agrees with the project's own
tables, and each doubt comes from what the model and the tracker reported."""

from __future__ import annotations

import base64
import csv
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import PROJECTS_DIR, load_project_module
from test_aerial_counting import (
    BGR,
    CAR,
    FPS,
    HEIGHT,
    WIDTH,
    ColourObbDetector,
    make_config,
    obb_detections,
    rotated_box,
    write_top_down_video,
)
from test_survey import survey_page_data

from core.config import load_config
from core.runner import run_pipeline
from core.survey import Sighting, SurveyPage
from core.video import VideoWriter

project = load_project_module("aerial-counting", "pipeline")
survey_page = load_project_module("aerial-counting", "survey_page")
logic = load_project_module("aerial-counting", "logic")


def build(tmp_path: Path, page: SurveyPage | None, detector=None, **extra):
    config = make_config(tmp_path, page=page, **extra)
    return run_pipeline(project.AerialCountingPipeline(config, segmenter=detector), config.source,
                        config.output_dir)


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_the_page_says_what_the_tables_say(tmp_path):
    write_top_down_video(tmp_path / "top_down.mp4")
    result = build(tmp_path, SurveyPage(title="Junction", note="Ours"))
    data = survey_page_data(result.extras["survey"])
    assert (data["title"], data["note"], data["noun"]) == ("Junction", "Ours",
                                                           ["vehicle", "vehicles"])
    objects = rows(result.extras["objects"])
    assert len(objects) == len(data["items"]) == 2
    for row, item in zip(objects, data["items"], strict=True):
        assert (row["id"], row["class"], int(row["frames"])) == (item["id"], item["label"],
                                                                 item["seen"])
        for column, key in (("length_px", "length"), ("width_px", "width"),
                            ("heading_deg", "heading"), ("travelled_px", "moved")):
            assert float(row[column]) == pytest.approx(item["numbers"][key], abs=0.06), column
        assert item["counted"] and not item["doubt"]
        assert base64.b64decode(item["photo"])[:2] == b"\xff\xd8"
    states = {item["label"]: item["state"] for item in data["items"]}
    assert states == {"small vehicle": "moving", "large vehicle": "standing"}
    assert data["scale"] == 0.1 and data["unit"][0] == "car lengths"

    # the boxes in the page are those behind the per-frame counts
    stamps = np.frombuffer(base64.b64decode(data["stamps"]), "<i4")
    for index, row in enumerate(rows(result.extras["frames"])):
        assert int(row["small vehicle"]) + int(row["large vehicle"]) == int((stamps == index).sum())
    assert round(data["start"] * FPS) in {int(row["frame"]) for row in rows(result.extras["frames"])
                                          if row["small vehicle"] == row["large vehicle"] == "1"}


def test_no_page_section_no_page_and_nothing_found_is_a_page_without_objects(tmp_path):
    write_top_down_video(tmp_path / "top_down.mp4")
    assert "survey" not in build(tmp_path, None).extras
    with VideoWriter(tmp_path / "top_down.mp4", fps=FPS, crf=18) as writer:
        for _ in range(5):
            writer.write(np.full((HEIGHT, WIDTH, 3), 40, dtype=np.uint8))
    data = survey_page_data(build(tmp_path, SurveyPage()).extras["survey"])
    assert data["items"] == [] and data["start"] == 0 and data["unit"] is None


class Doubtful(ColourObbDetector):
    """The parked truck is a weak detection that is now one class, now the other."""

    class_names = {CAR: "small vehicle", 9: "large vehicle"}
    device = "cpu"

    def __init__(self) -> None:
        self.frame = 0

    def predict(self, frame):
        self.frame += 1
        boxes = [rotated_box(240, 190, 70, 24, 120)]
        classes, sure = [9 if self.frame % 3 else CAR], [0.45]
        if 6 <= self.frame < 12:  # a car that is there for a moment
            boxes.append(rotated_box(60, 60, 44, 18, 30))
            classes.append(CAR)
            sure.append(0.9)
        return obb_detections(boxes, classes, sure)


def test_weak_brief_and_changing_objects_are_put_before_a_person(tmp_path):
    write_top_down_video(tmp_path / "top_down.mp4")
    detector = Doubtful()
    result = build(tmp_path, SurveyPage(), detector, tracker={
        "track_activation_threshold": 0.3, "high_conf_det_threshold": 0.4,
        "minimum_consecutive_frames": 3})
    data = survey_page_data(result.extras["survey"])
    truck, car = data["items"]
    assert truck["counted"] and truck["label"] == "large vehicle"
    assert truck["doubt"].startswith("The model was only 45% sure; called large vehicle in only 6")
    assert not car["counted"] and car["doubt"].startswith("Seen for only 0.")
    assert car["doubt"].endswith("so it is not counted")


def sightings(frames: int, sure: float = 0.8, label: int = CAR, cut: bool = False):
    return [Sighting(k, np.zeros((4, 2)), sure, label, cut) for k in range(frames)]


def record(frames: int):
    return logic.TrackRecord(1, CAR, 0, frames - 1, frames)


def test_reasons_need_a_signal():
    doubts = survey_page.doubts
    assert doubts(record(100), sightings(100), 15, "car", 30) == ""
    assert doubts(record(22), sightings(22), 15, "car", 30) == "Seen for only 0.7 s"
    assert doubts(record(23), sightings(23), 15, "car", 30) == ""
    assert "not counted" in doubts(record(14), sightings(14), 15, "car", 30)
    mixed = sightings(75) + sightings(25, label=9)
    assert doubts(record(100), mixed, 15, "car", 30) == "Called car in only 75% of its frames"


def test_the_sample_sheet_is_set_up():
    page = load_config(PROJECTS_DIR / "aerial-counting" / "config.yaml",
                       project.AerialCountingConfig).page
    assert "CC BY-SA 4.0" in page.note and page.title == "Survey sheet"
    assert len({area.name for area in page.areas}) == len(page.areas) == 5
    assert load_config(PROJECTS_DIR / "aerial-counting" / "config.yaml",
                       project.AerialCountingConfig, {"page.areas": []}).page.areas == []


def test_the_fullest_picture_is_the_first_one_shown(tmp_path):
    seen = survey_page.Sightings((WIDTH, HEIGHT))
    frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    cv2.rectangle(frame, (10, 10), (50, 30), BGR[CAR], -1)
    one, two = rotated_box(60, 60, 44, 18, 0), rotated_box(200, 60, 44, 18, 0)
    for index, (boxes, sure) in enumerate([([one], [.9]), ([one, two], [.5, .5]),
                                           ([one, two], [.8, .7]), ([one, two], [.6, .6])]):
        seen.add(frame, index, obb_detections(boxes, [CAR] * len(boxes), sure,
                                              list(range(len(boxes)))))
    assert survey_page.fullest(seen) == 2
    assert survey_page.fullest(survey_page.Sightings((WIDTH, HEIGHT))) == 0
