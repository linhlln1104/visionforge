"""The street sheet of drone-mosaic: the page of a synthetic flight agrees with the project's own
tables, the video lies where the map was made from it, and what the tracker never followed is
offered to a person without being counted."""

from __future__ import annotations

import base64
import csv

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import PROJECTS_DIR, load_project_module
from test_drone_mosaic import CARS, CORNERS, FakeObb, flight  # noqa: F401  (a fixture)
from test_survey import survey_page_data

from core.config import NULL, load_config
from core.runner import run_pipeline
from core.survey import Sighting, Sightings

project = load_project_module("drone-mosaic", "pipeline")
survey_page = load_project_module("drone-mosaic", "survey_page")
CONFIG = PROJECTS_DIR / "drone-mosaic" / "config.yaml"
NAMES = {9: "large vehicle", 10: "small vehicle"}


class ShyObb(FakeObb):
    """Also finds a fourth car, in every other frame and never surely."""

    SHY = (120.0, 330.0)

    def predict(self, frame):
        ox, oy = self.offsets[self.frame]
        found = super().predict(frame)
        x, y = self.SHY[0] - ox, self.SHY[1] - oy
        if self.frame % 2 or not (20 < y < self.size[1] - 20):
            return found
        corners = np.array([[[x - 16, y - 7], [x + 16, y - 7], [x + 16, y + 7], [x - 16, y + 7]]],
                           np.float32)
        shy = sv.Detections(np.hstack([corners.min(axis=1), corners.max(axis=1)]),
                            confidence=np.array([0.3], np.float32), class_id=np.array([10]),
                            data={CORNERS: corners})
        return sv.Detections.merge([found, shy]) if len(found) else shy


def build(video, tmp_path, segmenter=None, **changes):
    config = load_config(CONFIG, project.DroneMosaicConfig, {
        "source": str(video), "output_dir": str(tmp_path / "out"), "registration.matcher": "sift",
        "registration.baseline": "none", "registration.keyframe_step": 4,
        "objects.min_track_frames": 5, "tracker.lost_track_buffer": 30, "page.note": "Ours",
        "page.areas": [], **changes})
    return run_pipeline(project.DroneMosaicPipeline(config, segmenter=segmenter), video,
                        tmp_path / "out")


def rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_the_page_says_what_the_tables_say(flight, tmp_path):  # noqa: F811
    video, offsets, size = flight
    result = build(video, tmp_path, ShyObb(offsets, size))
    data = survey_page_data(result.extras["survey"])
    objects = rows(result.extras["objects"])
    counted = [item for item in data["items"] if item["counted"]]
    assert [item["id"] for item in counted] == [row["id"] for row in objects]
    assert len(objects) == len(CARS) == result.summary["objects"]["parked"]
    for row, item in zip(objects, counted, strict=True):
        assert (row["kind"], row["class"], int(row["frames"])) == (item["state"], item["label"],
                                                                   item["seen"])
        centre = np.mean(item["outline"], axis=0)
        assert centre == pytest.approx([float(row["map_x"]), float(row["map_y"])], abs=0.11)
        assert item["numbers"]["length"] == pytest.approx(32, abs=1)
        assert item["numbers"]["width"] == pytest.approx(14, abs=1)
        assert min(item["numbers"]["heading"], 180 - item["numbers"]["heading"]) < 2
        assert not item["doubt"]

    # the car that was found again and again, but never surely
    shy, = (item for item in data["items"] if not item["counted"])
    assert shy["id"] == "?1" and shy["doubt"].endswith("never surely enough to count")
    first = offsets[0]
    expected = [ShyObb.SHY[0] - first[0], ShyObb.SHY[1] - first[1]]
    assert np.mean(shy["outline"], axis=0) == pytest.approx(expected, abs=4)

    # the path is that of the keyframe table
    stops, keys = data["route"]["stops"], rows(result.extras["keyframes"])
    assert len(stops) == len(keys) == 12 and stops[0]["value"] is None
    for stop, key in zip(stops[1:], keys[1:], strict=True):
        assert int(key["inliers_sift"]) == stop["value"] and not stop["weak"]
        assert float(key["map_x"]) == pytest.approx(stop["x"], abs=0.11)
        assert float(key["map_y"]) == pytest.approx(stop["y"], abs=0.11)


def test_every_frame_of_the_video_lies_where_the_map_shows_the_same_thing(flight, tmp_path):  # noqa: F811
    video, offsets, size = flight
    data = survey_page_data(build(video, tmp_path, FakeObb(offsets, size)).extras["survey"])
    picture = cv2.imdecode(np.frombuffer(base64.b64decode(data["picture"]), np.uint8), 1)
    assert picture.shape[:2] == (data["height"], data["width"])
    places = np.frombuffer(base64.b64decode(data["places"]), "<f4").reshape(-1, 6)
    assert len(places) == len(offsets)
    capture = cv2.VideoCapture(str(video))
    for index in range(len(offsets)):
        frame = capture.read()[1]
        if index not in (0, 20, 44):  # keyframes; the places in between are interpolated
            continue
        a, b, c, d, e, f = places[index]
        matrix = np.array([[a, c, e], [b, d, f]])
        seen = cv2.warpAffine(picture, matrix, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        part = np.s_[60:180, 60:260]  # the map there may come from another frame
        off = np.abs(seen[part].astype(int) - frame[part].astype(int)).mean()
        elsewhere = np.abs(np.roll(seen, 9, axis=0)[part].astype(int) - frame[part]).mean()
        assert off < 0.4 * elsewhere, index
    capture.release()


def test_a_map_without_a_detector_and_no_page_section(flight, tmp_path):  # noqa: F811
    video, _, _ = flight
    result = build(video, tmp_path, **{"objects.detect": False, "max_frames": 20,
                                       "crop.boxes": [[0.0, 0.0, 0.5, 1.0]]})
    data = survey_page_data(result.extras["survey"])
    assert data["items"] == [] and data["unit"] is None and data["frame"] == [160, 240]
    assert data["classes"] == ["small vehicle", "large vehicle"] and len(data["route"]["stops"]) > 3
    config = load_config(CONFIG, project.DroneMosaicConfig, {
        "page": NULL, "registration.baseline": "none", "registration.matcher": "sift",
        "objects.detect": False})
    assert config.page is None
    result = run_pipeline(project.DroneMosaicPipeline(config), video, tmp_path / "b", max_frames=9)
    assert "survey" not in result.extras


def seen(frame, x=50.0, y=50.0, sure=0.8, label=10, cut=False, length=40.0, width=16.0):
    corners = np.array([[x + i * length / 2, y + j * width / 2]
                        for i, j in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
    return Sighting(frame, corners, sure, label, cut)


def test_reasons_need_a_signal():
    doubts = survey_page.doubts
    assert doubts([seen(k) for k in range(20)], 10, "small vehicle") == ""
    assert doubts([seen(k, sure=0.42) for k in range(20)], 10, "small vehicle") == \
        "The model was only 42% sure"
    assert "place and size are rough" in doubts([seen(k, cut=True) for k in range(20)], 10, "car")
    mixed = [seen(k, label=10 if k % 3 else 9) for k in range(21)]
    assert doubts(mixed, 10, "small vehicle") == "Called small vehicle in only 67% of its frames"


def test_middle_box_follows_the_long_side_whatever_the_corner_order():
    turn = np.radians(30)
    along, across = np.array([np.cos(turn), -np.sin(turn)]), np.array([np.sin(turn), np.cos(turn)])
    box = np.array([along * 20 * i + across * 8 * j
                    for i, j in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
    boxes = np.array([np.roll(box, k, axis=0) for k in range(4)])
    assert survey_page.middle_box(boxes) == pytest.approx((40, 16, 30))
    back = survey_page.rectangle(np.zeros(2), 40, 16, 30)
    assert survey_page.middle_box(back[None]) == pytest.approx((40, 16, 30))


def test_places_already_on_the_map_or_seen_too_rarely_are_not_offered():
    places = np.tile(np.array([[1.0, 0, 0], [0, 1.0, 0]]), (12, 1, 1))
    sightings = Sightings((400, 400))
    sightings.loose = [(seen(k, 52, 50), b"") for k in range(6)]        # on a known car
    sightings.loose += [(seen(k, 200, 200, 0.3 + k / 100), b"p") for k in range(6)]
    sightings.loose += [(seen(5, 203, 200, 0.2), b"")]                  # twice in one frame
    sightings.loose += [(seen(k, 300, 300), b"") for k in range(2)]     # too rarely
    sightings.tracks[4] = [seen(k, 100, 300, 0.6, label=9) for k in range(4)]  # a short track
    sightings.tracks[5] = [seen(k, 50, 50) for k in range(12)]
    known = survey_page.Found("P1", "small vehicle", np.arange(12), np.zeros((12, 4, 2)), 0,
                              outline=survey_page.rectangle(np.array([50.0, 50.0]), 40, 16, 0))
    found = survey_page.possible(sightings, {5}, places, [known], 25.0, NAMES)
    assert [(f.id, f.label, len(f.frames), f.at, f.counted) for f in found] == [
        ("?1", "small vehicle", 6, 5, False), ("?2", "large vehicle", 4, 0, False)]
    assert found[0].outline.mean(axis=0) == pytest.approx([200, 200], abs=0.6)
    assert found[0].photo == b"p"
    assert survey_page.possible(Sightings((400, 400)), set(), places, [], 25.0, NAMES) == []


def test_the_sample_sheet_is_set_up():
    page = load_config(CONFIG, project.DroneMosaicConfig).page
    assert "Pixabay Content License" in page.note and page.title == "Street sheet"
    assert [area.name for area in page.areas] == ["Left kerb", "Right kerb", "Top street", "Yard"]
