"""Parking manager: from "which bays are taken in each picture" to one record per vehicle, the
colour, the page and its files - without a model.

The unit tests drive ``projects/parking-occupancy/stays.py`` with a table of likenesses and with
drawn cars. The last tests run the whole pipeline on a synthetic day.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import load_project_module
from pydantic import ValidationError

from core.config import ModelConfig, load_config
from core.models import Segmenter, available_backends, register_backend
from core.runner import run_pipeline
from core.video import VideoWriter, video_info

stays = load_project_module("parking-occupancy", "stays")
paint = load_project_module("parking-occupancy", "paint")
history = load_project_module("parking-occupancy", "history")
pipeline = load_project_module("parking-occupancy", "pipeline")

ROOT = Path(__file__).resolve().parents[1]
RULES = stays.StayRules()


# -- stays ------------------------------------------------------------------------------------


def split(line: str, seen: str | None = None, rules=RULES, bad: int | None = None):
    """Stays of one bay. ``line`` says what really stands there per picture (a letter per
    vehicle, ``.`` empty), ``seen`` where the model found something (``x``); picture ``bad``
    looks like nothing else (glare)."""
    found = np.array([[(seen or line.replace(".", " "))[k] not in " ."] for k in range(len(line))])

    def alike(bay: int, a: int, b: int) -> float:
        if a == b:
            return 1.0
        return 0.9 if line[a] == line[b] and bad not in (a, b) else 0.1

    return [(s.first, s.last) for s in stays.find_stays(found, alike, rules)]


def test_a_vehicle_that_stays_is_one_record():
    assert split("..AAAA.") == [(2, 5)]


def test_another_vehicle_in_the_same_bay_is_a_new_record_even_without_a_gap():
    assert split("AAABBB.C") == [(0, 2), (3, 5), (7, 7)]


def test_a_missed_vehicle_is_recognised_by_the_look_of_the_bay():
    assert split("AAAAAA", seen="x..x.x") == [(0, 5)]
    assert split("AAAA..", seen="..x...") == [(0, 3)]  # forwards and backwards in time
    assert split("AA..AA", seen="xx..xx") == [(0, 1), (4, 5)]  # really empty in between


def test_it_looks_back_only_so_far():
    rules = stays.StayRules(bridge_pictures=2)
    assert split("AAAAAAAA", seen="x......x", rules=rules) == [(0, 2), (5, 7)]
    assert split("AAAAAAAAA", seen="x........", rules=rules) == [(0, 2)]


def test_one_bad_picture_does_not_cut_a_stay():
    assert split("AAAAAAA", bad=3) == [(0, 6)]


def test_a_vehicle_caught_moving_in_or_out_belongs_to_the_longer_stay_beside_it():
    assert split("aAAAA..") == [(0, 4)]  # still turning into the bay in the first picture
    assert split("AAAAa..") == [(0, 4)]
    assert split("AAA.b.") == [(0, 2), (4, 4)]  # not next to each other
    assert split("AAABBB") == [(0, 2), (3, 5)]  # two long stays stay two
    apart = stays.StayRules(join_moving=False)
    assert split("aAAAA..", rules=apart) == [(0, 0), (1, 4)]


def test_joining_a_moving_vehicle_leaves_a_question_when_it_was_close():
    found = np.ones((4, 1), dtype=bool)
    values = {(0, 1): 0.9, (1, 2): 0.9, (2, 3): 0.35}
    [stay] = stays.find_stays(
        found, lambda _, a, b: values.get((min(a, b), max(a, b)), 0.0), RULES)
    assert (stay.first, stay.last, stay.weakest, stay.weakest_at) == (0, 3, 0.35, 3)
    assert stay.doubt(RULES) == "two vehicles"


def test_records_come_in_the_order_of_arrival():
    found = np.array([[0, 1], [1, 1], [1, 0]], dtype=bool)
    order = stays.find_stays(found, lambda *_: 0.9, stays.StayRules(bridge_pictures=0))
    assert [(s.bay, s.first, s.last) for s in order] == [(1, 0, 1), (0, 1, 2)]


@pytest.mark.parametrize(("stay", "why"), [
    (stays.Stay(0, 3, 9), ""),
    (stays.Stay(0, 3, 3), "one picture"),
    (stays.Stay(0, 3, 9, after=0.40), "same as before"),
    (stays.Stay(0, 3, 9, after=0.10), ""),
    (stays.Stay(0, 3, 9, weakest=0.50, weakest_at=6), "two vehicles"),
    (stays.Stay(0, 3, 9, weakest=0.70, weakest_at=6), ""),
])
def test_what_a_person_should_check(stay, why):
    assert stay.doubt(RULES) == why


def test_the_likeness_of_a_close_call_is_kept_with_the_record():
    values = {(0, 1): 0.9, (1, 2): 0.5, (2, 3): 0.35, (3, 4): 0.9}
    found = np.ones((5, 1), dtype=bool)
    first, second = stays.find_stays(
        found, lambda _, a, b: values.get((min(a, b), max(a, b)), 0.0), RULES)
    assert (first.first, first.last, first.weakest, first.weakest_at) == (0, 2, 0.5, 2)
    assert (second.first, second.after) == (3, 0.35)
    assert [s.doubt(RULES) for s in (first, second)] == ["two vehicles", "same as before"]


OUTLINE = np.array([[30, 20], [70, 20], [70, 90], [30, 90]], dtype=float)


def bay_picture(car: str | None, light: float = 1.0, shift: tuple[int, int] = (0, 0)):
    """A grey floor with one of two cars on it, in any light."""
    frame = np.full((110, 100, 3), 120, np.uint8)
    dx, dy = shift
    if car == "van":
        cv2.rectangle(frame, (34 + dx, 24 + dy), (66 + dx, 86 + dy), (230, 230, 230), -1)
        cv2.rectangle(frame, (38 + dx, 30 + dy), (62 + dx, 42 + dy), (40, 40, 40), -1)
    elif car == "hatchback":
        cv2.ellipse(frame, (50 + dx, 58 + dy), (13, 26), 0, 0, 360, (60, 60, 60), -1)
        cv2.line(frame, (40 + dx, 60 + dy), (60 + dx, 52 + dy), (220, 220, 220), 3)
        cv2.circle(frame, (50 + dx, 74 + dy), 5, (200, 200, 200), -1)
    return np.clip(frame * light, 0, 255).astype(np.uint8)


def test_the_same_car_looks_alike_in_other_light_and_another_car_does_not():
    bays = stays.BayPictures([OUTLINE])
    for frame in (bay_picture("van"), bay_picture("van", light=0.4, shift=(1, -2)),
                  bay_picture("hatchback"), bay_picture(None)):
        bays.add(frame)
    assert len(bays) == 4
    assert bays.alike(0, 0, 0) == pytest.approx(1, abs=1e-3)
    assert bays.alike(0, 0, 1) > RULES.still_there
    assert bays.alike(0, 0, 2) < RULES.same_vehicle
    assert bays.alike(0, 0, 3) < RULES.same_vehicle


def test_a_bay_cut_by_the_edge_of_the_picture_still_works():
    bays = stays.BayPictures([OUTLINE - [40, 0]])
    for frame in (bay_picture("van"), bay_picture("van", light=0.7)):
        bays.add(np.roll(frame, -40, axis=1))
    assert bays.alike(0, 0, 1) > RULES.still_there


# -- colour -----------------------------------------------------------------------------------


@pytest.mark.parametrize("light", [0.25, 1.0])
@pytest.mark.parametrize(("bgr", "name"), [
    ((235, 235, 235), "white"), ((150, 150, 150), "silver/grey"), ((35, 35, 35), "black"),
    ((40, 40, 200), "red"), ((200, 90, 30), "blue"), ((60, 130, 50), "green"),
])
def test_the_colour_does_not_depend_on_the_light(bgr, name, light):
    def lit(colour):  # less light means less linear light, not smaller sRGB numbers
        values = paint.to_srgb(paint.to_linear(np.array(colour) / 255) * light) * 255
        return np.tile(values, (50, 1))
    assert paint.name([paint.look(lit(bgr), lit((165, 165, 165)))]) == name


# -- settings ---------------------------------------------------------------------------------


def test_time_of_day():
    assert history.seconds_of_day("05:54") == 5 * 3600 + 54 * 60
    assert history.seconds_of_day("05:54:30") == 5 * 3600 + 54 * 60 + 30
    assert history.hm(5 * 3600 + 54 * 60 + 59) == "05:54"
    for wrong in ("5.54", "", "10:75", "10"):
        with pytest.raises(ValueError):
            history.seconds_of_day(wrong)


def test_history_needs_a_camera_that_stays_put():
    def config(**sections):
        return pipeline.ParkingOccupancyConfig(
            source="x.mp4", output_dir="out",
            slots=[{"name": "A", "points": [(0, 0), (1, 0), (1, 1)]}], **sections)

    assert config().history is None and config(history={}).history.every_seconds == 60
    with pytest.raises(ValidationError, match="stays put"):
        config(history={}, camera={"follow": True})
    with pytest.raises(ValidationError, match="HH:MM"):
        config(history={"start": "noon"})


def test_the_sample_day():
    config = load_config(ROOT / "projects/parking-occupancy/config-day.yaml",
                         pipeline.ParkingOccupancyConfig)
    info = video_info(config.source)
    assert len(config.slots) == 111 and info.total_frames == 149
    assert Path(config.source).stat().st_size < 10e6
    last = history.seconds_of_day(config.history.start) + 148 * config.history.seconds_per_frame
    assert history.hm(last) == "18:14"
    # Two roads beside the bays, and every bay finds one: otherwise its cars have no colour.
    recorder = history.HistoryRecorder(
        config.history, info, [slot.name for slot in config.slots],
        [slot.to_pixels(*info.resolution_wh, exact=True) for slot in config.slots])
    assert all(recorder._colour_areas(bay) is not None for bay in range(111))


# -- the whole pipeline -----------------------------------------------------------------------


@register_backend("fake-day")
class PaintedCarSegmenter(Segmenter):
    """Every blob that is not the grey floor is a car - except in picture 4, which it misses."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"
        self.calls = -1

    @property
    def class_names(self) -> dict[int, str]:
        return {2: "car"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        self.calls += 1
        floor = np.abs(frame.astype(int) - 120).max(axis=2) < 25
        blobs = cv2.morphologyEx((~floor).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9)))
        count, labels = cv2.connectedComponents(blobs)
        masks = [labels == k for k in range(1, count) if (labels == k).sum() > 300]
        if not masks or self.calls == 4:
            return sv.Detections.empty()
        boxes = [cv2.boundingRect(mask.astype(np.uint8)) for mask in masks]
        return sv.Detections(
            xyxy=np.array([(x, y, x + w, y + h) for x, y, w, h in boxes], np.float32),
            mask=np.array(masks), confidence=np.full(len(masks), 0.9, np.float32),
            class_id=np.full(len(masks), 2))


def test_a_day_becomes_records_and_a_page(tmp_path: Path):
    assert "fake-day" in available_backends()
    # Bay 1: a van until picture 5, then at once a hatchback. Bay 2: a van in pictures 3 to 8.
    source = tmp_path / "day.mp4"
    with VideoWriter(source, fps=4, crf=12) as writer:
        for picture in range(10):
            writer.write(np.hstack([bay_picture("van" if picture < 6 else "hatchback"),
                                    bay_picture("van" if 3 <= picture <= 8 else None)]))
    outlines = {"1</script>": OUTLINE, "2": OUTLINE + [100, 0]}
    config = pipeline.ParkingOccupancyConfig(
        source=source, output_dir=tmp_path / "out",
        model={"backend": "fake-day", "weights": "none"},
        occupancy={"occupy_seconds": 0, "release_seconds": 0, "anchor": "center"},
        slots=[{"name": name, "units": "pixel", "points": points.tolist()}
               for name, points in outlines.items()],
        history={"start": "08:00", "seconds_per_frame": 600, "every_seconds": 600,
                 "road": [{"name": "lane", "units": "pixel",
                           "points": [(0, 95), (200, 95), (200, 109), (0, 109)]}],
                 "page": {"title": "Test day", "limit_hours": 0.9}})
    runner = pipeline.ParkingOccupancyPipeline(config)
    result = run_pipeline(runner, config.source, config.output_dir)

    rows = list(csv.DictReader(result.extras["stays"].open(encoding="utf-8")))
    assert [(row["bay"], row["arrived"], row["left"], row["stayed_min"]) for row in rows] == [
        ("1</script>", "before 08:00", "09:00", "60"), ("2", "08:30", "09:30", "60"),
        ("1</script>", "09:00", "", "30")]
    assert [row["ticket"] for row in rows] == ["V-0001", "V-0002", "V-0003"]
    assert rows[0]["colour"] == rows[1]["colour"] == "white"
    day = result.summary["history"]
    assert (day["pictures"], day["stays"], day["most_at_once"], day["over_limit"]) == (10, 3, 2, 2)
    assert (day["from"], day["to"], day["mean_stay_min"]) == ("08:00", "09:30", 60)
    # The picture the model missed does not free the bays in the video either.
    assert [event["slot"] for event in result.summary["events"]] == ["2", "2"]

    page = result.extras["manager"].read_text(encoding="utf-8")
    assert "/*DATA*/" not in page and "/*THEME*/" not in page and "/*CLIP*/" not in page
    assert page.count("</script>") == 1  # a name cannot end the script
    data = json.loads(re.search(r"const DATA=(\{.*?\}), CLIP=", page, re.DOTALL)[1])
    assert [slot["name"] for slot in data["slots"]] == list(outlines)
    assert len(data["times"]) == 10 and data["opens"] == 3 and data["limit"] == 0.9
    assert all(stay["photo"] for stay in data["stays"])
    assert json.loads(result.summary_path.read_text(encoding="utf-8"))["history"] == day


def test_a_video_at_normal_speed_keeps_a_picture_every_so_often(tmp_path: Path):
    config = history.HistoryConfig(start="10:00", every_seconds=60)
    source = tmp_path / "short.mp4"
    with VideoWriter(source, fps=10) as writer:
        writer.write(bay_picture("van"))
    recorder = history.HistoryRecorder(config, video_info(source), ["A"], [OUTLINE])
    for index in range(0, 10 * 60 * 5, 50):  # five minutes, a frame every 5 seconds
        recorder.add(bay_picture("van"), index, np.array([True]))
    assert [history.hm(t) for t in recorder.times] == [f"10:0{k}" for k in range(5)]
    (row,) = recorder.table()
    assert row["arrived"] == "before 10:00" and row["left"] == "" and row["check"] == ""
    files = recorder.finish(tmp_path, "short")
    assert next(csv.DictReader(files["stays"].open(encoding="utf-8")))["colour"] == ""  # no road
