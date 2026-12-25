"""Table manager: pieces of tracks to stays, the records of a recording and the page - without a
model. Seats are synthetic boxes, 40 px wide and 80 px high, two pictures a second."""

from __future__ import annotations

import base64
import csv

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import REPO_ROOT, load_project_module
from pydantic import ValidationError
from test_queue_visits import page_data

from core.config import load_config
from core.video import VideoInfo

seats = load_project_module("zone-dwell-time", "seats")
tables = load_project_module("zone-dwell-time", "tables_page")
project = load_project_module("zone-dwell-time", "pipeline")

STEP = 0.5
RULES = seats.SeatRules()
LEFT = np.array([[0, 100], [200, 100], [200, 300], [0, 300]], float)
RIGHT = np.array([[200, 100], [400, 100], [400, 300], [200, 300]], float)
ZONES = [("left", LEFT), ("right", RIGHT)]


def sits(x: float, start: float, stop: float, feet: float = 200, tall: float = 80):
    """``(times, boxes)`` of somebody who keeps the head at ``(x, 120)``."""
    t = np.arange(round(start / STEP), round(stop / STEP) + 1) * STEP
    return t, np.tile([x - 20.0, feet - tall, x + 20, feet], (len(t), 1))


def walks(start: float, stop: float, x0: float, x1: float):
    t = np.arange(round(start / STEP), round(stop / STEP) + 1) * STEP
    x = np.linspace(x0, x1, len(t))
    return t, np.column_stack([x - 20, np.full(len(t), 120.0), x + 20, np.full(len(t), 200.0)])


def stands_in_front(x: float, start: float, stop: float):
    """Nearer to the camera: larger, and with lower feet."""
    t = np.arange(round(start / STEP), round(stop / STEP) + 1) * STEP
    return t, np.tile([x - 45.0, 90, x + 45, 330], (len(t), 1))


def found(*tracks, stop: float = 1000.0, rules=RULES):
    return [(s.zone, s.start, s.end) for s in seats.find_stays(tracks, ZONES, rules, 0, stop, STEP)]


def test_somebody_who_sits_has_one_stay_and_somebody_who_walks_has_none():
    assert found(sits(100, 10, 100), walks(20, 60, 0, 400)) == [("left", 10, 100)]


def test_short_stops_are_no_stays():
    assert found(sits(100, 10, 30)) == []


def test_a_new_track_number_does_not_split_a_stay():
    assert found(sits(100, 10, 60), sits(102, 70, 140)) == [("left", 10, 140)]


def test_an_empty_seat_ends_a_stay_but_a_covered_one_does_not():
    early, late = sits(100, 10, 100), sits(100, 160, 240)
    assert found(early, late) == [("left", 10, 100), ("left", 160, 240)]
    assert found(early, late, stands_in_front(100, 99, 161)) == [("left", 10, 240)]


def test_a_glimpse_does_not_reserve_a_seat():
    """Seen for 35 s, then covered for 60 s: too long a gap for so short a sight."""
    stays = found(sits(100, 10, 45), sits(100, 105, 200), stands_in_front(100, 44, 106))
    assert ("left", 105, 200) in stays


def test_people_at_two_seats_of_one_table_stay_apart():
    assert found(sits(60, 10, 100), sits(140, 20, 90)) == [("left", 10, 100), ("left", 20, 90)]


def test_somebody_in_front_with_the_head_in_the_same_spot_is_not_the_same_person():
    """Same head, but the feet are far below: a customer standing nearer to the camera."""
    stays = found(sits(100, 10, 60), sits(100, 62, 120, feet=290, tall=170))
    assert [stay[1:] for stay in stays] == [(10, 60), (62, 120)]


def test_two_boxes_on_one_person_are_one_stay():
    assert found(sits(100, 10, 100), sits(105, 30, 80)) == [("left", 10, 100)]


def test_the_zone_is_where_the_feet_are_and_outside_there_is_none():
    assert found(sits(300, 0, 50)) == [("right", 0, 50)]
    assert found(sits(500, 0, 50)) == []


def test_stays_at_the_edges_of_the_recording_are_marked_and_gaps_are_known():
    stay, = seats.find_stays([sits(100, 1, 60), sits(100, 70, 195)], ZONES, RULES, 0, 200, STEP)
    assert (stay.cut_start, stay.cut_end) == (True, True)
    assert stay.gaps(STEP) == [(60, 70)]
    assert stay.seen(STEP) == pytest.approx(185, abs=1)
    middle, = seats.find_stays([sits(100, 20, 100)], ZONES, RULES, 0, 200, STEP)
    assert (middle.cut_start, middle.cut_end) == (False, False)


def test_union_counts_shared_time_once():
    assert tables.union([(0, 10), (5, 20), (30, 40)]) == 30
    assert tables.union([]) == 0


# -- the recorder and its page -----------------------------------------------------------


def recorder(people, length: float = 300, **options):
    """Feed a recorder; ``people``: tracker id -> ``(times, boxes)``."""
    config = tables.TablesConfig(seats={"left": 2, "right": 1}, **options)
    info = VideoInfo(width=400, height=340, fps=2, total_frames=round(length * 2))
    record = tables.TableRecorder(config, info, ZONES)
    frames: dict[int, list] = {}
    for number, (times, boxes) in people.items():
        for t, box in zip(times, boxes, strict=True):
            frames.setdefault(round(t / STEP), []).append((number, box))
    picture = np.full((340, 400, 3), 90, np.uint8)
    for index in range(round(length / STEP)):
        here = frames.get(index, [])
        tracked = sv.Detections.empty()
        if here:
            tracked = sv.Detections(xyxy=np.array([box for _, box in here], np.float32),
                                    confidence=np.full(len(here), 0.8),
                                    class_id=np.zeros(len(here), int),
                                    tracker_id=np.array([number for number, _ in here]))
        record.add(picture, index, tracked)
    return record


def test_the_records_know_the_clock_the_break_and_who_may_have_come_back(tmp_path):
    record = recorder(
        {1: sits(100, 10, 80), 2: sits(300, 20, 199), 3: sits(100, 130, 180),
         4: sits(300, 200, 280)},
        clock=[{"at": 0, "time": "09:00:00"}, {"at": 200, "time": "10:00:00"}])
    files = record.finish(tmp_path, "cafe")
    with files["stays"].open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [(r["stay"], r["zone"], r["from"], r["to"]) for r in rows] == [
        ("S-01", "left", "9:00:10", "9:01:20"), ("S-02", "right", "9:00:20", "9:03:19"),
        ("S-03", "left", "9:02:10", "9:03:00"), ("S-04", "right", "10:00:00", "10:01:20")]
    assert [r["came_back"] for r in rows] == ["", "", "after S-01?", ""]
    assert rows[1]["remark"] == "still there at the end"
    assert "already there at the start" in rows[3]["remark"]
    summary = record.summary()
    assert summary["left"]["stays"] == 2
    assert summary["left"]["in_use"] == pytest.approx(120 / 300, abs=0.01)

    data, clip = page_data(files["tables"])
    assert base64.b64decode(clip)[4:8] == b"ftyp"
    assert data["parts"] == [[32400, 32600, 0], [36000, 36100, 200]]
    assert [t["seats"] for t in data["tables"]] == [2, 1]
    first, _, third, last = data["stays"]
    assert (first["prev"], third["prev"], last["prev"]) == (0, 1, 0)
    assert first["box"][5] == [80, 120, 120, 200]
    assert len(first["photos"]) in (1, 2)
    picture = cv2.imdecode(np.frombuffer(base64.b64decode(first["photos"][0]), np.uint8), 1)
    assert picture.shape[:2] == tables.PHOTO_WH[::-1]


def test_a_quiet_room_makes_an_empty_page(tmp_path):
    record = recorder({}, length=5)
    data, _ = page_data(record.finish(tmp_path, "empty")["tables"])
    assert data["stays"] == []
    assert record.summary()["left"] == {"seats": 2, "stays": 0, "mean_minutes": None,
                                        "longest_minutes": None, "in_use": 0.0}


def test_the_tables_config_loads_and_mistakes_in_it_are_named():
    path = REPO_ROOT / "projects/zone-dwell-time/config-tables.yaml"
    config = load_config(path, project.ZoneDwellConfig)
    assert config.source.is_file()
    assert set(config.tables.seats) == {zone.name for zone in config.zones}
    with pytest.raises(ValidationError, match="no such zone: Bar"):
        load_config(path, project.ZoneDwellConfig, {"tables.seats": {"Bar": 2}})
    with pytest.raises(ValidationError, match="at least one"):
        tables.TablesConfig(seats={"left": 0})
    with pytest.raises(ValidationError):
        tables.TablesConfig(seats={"left": 1}, rules={"still_metres": 1})
