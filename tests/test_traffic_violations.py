"""Traffic violations: model-free tests of the signal reader, the signal state, the three rules
and the schedule, plus one run of the whole pipeline with a fake detector on a synthetic video
(no network weights are loaded)."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import load_project_module

from core.annotate import text_scale
from core.config import ModelConfig
from core.models import Segmenter, register_backend
from core.runner import run_pipeline
from core.video import VideoWriter

logic = load_project_module("traffic-violations", "logic")
pipeline = load_project_module("traffic-violations", "pipeline")

FPS = 30.0
RED, AMBER, GREEN = (40, 40, 255), (0, 190, 255), (60, 255, 60)


# --- reading a head -------------------------------------------------------------------------


def head(lit: str | None, width: int = 13, height: int = 33, *, housing=(35, 30, 30),
         layout: str = "vertical") -> np.ndarray:
    """A synthetic signal head: a dark housing, the ``lit`` lamp a bright disc."""
    crop = np.full((height, width, 3), housing, dtype=np.uint8)
    third = height / 3
    for number, lamp in enumerate(("red", "amber", "green")):
        centre = (width // 2, int(third * number + third / 2))
        colour = {"red": RED, "amber": AMBER, "green": GREEN}[lamp] if lamp == lit \
            else (55, 55, 55)
        cv2.circle(crop, centre, max(2, int(min(width, third) * 0.4)), colour, -1)
    if layout == "horizontal":
        crop = np.ascontiguousarray(np.rot90(crop))  # red lamp ends up on the left
    return crop


@pytest.mark.parametrize("lit", ["red", "amber", "green"])
def test_the_lit_lamp_is_read_from_its_position(lit: str):
    reading = logic.read_head(head(lit))
    assert reading.state == lit
    assert reading.margin > 100


def test_the_colour_comes_from_the_position_not_the_hue():
    # A small red lamp often comes out blue-ish after compression: still the top third.
    crop = head(None)
    cv2.circle(crop, (6, 5), 4, (255, 60, 90), -1)  # bright, saturated, but blue
    assert logic.read_head(crop).state == "red"


def test_a_horizontal_head_has_red_on_the_left():
    crop = head("red", layout="horizontal")
    assert crop.shape[1] > crop.shape[0]
    assert logic.read_head(crop, layout="horizontal").state == "red"
    assert logic.read_head(head("green", layout="horizontal"), layout="horizontal").state \
        == "green"


def test_dark_or_sunlit_heads_and_too_small_heads_are_unknown():
    assert logic.read_head(head(None)).state == "unknown"
    # A sunlit grey housing is bright but not coloured: no lamp is lit.
    assert logic.read_head(head(None, housing=(210, 210, 210))).state == "unknown"
    # 10 px wide: the lamps blur into each other on video; never guess a colour.
    assert logic.read_head(head("red", width=10)).state == "unknown"
    assert logic.read_head(head("red", width=10), min_width=9).state == "red"
    assert logic.read_head(np.zeros((0, 0, 3), np.uint8)).state == "unknown"


def test_crop_box_clips_to_the_frame():
    frame = np.zeros((50, 80, 3), np.uint8)
    assert logic.crop_box(frame, (70, 40, 100, 60)).shape == (10, 10, 3)
    assert logic.crop_box(frame, (90, 0, 100, 10)).size == 0


# --- signal state ---------------------------------------------------------------------------


def test_a_new_colour_needs_confirm_s_and_one_odd_frame_changes_nothing():
    signal = logic.SignalTracker(FPS, confirm_s=0.1)
    changes = [signal.update("red", i) for i in range(4)]
    assert changes == [None, None, None, "red"] and signal.since == 0
    assert signal.update("green", 10) is None          # one odd frame
    assert signal.update("red", 11) is None
    assert signal.state == "red"
    for i in range(20, 23):
        assert signal.update("green", i) is None
    assert signal.update("green", 23) == "green" and signal.since == 20
    assert signal.seconds_in_state(50) == pytest.approx(1.0)
    assert signal.changes == [(0, "red"), (20, "green")]


def test_confirmation_counts_video_time_when_frames_are_skipped():
    signal = logic.SignalTracker(FPS, confirm_s=0.1)
    assert signal.update("red", 0) is None
    assert signal.update("red", 5) == "red"  # a live source skipped frames 1-4: 0.17 s passed


def test_unreadable_heads_keep_their_state_briefly_then_become_unknown():
    signal = logic.SignalTracker(FPS, confirm_s=0.0, unknown_after_s=1.0)
    signal.update("red", 0)
    for i in range(1, 31):
        assert signal.update("unknown", i) is None
    assert signal.state == "red"
    assert signal.update("unknown", 31) == "unknown" and signal.since == 1


def test_a_decision_never_uses_a_stale_red():
    signal = logic.SignalTracker(FPS, confirm_s=0.0)
    signal.update("red", 0)
    assert signal.state_at(3, max_age_s=0.2) == "red"
    for i in range(1, 10):
        signal.update("unknown", i)                    # hidden by a truck
    assert signal.state == "red"
    assert signal.state_at(9, max_age_s=0.2) == "unknown"
    signal.update("red", 10)
    assert signal.state_at(10) == "red"
    signal2 = logic.SignalTracker(FPS, confirm_s=0.1)
    for i in range(4):
        signal2.update("red", i)
    signal2.update("green", 4)                         # turning green, not yet confirmed:
    assert signal2.state == "red" and signal2.state_at(4) == "unknown"   # not "red" any more
    signal2.update("red", 5)                           # it was a blip
    assert signal2.state_at(5) == "red"


@pytest.mark.parametrize(("state", "seconds", "verdict"), [
    ("red", 2.0, "violation"), ("red", 0.3, "grace"), ("red", 0.5, "grace"),
    ("green", 9.0, "ok"), ("amber", 1.0, "ok"), ("unknown", 9.0, "unknown")])
def test_red_light_verdict(state: str, seconds: float, verdict: str):
    assert logic.red_light_verdict(state, seconds, grace_s=0.5) == verdict


# --- wrong way ------------------------------------------------------------------------------

# The sample's right-to-left lanes (pixels of the 1280 x 400 sample), as in config.yaml.
LANE = np.array([[0, 224], [512, 236], [703, 244], [1279, 248], [1279, 321], [0, 300]])

# Three real tracks of the sample (bottom centres every 4th frame, from a detector + tracker
# run on the first, 30 px lower cut, shifted to this one): (frame, x, y). They drive right to
# left, the allowed direction.
REAL_TRACKS = {
    7: [(18, 1237, 271), (22, 1187, 266), (26, 1146, 271), (30, 1063, 267), (34, 986, 264),
        (38, 917, 262), (42, 852, 260), (46, 794, 258), (50, 740, 256), (54, 683, 254),
        (58, 642, 253), (68, 535, 249), (72, 503, 249), (76, 465, 248), (80, 433, 247),
        (84, 401, 246), (88, 373, 245), (92, 347, 245), (96, 321, 244), (100, 297, 243),
        (104, 275, 242), (108, 254, 242), (112, 233, 241), (116, 213, 240), (120, 194, 240),
        (124, 176, 239), (128, 160, 239), (132, 143, 238), (136, 127, 237), (140, 114, 237),
        (144, 99, 237), (149, 93, 236), (153, 85, 232)],
    14: [(75, 1112, 270), (79, 1028, 265), (83, 951, 263), (87, 879, 260), (91, 812, 258),
         (95, 754, 256), (99, 699, 255), (103, 647, 253), (107, 601, 252), (111, 557, 251),
         (115, 517, 250), (119, 478, 249), (123, 444, 248), (127, 411, 247), (131, 380, 245),
         (135, 351, 244), (139, 324, 244), (143, 299, 243), (147, 275, 242), (151, 251, 241),
         (155, 231, 241), (159, 209, 240), (163, 189, 240), (167, 171, 239), (171, 154, 238),
         (175, 136, 237), (179, 120, 237), (183, 107, 238), (187, 95, 236)],
    40: [(300, 1247, 297), (304, 1208, 305), (308, 1172, 299), (312, 1137, 298),
         (316, 1103, 304), (320, 1064, 302), (324, 994, 296), (328, 926, 294), (332, 857, 292),
         (336, 796, 290), (340, 734, 289), (344, 677, 287), (348, 617, 286), (352, 560, 285),
         (356, 505, 285), (360, 449, 285), (364, 398, 285), (368, 346, 286), (372, 292, 287),
         (376, 239, 288), (380, 187, 288), (384, 134, 289), (388, 99, 289), (392, 72, 288),
         (396, 46, 288), (400, 19, 285)],
}


def run_lane(tracks: dict[int, list[tuple[int, int, int]]], *, reverse: bool = False, **kwargs):
    """Feed tracks to a WrongWayMonitor frame by frame; ``reverse`` plays them backwards."""
    last = max(f for points in tracks.values() for f, _, _ in points)
    frames: dict[int, list[tuple[int, float, float]]] = {}
    for track_id, points in tracks.items():
        for frame, x, y in points:
            frames.setdefault(last - frame if reverse else frame, []).append((track_id, x, y))
    monitor = logic.WrongWayMonitor(LANE, (-1.0, 0.0), FPS, min_speed=19.2, **kwargs)
    alerts = []
    for frame in sorted(frames):
        rows = frames[frame]
        alerts += monitor.update([r[0] for r in rows], np.array([r[1:] for r in rows]), frame)
    return alerts


def test_real_tracks_going_the_allowed_way_raise_nothing():
    assert run_lane(REAL_TRACKS) == []


def test_the_same_tracks_played_backwards_are_wrong_way_once_each():
    alerts = run_lane(REAL_TRACKS, reverse=True)
    assert sorted(a.track_id for a in alerts) == [7, 14, 40]
    end_of_clip = max(f for points in REAL_TRACKS.values() for f, _, _ in points)
    for alert in alerts:
        assert alert.against_s >= 1.0 and alert.cosine < -0.9 and alert.speed_px_s > 50
        appears = end_of_clip - max(f for f, _, _ in REAL_TRACKS[alert.track_id])
        # reported after 1 s against, plus the motion window and the 4-frame sampling
        assert 1.0 * FPS <= alert.frame - appears <= 1.6 * FPS


def test_wrong_way_ignores_slow_vehicles_and_vehicles_outside_the_lane():
    crawl = {1: [(f, 100 + f // 4, 250) for f in range(0, 120)]}    # 7.5 px/s: not moving
    assert run_lane(crawl) == []
    outside = {2: [(f, 100 + 5 * f, 500) for f in range(0, 120)]}   # far below the lane
    assert run_lane(outside) == []
    across = {3: [(f, 600, 200 + f) for f in range(0, 80)]}         # crossing the lane
    assert run_lane(across) == []


def test_wrong_way_bridges_short_gaps_but_not_long_ones():
    # Seen against the lane for 0.7 s, lost for 0.2 s, against again for 0.5 s: one run.
    points = [(f, 100 + 5 * f, 250) for f in range(0, 21)] + \
             [(f, 100 + 5 * f, 250) for f in range(27, 43)]
    [alert] = run_lane({4: points})
    assert alert.frame >= 30
    # The same with a 0.7 s gap: neither stretch reaches 1 s.
    points = [(f, 100 + 5 * f, 250) for f in range(0, 21)] + \
             [(f, 100 + 5 * f, 250) for f in range(42, 60)]
    assert run_lane({5: points}) == []


def test_wrong_way_rejects_a_zero_direction():
    with pytest.raises(ValueError):
        logic.WrongWayMonitor(LANE, (0.0, 0.0), FPS)


# --- no stopping ----------------------------------------------------------------------------

ZONE = np.array([[100, 100], [300, 100], [300, 200], [100, 200]])


def car(x: float, y: float = 180.0, length: float = 80.0) -> list[float]:
    return [x, y - 40, x + length, y]


def run_zone(frames: list[list[list[float]]], active=lambda frame: True, **kwargs):
    zone = logic.NoStoppingZone(ZONE, FPS, **kwargs)
    changes = []
    for frame, boxes in enumerate(frames):
        changes += zone.update(np.array(boxes, dtype=float).reshape(-1, 4), frame,
                               active(frame))
    return changes


def test_a_car_standing_in_the_zone_is_reported_after_stop_seconds_and_ends_when_gone():
    frames = [[car(150)] for _ in range(240)] + [[] for _ in range(90)]   # 8 s, then gone
    start, end = run_zone(frames, stop_seconds=5.0, clear_seconds=2.0)
    assert start.kind == "start" and start.stopped_s == pytest.approx(5.0, abs=0.05)
    assert start.frame == pytest.approx(150, abs=2) and start.vehicles == 1
    assert start.box == pytest.approx((150, 140, 230, 180))
    assert end.kind == "end" and end.reason == "clear"
    assert end.stopped_s == pytest.approx(239 / FPS, abs=0.05)
    assert end.frame == 239 + 60


def test_the_zone_is_judged_without_tracker_ids_through_occlusion():
    # A parked car hidden by passing traffic for 0.5 s every 2 s (a tracker gives it a new
    # id each time): the zone keeps counting, gaps shorter than clear_seconds are bridged.
    frames = [[] if (f % 60) >= 45 else [car(150)] for f in range(300)]
    changes = run_zone(frames, stop_seconds=5.0, clear_seconds=1.0)
    assert [c.kind for c in changes] == ["start"]
    assert changes[0].frame < 170


def test_moving_and_crawling_traffic_is_not_stopping():
    moving = [[car(100 + 3 * f)] for f in range(200)]          # 90 px/s
    assert run_zone(moving, stop_seconds=2.0) == []
    crawling = [[car(100 + f, length=80)] for f in range(200)]  # 30 px/s, 37 % in 1 s
    assert run_zone(crawling, stop_seconds=2.0) == []


def test_a_car_outside_the_zone_or_outside_the_hours_is_ignored():
    outside = [[car(150, y=260)] for _ in range(300)]
    assert run_zone(outside, stop_seconds=2.0) == []
    parked = [[car(150)] for _ in range(300)]
    assert run_zone(parked, active=lambda f: False, stop_seconds=2.0) == []
    # The rule's hours end while the car is still there: the episode ends.
    changes = run_zone(parked, active=lambda f: f < 200, stop_seconds=2.0)
    assert [(c.kind, c.reason) for c in changes] == [("start", ""), ("end", "schedule")]
    assert changes[1].frame == 200


# --- schedule -------------------------------------------------------------------------------


def test_parse_hours():
    assert logic.parse_hours("07:00-19:00") == (420, 1140)
    assert logic.parse_hours("00:00-24:00") == (0, 1440)
    for text in ("7-19", "19:00-19:00", "25:00-26:00", "07:60-08:00"):
        with pytest.raises(ValueError):
            logic.parse_hours(text)


def test_schedule_days_hours_and_midnight():
    weekdays = logic.Schedule(("mon", "tue", "wed", "thu", "fri"), ("07:00-09:30",))
    assert weekdays.active(datetime(2022, 8, 1, 8, 0))        # a Monday
    assert not weekdays.active(datetime(2022, 8, 1, 9, 30))
    assert not weekdays.active(datetime(2022, 7, 30, 8, 0))   # a Saturday
    night = logic.Schedule(("fri",), ("22:00-06:00",))
    assert night.active(datetime(2022, 7, 29, 23, 0))         # Friday night
    assert night.active(datetime(2022, 7, 30, 5, 59))         # ... into Saturday morning
    assert not night.active(datetime(2022, 7, 30, 23, 0))     # Saturday night
    with pytest.raises(ValueError):
        logic.Schedule(("monday",))


# --- the whole pipeline on a synthetic video ------------------------------------------------

VW, VH, VFPS, FRAMES = 320, 240, 25.0, 100
HEAD_BOX = (10, 10, 22, 46)          # x0, y0, x1, y1 (12 x 36 px)
CAR = 2


@register_backend("fake-blue-cars")
class BlueCarSegmenter(Segmenter):
    """Finds saturated blue rectangles ("cars")."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {CAR: "car"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        blue, green, red = (frame[..., i].astype(int) for i in range(3))
        mask = ((blue > 150) & (green < 100) & (red < 100)).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        boxes = [[x, y, x + w, y + h] for x, y, w, h, area in stats[1:] if area >= 40]
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(xyxy=np.array(boxes, dtype=np.float32),
                             confidence=np.full(len(boxes), 0.9, dtype=np.float32),
                             class_id=np.full(len(boxes), CAR))


def write_junction(path: Path) -> None:
    """Head red until frame 60, then green. Car 1 drives right to left through the stop line
    (x = 160) at about frame 30 (red); car 2 drives left to right (the wrong way) along the
    lane; car 3 stands in the no-stopping zone from frame 10 to the end."""
    with VideoWriter(path, fps=VFPS, crf=18) as writer:
        for index in range(FRAMES):
            frame = np.full((VH, VW, 3), 90, dtype=np.uint8)
            x0, y0, x1, y1 = HEAD_BOX
            frame[y0:y1, x0:x1] = head("red" if index < 60 else "green", x1 - x0, y1 - y0)
            x = 300 - 5 * index                                   # car 1, 125 px/s to the left
            if x > -30:
                cv2.rectangle(frame, (x, 120), (x + 30, 140), (220, 40, 40), -1)
            x = -30 + 5 * index                                   # car 2, to the right
            if 30 <= index:
                cv2.rectangle(frame, (x, 160), (x + 30, 180), (220, 40, 40), -1)
            if index >= 10:                                       # car 3, parked
                cv2.rectangle(frame, (60, 200), (100, 225), (220, 40, 40), -1)
            writer.write(frame)


def make_config(tmp_path: Path, source: Path, *, test: bool = False):
    rel = lambda x, y: (x / (VW - 1), y / (VH - 1))  # noqa: E731
    return pipeline.TrafficViolationsConfig(
        source=source, output_dir=tmp_path / "out", model=ModelConfig(backend="fake-blue-cars"),
        tracker={"track_activation_threshold": 0.5},
        detect_region={"name": "road", "points": [rel(0, 60), rel(319, 60), rel(319, 239),
                                                  rel(0, 239)]},
        heads=[{"name": "N", "boxes": [[*rel(10, 10), *rel(21, 45)]]}],
        signal={"min_width": 11},
        red_light=[{"name": "stop line", "head": "N", "test": test, "direction": "in",
                    "line": {"start": rel(160, 150), "end": rel(160, 100),
                             "anchor": "bottom_center", "min_frames": 2}}],
        wrong_way=[{"name": "lane", "allowed": (-1, 0), "min_speed": 0.05,
                    "lane": {"name": "lane", "points": [rel(0, 150), rel(319, 150),
                                                        rel(319, 190), rel(0, 190)]}}],
        no_stopping=[{"name": "box", "stop_seconds": 1.0, "clear_seconds": 0.5,
                      "hours": ["07:00-19:00"],
                      "zone": {"name": "box", "points": [rel(40, 190), rel(120, 190),
                                                          rel(120, 235), rel(40, 235)]}}],
        clock={"video_start": datetime(2022, 7, 30, 11, 7, 37)},
        events={"evidence": {"before_s": 0.5, "after_s": 0.5}},
    )


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_pipeline_finds_all_three_violations_and_writes_events(tmp_path: Path):
    source = tmp_path / "junction.mp4"
    write_junction(source)
    config = make_config(tmp_path, source)
    result = run_pipeline(pipeline.TrafficViolationsPipeline(config), source, config.output_dir)

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["violations"] == {"red_light": 1, "wrong_way": 1, "no_stopping": 1}
    assert summary["violations_from_test_rules"] == 0
    changes = summary["heads"]["N"]["changes"]
    assert [c["state"] for c in changes] == ["red", "green"]
    assert changes[1]["time_s"] == pytest.approx(60 / VFPS, abs=0.05)

    [crossing] = read_csv(result.extras["crossings"])
    assert crossing["verdict"] == "violation" and crossing["light"] == "red"
    assert float(crossing["time_s"]) == pytest.approx(1.2, abs=0.2)
    timeline = read_csv(result.extras["signal timeline"])
    assert len(timeline) == FRAMES and timeline[-1]["N"] == "green"
    assert timeline[-1]["N_level"] == "1"
    assert {row["kind"] for row in read_csv(result.extras["violations"])} == \
        {"red_light", "wrong_way", "no_stopping"}

    records = [json.loads(line) for line in
               result.events_path.read_text(encoding="utf-8").splitlines()]
    by_type = {record["type"]: record for record in records}
    assert set(by_type) == {"red_light", "wrong_way", "no_stopping"}
    red = by_type["red_light"]
    assert red["severity"] == "warning" and red["values"]["head"] == "N"
    assert red["values"]["test_rule"] is False and red["values"]["red_before_video_start"]
    assert red["box"][2] - red["box"][0] == pytest.approx(30, abs=2)
    assert 100 <= red["box"][1] <= 140                         # shifted back from the crop
    assert (result.events_path.parent / red["evidence"]["snapshot"]).is_file()
    signal = cv2.imread(str(result.events_path.parent / red["evidence"]["extras"]["signal"]))
    assert signal is not None and signal.shape[0] > 8 * 36       # the head, 8 x, and its text
    assert "extras" not in by_type["wrong_way"]["evidence"]
    assert by_type["wrong_way"]["severity"] == "alarm"
    stop = by_type["no_stopping"]
    assert stop["values"]["local_time"].startswith("2022-07-30 11:07:3")
    assert stop["video_s"] == pytest.approx(10 / VFPS + 1.0, abs=0.15)


def test_a_test_rule_says_so_and_a_schedule_outside_its_hours_stays_quiet(tmp_path: Path):
    source = tmp_path / "junction.mp4"
    write_junction(source)
    config = make_config(tmp_path, source, test=True)
    config.no_stopping[0].hours = ["20:00-22:00"]
    config = config.model_copy(update={"events": None})
    result = run_pipeline(pipeline.TrafficViolationsPipeline(config), source, config.output_dir)
    assert result.events_path is None
    assert result.summary["violations"]["no_stopping"] == 0
    assert result.summary["violations_from_test_rules"] == 1
    assert result.summary["test_rules"] == ["stop line"]
    assert config.without_test_rules().red_light == []


def test_config_checks_head_names_and_rule_names(tmp_path: Path):
    config = make_config(tmp_path, tmp_path / "x.mp4").model_dump()
    config["red_light"][0]["head"] = "S"
    with pytest.raises(ValueError, match="no head named 'S'"):
        pipeline.TrafficViolationsConfig.model_validate(config)
    config = make_config(tmp_path, tmp_path / "x.mp4").model_dump()
    config["no_stopping"][0]["name"] = "lane"
    with pytest.raises(ValueError, match="rule names must differ"):
        pipeline.TrafficViolationsConfig.model_validate(config)
    config = make_config(tmp_path, tmp_path / "x.mp4").model_dump()
    config["no_stopping"][0]["hours"] = ["7-19"]
    with pytest.raises(ValueError, match="HH:MM"):
        pipeline.TrafficViolationsConfig.model_validate(config)


def test_head_boxes_convert_to_pixels():
    box = pipeline.HeadConfig(name="C", boxes=[[0.8944, 0.1579, 0.9038, 0.2381]])
    assert box.to_pixels(1280, 400) == (1144, 63, 1157, 96)   # 13 x 33 px, as on the sample
    pixel = pipeline.HeadConfig(name="P", boxes=[[10, 10, 21, 45]], units="pixel")
    assert pixel.to_pixels(320, 240) == (10, 10, 22, 46)


def test_text_on_a_wide_crop_is_sized_as_on_the_frame_it_was_cut_from():
    assert pipeline.wide_size(1280, 400) == (1280, 720)
    assert pipeline.wide_size(640, 480) == (640, 480)
    wide, full = np.zeros((400, 1280, 3), np.uint8), np.zeros((720, 1280, 3), np.uint8)
    assert pipeline.label_scale(wide) == pytest.approx(text_scale(full))


def test_the_signal_picture_is_the_head_enlarged_without_smoothing():
    crop = head("red")
    picture = pipeline.head_picture(crop, "head C: red 2.9 s", (40, 40, 235), scale=8)
    big = cv2.resize(crop, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    rows, cols = np.where((picture == big[0, 0]).all(axis=2))
    assert picture.shape[0] > big.shape[0] and picture.shape[1] >= big.shape[1]
    y, x = rows.min(), cols.min()
    assert np.array_equal(picture[y:y + big.shape[0], x:x + big.shape[1]], big)
