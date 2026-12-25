"""Queue manager: tracks to visits, the clock with breaks, the pictures, the page and its files -
without a model.

The unit tests drive ``projects/queue-monitor/visits.py`` with synthetic tracks of boxes and
two-number appearance vectors. The last tests run the whole pipeline on a synthetic video with
colour thresholds as the "segmenter" and the mean colour of a crop as the "encoder".
"""

from __future__ import annotations

import base64
import csv
import gc
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import load_project_module
from pydantic import ValidationError

from core.config import PolygonConfig, load_config
from core.desk import script_json
from core.runner import run_pipeline
from core.video import VideoInfo, VideoWriter, video_info

visits = load_project_module("queue-monitor", "visits")
manager = load_project_module("queue-monitor", "manager")
pipeline = load_project_module("queue-monitor", "pipeline")
appearance = load_project_module("queue-monitor", "appearance")

FPS = 5
RULES = visits.VisitRules()
TALL = 100


def square(x0: float, x1: float) -> np.ndarray:
    return np.array([[x0, 150], [x1, 150], [x1, 250], [x0, 250]], dtype=float)


# Along the floor (feet at y = 200): staff 0-100, counter 100-200, line 200-500, side 600-700.
AREAS = visits.Areas(square(200, 500), square(100, 200), square(600, 700), square(0, 100))


def look(angle: float) -> np.ndarray:
    """A unit appearance vector; two people differ by the angle between them (degrees)."""
    return np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])


def person(path: list[tuple[float, float]], angle: float = 0.0, start: float = 0.0):
    """A track along ``[(seconds, x), ...]``: standing still between equal x, else walking."""
    times, xs = (np.array(column, dtype=float) for column in zip(*path, strict=True))
    t = np.arange(round(times[0] * FPS), round(times[-1] * FPS) + 1) / FPS
    x = np.interp(t, times, xs)
    box = np.column_stack([x - 20, np.full(len(t), 200 - TALL), x + 20, np.full(len(t), 200)])
    seen = np.arange(0, len(t), 3)
    return visits.Track(t + start, box, t[seen] + start, np.tile(look(angle), (len(seen), 1)),
                        np.arange(len(seen)))


def customer(angle: float = 0.0, start: float = 0.0, wait: float = 20, serve: float = 15,
             side: bool = False):
    """Walks in from x = 560, waits at 300, is served at 150, leaves (by the side table)."""
    end = 6 + wait + serve
    path = [(0, 560), (3, 300), (3 + wait, 300), (6 + wait, 150), (end, 150)]
    path += [(end + 5, 650), (end + 20, 650)] if side else [(end + 5, 800)]
    return person(path, angle, start)


def found(*tracks, stop: float = 1000.0, start: float = 0.0, rules=RULES):
    return visits.find_visits([(tracks, start, stop)], AREAS, rules)


# --- helpers -----------------------------------------------------------------------------------


def test_the_counter_wins_where_areas_overlap_and_missing_areas_are_skipped():
    areas = visits.Areas(square(100, 300), square(100, 200))
    assert list(areas.where([[150, 200], [250, 200], [650, 200]])) == ["counter", "line", "out"]


def test_feet_are_estimated_from_the_body_height_while_the_legs_are_hidden():
    track = person([(0, 300), (10, 300)])
    track.box[20:23, 3] = 150  # somebody walks past in front for 0.6 s
    assert visits.feet(track)[:, 1] == pytest.approx(200)
    assert visits.feet(track, picture_height=180)[:, 1] == pytest.approx(179)


def test_stays_join_over_short_breaks():
    inside = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1], dtype=bool)
    assert [(a, b) for a, b, _ in visits.stays(inside, np.arange(11.0), 4)] == [(0, 4), (10, 10)]
    assert visits.stays(np.zeros(0, bool), np.zeros(0), 4) == []


# --- repairing the tracks ----------------------------------------------------------------------


def test_a_track_that_goes_on_with_somebody_else_is_cut_there():
    track = person([(0, 300), (30, 300)])
    track.look[track.look_t >= 15] = look(90)
    first, second = visits.split_track(track, RULES)
    assert first.t[-1] == pytest.approx(15, abs=0.7)
    assert len(first.t) + len(second.t) == len(track.t)
    assert visits.alike(first.mean_look(), second.mean_look()) == pytest.approx(0, abs=0.05)


def test_one_odd_look_does_not_cut_a_track():
    track = person([(0, 300), (30, 300)])
    track.look[20] = look(90)
    assert len(visits.split_track(track, RULES)) == 1


@pytest.mark.parametrize(("gap", "shift", "angle", "joined"), [
    (3, 0, 0, True),
    (3, 0, 65, True),      # half hidden in the line: the looks may differ
    (3, 0, 85, False),     # somebody else
    (3, 100, 0, False),    # one body height away
    (12, 0, 0, False),     # too long ago
])
def test_pieces_of_one_person_are_linked(gap, shift, angle, joined):
    first = person([(0, 300), (10, 300)])
    second = person([(10 + gap, 300 + shift), (30, 300 + shift)], angle)
    assert len(visits.link_tracks([second, first], AREAS, RULES)) == (1 if joined else 2)


def test_outside_the_line_linking_needs_the_same_look():
    pieces = [person([(0, 550), (10, 550)]), person([(12, 550), (20, 550)], 65)]
    assert len(visits.link_tracks(pieces, AREAS, RULES)) == 2


def test_two_boxes_on_one_person_for_a_moment_overlap_only_once():
    linked, = visits.link_tracks([person([(0, 300), (10, 300)]), person([(9.4, 300), (20, 300)])],
                                 AREAS, RULES)
    assert np.all(np.diff(linked.t) > 0)
    assert (linked.t[0], linked.t[-1]) == (0, 20)


# --- visits ------------------------------------------------------------------------------------


def test_a_visit_has_the_moments_of_joining_service_and_leaving():
    visit, = found(customer(wait=20, serve=15, side=True), start=-100)
    assert visit.joined == pytest.approx(3, abs=1.0)
    assert visit.started == pytest.approx(25, abs=0.7)
    assert visit.ended == pytest.approx(41, abs=0.7)
    assert visit.side == pytest.approx((45.6, 61), abs=1.0)
    assert not visit.joined_unseen and not visit.cut


def test_walking_straight_to_the_counter_is_no_wait():
    visit, = found(person([(0, 560), (4, 150), (20, 150), (24, 800)]))
    assert visit.waited == 0


def test_passing_by_the_counter_or_only_standing_in_the_lane_is_no_visit():
    assert found(person([(0, 560), (5, 150), (7, 150), (12, 560)])) == []
    assert found(person([(0, 560), (3, 300), (60, 300), (63, 560)])) == []


def test_a_step_away_from_the_counter_does_not_end_the_visit():
    path = [(0, 560), (4, 150), (20, 150), (21, 260), (25, 260), (26, 150), (40, 150), (44, 800)]
    assert len(found(person(path))) == 1


def test_the_same_track_can_come_twice():
    path = [(0, 560), (4, 150), (20, 150), (24, 560), (60, 560), (64, 150), (80, 150), (84, 800)]
    first, second = found(person(path))
    assert first.ended < 25 and second.started > 60


def test_visits_at_the_edges_of_the_recording_are_marked():
    track = customer(wait=20, serve=15)
    early, = found(track.cut(10, 1000), start=10)
    assert early.joined_unseen and early.joined == 10
    late, = found(track.cut(0, 35), stop=35)
    assert late.cut and not late.joined_unseen


# --- staff and returns -------------------------------------------------------------------------


def test_staff_are_known_by_place_by_time_and_by_look():
    behind = person([(0, 50), (100, 50)], 0)
    helping = person([(120, 150), (140, 150)], 10)       # the same person before the counter
    seated = person([(0, 180), (300, 180)], 180)         # at the counter for five minutes
    guest = customer(90, start=150)
    visit, = found(behind, helping, seated, guest)
    assert visit.track.look[0] == pytest.approx(look(90))


def test_staff_are_recognised_over_a_break_but_nobody_is_followed_over_it():
    recordings = [([person([(0, 50), (100, 50)], 0)], 0, 100),
                  ([person([(505, 150), (520, 150)], 5), customer(90, start=510)], 500, 1000)]
    visit, = visits.find_visits(recordings, AREAS, RULES)
    assert visit.started > 525
    halves = [([person([(0, 150), (20, 150)])], 0, 20), ([person([(21, 150), (40, 150)])], 21, 90)]
    assert len(visits.find_visits(halves, AREAS, RULES)) == 2


def test_the_most_alike_earlier_visit_is_suggested_as_a_return():
    first, other, again = customer(0), customer(80, start=100), customer(5, start=300)
    result = found(first, other, again)
    assert [visit.returns for visit in result] == [None, None, 0]
    assert result[2].similarity == pytest.approx(np.cos(np.radians(5)), abs=1e-3)
    assert found(first, customer(5, start=10))[1].returns is None  # both there at once


# --- the recorder ------------------------------------------------------------------------------


def test_the_clock_must_move_forward():
    build = manager.VisitsConfig.model_validate
    assert build({"clock": [{"at": 0, "time": "09:00:00"}, {"at": 60, "time": "09:30:00"}]})
    for clock in ([], [{"at": 5}], [{"at": 0, "time": "9am"}], [{"at": 0, "time": "09:61:00"}],
                  [{"at": 0, "time": "09:00:00"}, {"at": 60, "time": "09:00:30"}],
                  [{"at": 0, "time": "09:00:00"}, {"at": 0, "time": "10:00:00"}]):
        with pytest.raises(ValidationError):
            build({"clock": clock})
    with pytest.raises(ValidationError):
        build({"rules": {"min_seconds": 3}})


def recorder(tmp_path, clock=None, encoder=None, **page):
    config = manager.VisitsConfig.model_validate(
        {"clock": clock or [{"at": 0, "time": "10:00:00"}], "page": page})
    info = VideoInfo(width=800, height=300, fps=FPS, total_frames=0)
    return manager.VisitRecorder(config, info, AREAS.line, AREAS.counter,
                                 encoder or (lambda crops: np.ones((len(crops), 2))))


def test_time_of_day_jumps_over_a_break(tmp_path):
    clock = [{"at": 0, "time": "10:00:00"}, {"at": 60, "time": "11:30:00"}]
    record = recorder(tmp_path, clock)
    assert manager.hms(record.clock.day_time(59.8)) == "10:00:59"
    assert manager.hms(record.clock.day_time(60)) == "11:30:00"
    assert (record.clock.part(59.8), record.clock.part(60)) == (0, 1)
    record.frames = 90 * FPS
    assert record.parts() == [[36000, 36060, 0], [41400, 41430, 60]]
    record.frames = 30 * FPS  # stopped before the break
    assert record.parts() == [[36000, 36030, 0]]


def people(*boxes, confidence: float = 0.9) -> sv.Detections:
    xyxy = np.array(boxes, dtype=np.float32)
    return sv.Detections(xyxy=xyxy, confidence=np.full(len(xyxy), confidence, np.float32),
                         class_id=np.zeros(len(xyxy), dtype=int),
                         tracker_id=np.arange(1, len(xyxy) + 1))


def test_only_people_near_the_counter_are_looked_at_and_covered_pictures_score_lower(tmp_path):
    sizes = []

    def encoder(crops):
        sizes.append(len(crops))
        return np.ones((len(crops), 2))

    record = recorder(tmp_path, encoder=encoder)
    frame = np.zeros((300, 800, 3), np.uint8)
    record.add(frame, 0, people([130, 100, 170, 200], [230, 100, 270, 200], [240, 100, 280, 200],
                                [730, 0, 770, 100]))
    record.add(frame, 1, people([130, 100, 170, 200]))  # looked at every third frame only
    assert sizes == [3]
    alone, covered, _ = (score for score, _ in record.pictures)
    assert alone > covered + 1
    picture = cv2.imdecode(np.frombuffer(record.pictures[0][1], np.uint8), cv2.IMREAD_COLOR)
    assert picture.shape[1::-1] == manager.PHOTO_WH


def test_the_person_is_cut_out_of_the_crop():
    frame = np.full((100, 100, 3), 200, np.uint8)
    mask = np.zeros((100, 100), bool)
    mask[30:70, 40:60] = True
    crop = appearance.person_crop(frame, np.array([40, 30, 60, 70]), mask)
    assert crop.shape == (51, 31, 3)  # 2 % and 10 pixels wider than the box
    assert crop[0, 0, 0] == appearance.FILL and crop[25, 15, 0] == 200
    assert np.all(appearance.person_crop(frame, np.array([90, 90, 120, 130]), None) == 200)


def test_text_from_the_config_cannot_leave_the_script_element():
    text = script_json({"title": "</script><b>&"})
    assert "<" not in text
    assert json.loads(text) == {"title": "</script><b>&"}


# --- the camera view as text -------------------------------------------------------------------


def test_the_counter_config_loads_and_its_view_round_trips():
    folder = Path(pipeline.__file__).parent
    config = load_config(folder / "config-counter.yaml", pipeline.QueueMonitorConfig)
    assert Path(config.source).is_file()
    text = pipeline.view_to_yaml(config)
    again = pipeline.parse_view(text, config)
    assert again.visits == config.visits
    assert pipeline.view_to_yaml(again) == text
    assert load_config(folder / "config.yaml", pipeline.QueueMonitorConfig).visits is None


def test_another_view_does_not_inherit_the_sample_title_or_areas():
    folder = Path(pipeline.__file__).parent
    config = load_config(folder / "config-counter.yaml", pipeline.QueueMonitorConfig)
    areas = "lane: [[0,0],[1,0],[1,1]]\nservice: [[0,0],[1,0],[0,1]]\n"
    other = pipeline.parse_view(areas, config).visits
    assert (other.page.title, other.page.note, other.side, other.staff) == ("", "", None, None)
    assert other.clock[0].time == "00:00:00"
    assert other.rules == config.visits.rules
    for text in (areas + "clok: 3", areas + "clock: [{at: 3}]", areas + "side: 4", "lane: 1"):
        with pytest.raises(ValueError):
            pipeline.parse_view(text, config)


# --- the whole pipeline ------------------------------------------------------------------------

SHIRTS = {"red": (0, 0, 255), "green": (0, 200, 0)}
SCENES = {  # seconds -> x of the feet; the second stretch starts at 30 s
    "red": [(0, 560), (3, 300), (10, 300), (12, 150), (20, 150), (24, 780)],
    "green": [(4, 560), (7, 400), (12, 400), (13, 300), (21, 300), (23, 150), (28, 150),
              (29, 150)],
}
AGAIN = [(31, 560), (34, 150), (44, 150), (48, 780)]


def shirt_x(name: str, seconds: float) -> float | None:
    for path in (SCENES[name], AGAIN if name == "red" else []):
        if path and path[0][0] <= seconds <= path[-1][0]:
            return float(np.interp(seconds, *zip(*path, strict=True)))
    return None


class ShirtSegmenter:
    """Finds the two shirts by their colour."""

    device = "cpu"
    class_names = {0: "person"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        masks = [np.all(np.abs(frame.astype(int) - color) < 70, axis=2)
                 for color in SHIRTS.values()]
        masks = [mask for mask in masks if mask.sum() > 200]
        if not masks:
            return sv.Detections.empty()
        stack = np.stack(masks)
        return sv.Detections(xyxy=sv.mask_to_xyxy(stack).astype(np.float32), mask=stack,
                             confidence=np.full(len(stack), 0.9, np.float32),
                             class_id=np.zeros(len(stack), dtype=int),
                             data={"class_name": np.array(["person"] * len(stack))})


def mean_colour(crops: list[np.ndarray]) -> np.ndarray:
    return np.stack([crop[crop.shape[0] // 2, crop.shape[1] // 2] / 255 for crop in crops])


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    folder = tmp_path_factory.mktemp("visits")
    source = folder / "shop.mp4"
    with VideoWriter(source, FPS, 14) as writer:
        for index in range(50 * FPS):
            frame = np.full((300, 800, 3), 128, np.uint8)
            for name, color in SHIRTS.items():
                x = shirt_x(name, index / FPS)
                if x is not None:
                    cv2.rectangle(frame, (int(x) - 20, 100), (int(x) + 20, 199), color, -1)
            writer.write(frame)

    def area(points: np.ndarray, name: str = "area") -> PolygonConfig:
        return PolygonConfig(name=name, units="pixel", points=[tuple(p) for p in points.tolist()])

    config = pipeline.QueueMonitorConfig(
        source=source, output_dir=folder, lane=area(AREAS.line), service=area(AREAS.counter),
        visits={"side": area(AREAS.side, "Shelf <1>").model_dump(),
                "clock": [{"at": 0, "time": "10:00:00"}, {"at": 30, "time": "11:00:00"}],
                "page": {"title": "Test </script> shop", "limit_seconds": 14, "width": 400,
                         "fps": 2.5}})
    return run_pipeline(pipeline.QueueMonitorPipeline(config, ShirtSegmenter(), mean_colour),
                        source, folder)


def page_data(path: Path) -> tuple[dict, str]:
    text = path.read_text(encoding="utf-8")
    match = re.search(r'const DATA=(\{.*?\}), CLIP="([^"]*)";', text)
    assert match, "the page has no data"
    return json.loads(match[1]), match[2]


def test_pipeline_writes_one_row_per_visit(finished):
    with finished.extras["visits"].open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["ticket"] for row in rows] == ["C-01", "C-02", "C-03"]
    assert [row["joined"][:7] for row in rows] == ["10:00:0", "10:00:0", "11:00:0"]
    assert int(rows[0]["waited_s"]) == pytest.approx(8, abs=2)
    assert int(rows[1]["waited_s"]) == pytest.approx(15, abs=2)
    assert rows[2]["looks_like"] == "C-01"
    assert finished.summary["visits"]["visits"] == 3
    assert finished.summary["visits"]["waited_over_limit"] == 1
    assert finished.summary["visits"]["returns_to_check"] == 1


def test_the_page_holds_the_records_the_pictures_and_the_video(finished, tmp_path):
    data, clip = page_data(finished.extras["manager"])
    assert data["title"] == "Test </script> shop"
    assert data["side"] == "Shelf <1>"
    assert data["parts"] == [[36000, 36030, 0], [39600, 39620, 30]]
    assert (data["width"], data["fps"], data["limit"]) == (400, 2.5, 14)
    first, second, again = data["visits"]
    assert (first["prev"], second["prev"], again["prev"]) == (0, 0, 1)
    x0, _, x1, _ = first["box"][round((36011.5 + 4 - first["t0"]) / data["step"])]
    assert (x0 + x1) / 2 == pytest.approx(75, abs=4)  # at the counter, in the page's pixels
    assert base64.b64decode(first["photo"])[:2] == b"\xff\xd8"
    video = tmp_path / "clip.mp4"
    video.write_bytes(base64.b64decode(clip))
    info = video_info(video)
    assert (info.width, info.height) == (400, 150)
    assert info.total_frames / info.fps == pytest.approx(50, abs=0.5)


def test_a_large_video_is_written_next_to_the_page(tmp_path):
    record = recorder(tmp_path, embed_mb=0)
    record.add(np.zeros((300, 800, 3), np.uint8), 0, sv.Detections.empty())
    files = record.finish(tmp_path, "shop")
    data, clip = page_data(files["manager"])
    assert clip == "file:shop_manager.mp4"
    assert files["manager video"].stat().st_size > 0
    assert data["visits"] == []
    assert record.summary()["mean_wait_s"] is None


def test_an_interrupted_run_leaves_no_video_behind(tmp_path):
    record = recorder(tmp_path)
    record.add(np.zeros((300, 800, 3), np.uint8), 0, sv.Detections.empty())
    folder = record.clip.path.parent
    assert folder.is_dir()
    del record
    gc.collect()
    assert not folder.exists()


def test_the_page_video_keeps_time_when_a_live_source_skips_frames(tmp_path):
    record = recorder(tmp_path)
    for index in (0, 1, 7, 8, 20):
        record.add(np.zeros((300, 800, 3), np.uint8), index, sv.Detections.empty())
    assert record.clip.frames == 21
    record.finish(tmp_path, "live")
