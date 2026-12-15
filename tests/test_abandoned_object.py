"""Abandoned object: background model, blobs, ghosts, owner, unattended / abandoned / picked up -
without a model.

The unit tests drive ``projects/abandoned-object/logic.py`` with synthetic frames and people.
The last tests run the whole pipeline on a synthetic video with a colour-threshold "segmenter"
registered as ``fake-left-luggage``, so video reading, tracking, the background model,
drawing, encoding and the JSON / CSV / PNG outputs are exercised without weights.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import load_project_module

from core.config import EventsConfig, ModelConfig
from core.models import Segmenter, register_backend
from core.runner import run_pipeline
from core.video import VideoWriter, video_info

logic = load_project_module("abandoned-object", "logic")
pipeline = load_project_module("abandoned-object", "pipeline")
evaluate = load_project_module("abandoned-object", "evaluate")

H, W = 120, 160
RED, GREEN, DARK = (40, 40, 220), (40, 200, 40), (60, 30, 20)


def floor(height: int = H, width: int = W, seed: int = 0) -> np.ndarray:
    """A grey textured floor (uint8 BGR), the same on every call with the same seed."""
    rng = np.random.default_rng(seed)
    noise = cv2.GaussianBlur(rng.normal(0, 25, (height, width)).astype(np.float32), (0, 0), 2)
    grey = np.clip(130 + noise, 0, 255).astype(np.uint8)
    return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)


def square(frame: np.ndarray, centre: tuple[int, int], half: int, colour) -> np.ndarray:
    x, y = centre
    cv2.rectangle(frame, (x - half, y - half), (x + half - 1, y + half - 1), colour, -1)
    return frame


def person_box(centre: tuple[float, float]) -> tuple[float, float, float, float]:
    x, y = centre
    return (x - 6, y - 12, x + 6, y + 12)


def draw_person(frame: np.ndarray, centre, colour) -> np.ndarray:
    x0, y0, x1, y1 = (int(v) for v in person_box(centre))
    cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), colour, -1)
    return frame


def model(**overrides) -> logic.BackgroundModel:
    settings = dict(learn_frames=10, sample_every=2, short_samples=5, change_threshold=35,
                    still_threshold=25, rest_frames=10, adapt_frames=0)
    settings.update(overrides)
    return logic.BackgroundModel((H, W), **settings)


def no_people() -> np.ndarray:
    return np.zeros((H, W), bool)


# --- image helpers -----------------------------------------------------------------------------


@pytest.mark.parametrize("count", [3, 4, 5, 12, 13])
def test_median_image_is_the_per_pixel_median(count):
    rng = np.random.default_rng(count)
    images = [rng.integers(0, 256, (7, 9, 3), dtype=np.uint8) for _ in range(count)]
    expected = np.sort(np.stack(images), axis=0)[(count - 1) // 2]  # lower median when even
    assert np.array_equal(logic.median_image(images), expected)


def test_channel_difference_takes_the_largest_channel():
    a = np.zeros((2, 2, 3), np.uint8)
    b = a.copy()
    b[0, 0] = (10, 50, 20)
    b[1, 1] = (0, 0, 200)
    assert logic.channel_difference(a, b).tolist() == [[50, 0], [0, 200]]


def test_find_blobs_keeps_plausible_sizes_only():
    static = np.zeros((H, W), bool)
    static[10:20, 10:20] = True  # 10 px: kept
    static[50:52, 50:52] = True  # 2 px: too small
    static[60:115, 80:150] = True  # 70 px: too large (a person-sized or light change)
    blobs = logic.find_blobs(static, min_side=4, max_side=40, min_area=9)
    assert [blob.box for blob in blobs] == [(10, 10, 20, 20)]
    assert blobs[0].area == 100 and blobs[0].centre == (15.0, 15.0)


def test_ghost_has_its_outline_in_the_background_not_in_the_frame():
    empty = floor().astype(np.float32)
    with_object = square(floor(), (80, 60), 8, DARK).astype(np.float32)
    mask = np.zeros((H, W), bool)
    mask[52:68, 72:88] = True
    assert logic.is_ghost(empty, with_object, mask)  # object in the background only
    assert not logic.is_ghost(with_object, empty, mask)  # a new object in the frame


# --- background model --------------------------------------------------------------------------


def test_object_put_down_becomes_static_after_rest_and_short_lag():
    background = model()
    first_static = None
    for index in range(80):
        frame = floor()
        if index >= 30:
            square(frame, (80, 60), 6, DARK)
        static = background.update(frame, no_people(), index)
        if first_static is None and static[60, 80]:
            first_static = index
    assert background.ready
    # The median of 5 samples taken every 2nd frame needs 3 samples with the object (~5
    # frames), then 10 frames at rest.
    assert first_static is not None and 30 + 10 <= first_static <= 30 + 10 + 6
    assert not static[10, 10]  # the floor around it is not static


def test_moving_object_never_becomes_static():
    background = model()
    for index in range(100):
        frame = floor()
        x = 20 + (index * 3) % 120
        square(frame, (x, 60), 6, DARK)
        assert not background.update(frame, no_people(), index).any()


def test_pixels_under_a_person_keep_their_age():
    background = model()
    for index in range(60):
        frame = square(floor(), (80, 60), 6, DARK) if index >= 20 else floor()
        people = no_people()
        if 36 <= index < 50:  # someone stands over the object for 14 frames
            people[40:80, 60:100] = True
        static = background.update(frame, people, index)
    assert static[60, 80]
    assert background.age[60, 80] < 4 * background.rest_frames  # capped


def test_person_standing_at_the_start_leaves_no_ghost():
    background = model()
    for index in range(80):
        frame = floor()
        people = no_people()
        if index < 25:  # stands still through the learning frames, then leaves
            draw_person(frame, (40, 60), RED)
            people[46:74, 32:48] = True
        static = background.update(frame, people, index)
        assert not static.any(), index
    assert background.known.all()  # learned once uncovered and still


def test_forget_and_absorb():
    background = model()
    for index in range(40):
        frame = floor()
        if index >= 15:
            square(frame, (80, 60), 6, DARK)
        static = background.update(frame, no_people(), index)
    region = static.copy()
    assert region.any()
    background.forget(region)
    assert not background.age[region].any()
    background.absorb(region, frame)
    assert background.difference(frame)[60, 80] == 0


# --- people and attendance ---------------------------------------------------------------------


def test_people_memory_holds_missed_people_and_finds_the_nearest():
    memory = logic.PeopleMemory(hold_frames=3, history_frames=10)
    memory.update([logic.Person(1, person_box((50, 50))), logic.Person(2, person_box((90, 50)))],
                  0)
    memory.update([logic.Person(2, person_box((95, 50)))], 1)
    person, distance = memory.nearest((60, 50), 2)
    assert person.track_id == 1 and distance == pytest.approx(10)
    assert {p.track_id for p in memory.present(4)} == {2}  # 1 last seen 4 frames ago
    assert [index for index, _ in memory.between(1, 5)] == [1]


def test_colour_histograms_tell_clothes_apart():
    red = draw_person(floor(), (50, 60), RED)
    green = draw_person(floor(), (50, 60), GREEN)
    mask = np.zeros((H, W), np.uint8)
    mask[48:72, 44:56] = 1
    a, b = logic.colour_histogram(red, mask), logic.colour_histogram(green, mask)
    assert logic.histogram_distance(a, logic.colour_histogram(red, mask)) == pytest.approx(0,
                                                                                         abs=1e-6)
    assert logic.histogram_distance(a, b) > 0.8
    assert logic.colour_histogram(red, np.zeros_like(mask)) is None
    assert logic.histogram_distance(a, None) is None


def rules(**overrides) -> logic.Rules:
    settings = dict(radius=30, owner_frames=20, unattended_frames=20, abandoned_frames=50,
                    attend_frames=3, clear_frames=3, min_side=4, max_side=40, min_area=9,
                    pickup_frames=20)
    settings.update(overrides)
    return logic.Rules(**settings)


def run_attendance(near: list[bool]) -> dict[str, list[int]]:
    item, changes = logic.Attendance(), {}
    for index, is_near in enumerate(near):
        change = logic.attendance_step(item, is_near, index, 1, rules())
        if change:
            changes.setdefault(change, []).append(index)
    return changes


def test_unattended_then_abandoned_counted_from_the_first_frame_alone():
    changes = run_attendance([True] * 10 + [False] * 60)
    assert changes == {"unattended": [30], "abandoned": [60]}


def test_someone_coming_back_ends_unattended_but_not_an_alarm():
    back = run_attendance([True] * 5 + [False] * 30 + [True] * 5 + [False] * 10)
    assert back == {"unattended": [25], "attended": [37]}  # 3 frames near to count
    alarm = run_attendance([False] * 55 + [True] * 10 + [False] * 5 + [True] * 10)
    assert alarm == {"unattended": [20], "abandoned": [50], "person_near": [57, 72]}


def test_a_short_brush_past_does_not_reset_the_clock():
    changes = run_attendance([False] * 15 + [True] * 2 + [False] * 10)
    assert changes == {"unattended": [20]}


# --- the monitor -------------------------------------------------------------------------------


def make_monitor(**rule_overrides) -> logic.LeftLuggageMonitor:
    background = model()
    memory = logic.PeopleMemory(hold_frames=2, history_frames=80)
    return logic.LeftLuggageMonitor(background, rules(**rule_overrides), memory)


def scene_frame(index: int, *, owner_path, picker_path, object_from: int | None,
                object_until: int | None, object_centre=(95, 60)):
    """Frame, people and people mask for a scripted scene."""
    frame = floor()
    present = object_from is not None and index >= object_from and (
        object_until is None or index < object_until)
    if present:
        square(frame, object_centre, 6, DARK)
    people, mask = [], no_people()
    for track_id, path, colour in ((1, owner_path, RED), (2, picker_path, GREEN)):
        centre = path(index)
        if centre is None:
            continue
        draw_person(frame, centre, colour)
        x0, y0, x1, y1 = (int(v) for v in person_box(centre))
        person_mask = np.zeros((H, W), np.uint8)
        person_mask[max(0, y0):y1, max(0, x0):x1] = 1
        mask |= person_mask.astype(bool)
        people.append(logic.Person(track_id, person_box(centre),
                                   logic.colour_histogram(frame, person_mask)))
    return frame, people, mask


def owner_walks_in_drops_and_leaves(index: int):
    if index < 30:
        return None
    if index < 50:
        return (20 + 3 * (index - 30), 60)
    if index < 60:
        return (80, 60)
    if index < 80:
        return (80 + 4 * (index - 60), 60)
    return None


def picker_comes_at_150(index: int):
    if 150 <= index < 175:
        return (95, 78)
    return None


def run_scene(monitor, frames: int, **scene) -> list:
    events = []
    for index in range(frames):
        frame, people, mask = scene_frame(index, **scene)
        events += monitor.update(frame, people, mask, index)
    return events


def test_left_object_gets_its_owner_and_raises_the_alarm_then_is_picked_up():
    monitor = make_monitor()
    events = run_scene(monitor, 200, owner_path=owner_walks_in_drops_and_leaves,
                       picker_path=picker_comes_at_150, object_from=55, object_until=165)
    kinds = [(event.kind, event.person) for event in events]
    assert kinds == [("placed", 1), ("unattended", None), ("abandoned", 1),
                     ("person_near", 2), ("picked_up", 2)]
    placed, unattended, abandoned, near, picked = events
    [obj] = monitor.objects
    # The owner is more than 30 px from the object from x = 126, frame 72.
    assert obj.alone_since == 72 or obj.state == logic.REMOVED
    assert unattended.frame == 72 + 20 and abandoned.frame == 72 + 50
    assert near.frame == 150 + 2 and "different clothes" in near.note
    assert 165 <= picked.frame <= 168 and obj.removed_by == 2
    assert "different clothes" in obj.by_owner
    assert monitor.active == []


def test_picked_up_by_the_owner_track_before_the_alarm():
    def owner(index):
        first = owner_walks_in_drops_and_leaves(index)
        return first if first is not None else ((95, 75) if 110 <= index < 130 else None)

    monitor = make_monitor()
    events = run_scene(monitor, 140, owner_path=owner, picker_path=lambda i: None,
                       object_from=55, object_until=120)
    assert [(e.kind, e.person) for e in events] == [
        ("placed", 1), ("unattended", None), ("attended", 1), ("picked_up", 1)]
    assert events[-1].note == "same track"


def test_object_with_nobody_near_has_no_owner_and_no_events():
    monitor = make_monitor()
    events = run_scene(monitor, 120, owner_path=lambda i: None, picker_path=lambda i: None,
                       object_from=40, object_until=None)
    assert events == []
    [obj] = monitor.objects
    assert not obj.owned and obj.active


def test_object_there_from_the_start_is_part_of_the_background():
    monitor = make_monitor()
    events = run_scene(monitor, 120, owner_path=owner_walks_in_drops_and_leaves,
                       picker_path=lambda i: None, object_from=0, object_until=None)
    assert events == [] and monitor.objects == []


def test_update_rejects_frames_out_of_order():
    monitor = make_monitor()
    monitor.update(floor(), [], no_people(), 5)
    with pytest.raises(ValueError, match="increase"):
        monitor.update(floor(), [], no_people(), 5)


# --- evaluation helper --------------------------------------------------------------------------


def test_parse_caviar_reads_boxes_and_roles(tmp_path: Path):
    xml = tmp_path / "gt.xml"
    xml.write_text(
        '<dataset><frame number="3"><objectlist>'
        '<object id="0"><box h="20" w="10" xc="50" yc="40"/><hypothesislist><hypothesis>'
        "<role>walker</role></hypothesis></hypothesislist></object>"
        '<object id="4"><box h="8" w="8" xc="100" yc="60"/><hypothesislist><hypothesis>'
        "<role>leaving object</role></hypothesis></hypothesislist></object>"
        "</objectlist></frame></dataset>", encoding="utf-8")
    assert evaluate.parse_caviar(xml) == {3: [("0", (45.0, 30.0, 55.0, 50.0), "walker"),
                                              ("4", (96.0, 56.0, 104.0, 64.0), "leaving object")]}
    settings = {"unattended_seconds": 2, "abandoned_seconds": 5, "attend_seconds": 0.3}
    near = [(n, n < 5) for n in range(70)]
    assert evaluate.replay(near, 10, settings) == {"unattended": [25], "abandoned": [55]}


# --- the whole pipeline on a synthetic video ---------------------------------------------------

FPS, FRAMES, VW, VH = 25, 225, 320, 240
PERSON = 0


@register_backend("fake-left-luggage")
class RedPersonSegmenter(Segmenter):
    """Finds red rectangles ("people") by thresholding; returns real masks."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {PERSON: "person"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        blue, green, red = (frame[..., i].astype(int) for i in range(3))
        mask = (red > 150) & (green < 100) & (blue < 100)
        count, labels = cv2.connectedComponents(mask.astype(np.uint8))
        boxes, masks = [], []
        for label in range(1, count):
            component = labels == label
            if component.sum() < 50:
                continue
            ys, xs = np.nonzero(component)
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            masks.append(component)
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(xyxy=np.array(boxes, dtype=np.float32), mask=np.array(masks),
                             confidence=np.full(len(boxes), 0.9, dtype=np.float32),
                             class_id=np.full(len(boxes), PERSON))


def walker_x(index: int) -> int | None:
    """Walks in from the left (frames 10-39), stands at x = 150 (40-59), leaves right."""
    if index < 10:
        return None
    if index < 40:
        return 20 + round(130 * (index - 10) / 30)
    if index < 60:
        return 150
    x = 150 + 8 * (index - 60)
    return x if x < VW + 20 else None


def write_synthetic_video(path: Path) -> None:
    base = floor(VH, VW, seed=3)
    with VideoWriter(path, fps=FPS, crf=18) as writer:
        for index in range(FRAMES):
            frame = base.copy()
            if index >= 50:
                square(frame, (170, 150), 9, DARK)  # the bag, put down at frame 50
            x = walker_x(index)
            if x is not None:
                cv2.rectangle(frame, (x - 12, 110), (x + 12, 170), (30, 30, 230), -1)
            writer.write(frame)


def make_config(tmp_path: Path, source: Path):
    return pipeline.AbandonedObjectConfig(
        source=source, output_dir=tmp_path / "out", model=ModelConfig(backend="fake-left-luggage"),
        tracker={"track_activation_threshold": 0.5},
        background={"learn_seconds": 0.8, "short_seconds": 0.6, "sample_every": 2,
                    "rest_seconds": 0.6},
        objects={"min_size": 0.03, "max_size": 0.2},
        rules={"radius": 0.15, "unattended_seconds": 1.0, "abandoned_seconds": 3.0,
               "owner_seconds": 2.0},
        output={"min_long_side": 600},
    )


def test_pipeline_raises_the_alarm_and_writes_all_outputs(tmp_path: Path):
    source = tmp_path / "synthetic.mp4"
    write_synthetic_video(source)
    config = make_config(tmp_path, source)
    result = run_pipeline(pipeline.AbandonedObjectPipeline(config), source, config.output_dir)

    assert result.frames == FRAMES
    [row] = result.table
    assert row["state_at_end"] == "abandoned" and row["owner"] != ""
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    kinds = [event["event"] for event in summary["events"]]
    assert kinds == ["placed", "unattended", "abandoned"]
    unattended, abandoned = (e["time_s"] for e in summary["events"][1:])
    assert abandoned - unattended == pytest.approx(2.0, abs=0.05)
    # The walker is more than 48 px (0.15 x 320) from the bag from x = 218, frame 69.
    assert unattended == pytest.approx(69 / FPS + 1.0, abs=0.2)
    assert summary["alarms"] == 1 and summary["model"]["backend"] == "fake-left-luggage"

    annotated = video_info(result.video_path)  # drawn enlarged 2x (min_long_side 600)
    assert (annotated.width, annotated.height, annotated.total_frames) == (2 * VW, 2 * VH, FRAMES)
    assert set(result.extras) == {"events", "timeline", "alarm 1"}
    snapshot = cv2.imread(str(result.extras["alarm 1"]))
    assert snapshot.shape == (2 * VH, 4 * VW, 3)
    with result.extras["events"].open(encoding="utf-8", newline="") as handle:
        assert [r["event"] for r in csv.DictReader(handle)] == kinds
    with result.extras["timeline"].open(encoding="utf-8", newline="") as handle:
        timeline = list(csv.DictReader(handle))
    assert len(timeline) == FRAMES and timeline[-1]["abandoned"] == "1"


def test_pipeline_emits_object_events_with_evidence(tmp_path: Path):
    source = tmp_path / "synthetic.mp4"
    write_synthetic_video(source)
    config = make_config(tmp_path, source).model_copy(update={"events": EventsConfig()})
    result = run_pipeline(pipeline.AbandonedObjectPipeline(config), source, config.output_dir)

    records = [json.loads(line) for line in
               result.events_path.read_text(encoding="utf-8").splitlines()]
    assert [(r["type"], r["severity"]) for r in records] == [
        ("placed", "info"), ("unattended", "warning"), ("abandoned", "alarm")]
    events = result.summary["events"]
    assert [r["video_s"] for r in records] == [pytest.approx(e["time_s"], abs=0.01)
                                               for e in events]
    assert {r["episode"] for r in records} == {"object-1"} and records[0]["track_id"] == 1
    assert records[0]["evidence"] is None
    box = records[2]["box"]  # in input pixels, while the video is drawn at 2x
    assert 0 <= box[0] < box[2] <= VW and 0 <= box[1] < box[3] <= VH
    for record in records[1:]:
        snapshot = cv2.imread(str(result.evidence_dir.parent / record["evidence"]["snapshot"]))
        assert snapshot.shape == (2 * VH, 2 * VW, 3)


def test_pipeline_writes_headers_when_nothing_happens(tmp_path: Path):
    source = tmp_path / "empty.mp4"
    with VideoWriter(source, fps=FPS, crf=18) as writer:
        for _ in range(40):
            writer.write(floor(VH, VW, seed=3))
    config = make_config(tmp_path, source)
    result = run_pipeline(pipeline.AbandonedObjectPipeline(config), source, config.output_dir)
    assert result.table == [] and result.summary["events"] == []
    header = result.extras["events"].read_text(encoding="utf-8").splitlines()
    assert header == [",".join(pipeline.EVENT_COLUMNS)]
