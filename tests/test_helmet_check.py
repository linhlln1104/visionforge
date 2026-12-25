"""Helmet check: riders on bikes, the classifier crop, the vote, when a bike is judged, the
rate tables, the face blur, scene cuts, the pinned download - without a model.

The last tests run the whole pipeline on a synthetic two-shot video with a fake person/bike
"segmenter" (coloured blocks) and a fake helmet classifier (a red head is no helmet), so
tracking, the cut reset, drawing, encoding, events and every output file are exercised without
weights.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import load_project_module

from core.config import EventsConfig, ModelConfig
from core.runner import run_pipeline
from core.video import VideoWriter, video_info

logic = load_project_module("helmet-check", "logic")
pipeline = load_project_module("helmet-check", "pipeline")
classifier = load_project_module("helmet-check", "classifier")

H, N, A = logic.HELMET, logic.NO_HELMET, logic.ABSENT


# --------------------------------------------------------------------------- riders


def test_a_person_sitting_over_a_bike_rides_it():
    bike = [100, 200, 160, 300]
    rider = [110, 140, 150, 260]          # head above the bike, lower body inside it
    walker = [200, 150, 230, 300]         # beside the bike
    standing_behind = [105, 230, 150, 330]  # top below the bike's top: not on it
    assert logic.assign_riders(np.array([rider, walker, standing_behind]),
                               np.array([bike])) == [0, -1, -1]


def test_a_rider_goes_to_the_bike_overlapping_them_most():
    bikes = np.array([[100, 200, 160, 300], [130, 200, 220, 300]])
    rider = np.array([[140, 140, 200, 270]])
    assert logic.assign_riders(rider, bikes) == [1]
    assert logic.assign_riders(np.zeros((0, 4)), bikes) == []
    assert logic.assign_riders(rider, np.zeros((0, 4))) == [-1]


def test_crop_is_the_union_widened_and_kept_inside_the_frame():
    box = logic.union_box([[100, 200, 160, 300], [110, 140, 150, 260]])
    assert box == (100, 140, 160, 300)
    assert logic.crop_box(box, 0.15, 640, 360) == (91, 116, 169, 324)
    assert logic.crop_box((0, 0, 100, 100), 0.15, 90, 90) == (0, 0, 90, 90)
    assert logic.at_edge((1, 50, 60, 90), 640, 360, 2)
    assert logic.at_edge((10, 50, 60, 359), 640, 360, 2)
    assert not logic.at_edge((10, 50, 60, 90), 640, 360, 2)


def test_decode_takes_the_most_likely_class_of_every_seat():
    probs = np.array([[0.9, 0.05, 0.05], [0.1, 0.2, 0.7], [0.2, 0.7, 0.1],
                      [1, 0, 0], [1, 0, 0]])
    states = logic.decode(probs)
    assert states == (A, N, H, A, A)
    assert logic.riders_in(states) == [N, H]


# --------------------------------------------------------------------------- the vote


def reading(*seats, t=0.0):
    """``reading("N", "H")``: driver no helmet, P1 helmet (child seat empty)."""
    names = {"H": H, "N": N, "-": A}
    states = [A] + [names[s] for s in seats]
    states += [A] * (5 - len(states))
    return logic.Reading(t, tuple(states), 150.0, 1)


def test_threshold_is_a_share_of_the_readings_but_at_least_min_votes():
    rules = logic.JudgeRules(no_helmet_share=0.5, min_no_votes=2)
    assert [rules.threshold(n) for n in (1, 4, 5, 10)] == [2, 2, 3, 5]
    assert logic.JudgeRules(no_helmet_share=0.3).threshold(10) == 3


def test_vote_counts_riders_and_their_helmets():
    rules = logic.JudgeRules(no_helmet_share=0.5, min_no_votes=2)
    readings = [reading("H", "N"), reading("H", "N"), reading("H", "H"), reading("H"),
                reading("H", "N")]
    verdict = logic.vote(readings, rules)
    assert verdict.riders == 2 and verdict.seats == ("D", "P1")
    assert verdict.no_votes == (0, 3) and verdict.threshold == 3
    assert verdict.states == (H, N) and verdict.violation and verdict.no_helmet == 1
    # one "no" short of half: helmet
    verdict = logic.vote(readings[:2] + [reading("H", "H")] * 4, rules)
    assert verdict.states == (H, H) and not verdict.violation


def test_a_single_odd_reading_never_makes_a_violation():
    rules = logic.JudgeRules(no_helmet_share=0.1, min_no_votes=2)
    verdict = logic.vote([reading("N")] + [reading("H")] * 3, rules)
    assert verdict.states == (H,), "1 vote < min_no_votes"


def test_rider_count_ties_go_to_the_larger_count():
    verdict = logic.vote([reading("H"), reading("H"), reading("H", "H"), reading("H", "H")],
                         logic.JudgeRules())
    assert verdict.riders == 2


def test_child_seat_is_a_rider_when_most_readings_see_one():
    child = logic.Reading(0.0, (N, H, A, A, A), 150.0)
    empty = logic.Reading(0.0, (A, H, A, A, A), 150.0)
    verdict = logic.vote([child, child, child, empty], logic.JudgeRules())
    assert verdict.seats == ("P0", "D") and verdict.states == (N, H)
    assert logic.vote([child, child, empty, empty], logic.JudgeRules()).seats == ("D",)
    assert logic.vote([child] * 4, logic.JudgeRules(count_child=False)).seats == ("D",)


# --------------------------------------------------------------------------- when a bike is judged

BOX = (100.0, 140.0, 160.0, 300.0)


def test_bike_is_read_every_every_s_and_judged_at_max_readings():
    monitor = logic.HelmetMonitor(logic.JudgeRules(every_s=0.12, max_readings=3))
    judged, reads = [], 0
    for frame in range(20):
        t = frame * 0.04
        bike = monitor.seen(7, t, BOX, readable=True)
        if monitor.due(bike, t):
            reads += 1
            judged += monitor.observe(bike, reading("H", t=t))
        judged += monitor.step(t)
    assert reads == 3 and [b.number for b in judged] == [1]
    assert bike.judged_by == "enough readings" and bike.judged_s == pytest.approx(0.24)
    assert bike.status == logic.COMPLIANT and not monitor.due(bike, 1.0)


def test_bike_is_judged_once_no_longer_readable_with_enough_readings():
    rules = logic.JudgeRules(every_s=0.0, min_readings=4, max_readings=10, judge_after_s=0.2)
    monitor = logic.HelmetMonitor(rules)
    for k in range(4):
        bike = monitor.seen(1, k * 0.04, BOX, readable=True)
        monitor.observe(bike, reading("N", t=k * 0.04))
    assert monitor.step(0.12) == []
    monitor.seen(1, 0.16, BOX, readable=False)          # too small now
    assert monitor.step(0.28) == []                      # 0.16 s since readable
    judged = monitor.step(0.32)
    assert judged == [bike] and bike.judged_by == "no longer readable"
    assert bike.status == logic.VIOLATION and bike.verdict.no_helmet == 1
    assert monitor.step(0.4) == [], "judged once"


def test_bike_gone_with_too_few_readings_is_not_judged_and_forgotten():
    monitor = logic.HelmetMonitor(logic.JudgeRules(every_s=0.0, lost_s=1.0))
    bike = monitor.seen(3, 0.0, BOX, readable=True)
    monitor.observe(bike, reading("N"))
    assert monitor.step(0.5) == []
    assert monitor.step(1.0) == [] and 3 not in monitor.active
    assert bike.status == logic.NOT_JUDGED and bike.verdict is None
    again = monitor.seen(3, 1.1, BOX, readable=True)     # the tracker reuses the id
    assert again.number == 2


def test_scene_cut_and_video_end_judge_what_can_be_judged():
    monitor = logic.HelmetMonitor(logic.JudgeRules(every_s=0.0))
    full = monitor.seen(1, 0.0, BOX, readable=True)
    short = monitor.seen(2, 0.0, BOX, readable=True)
    for k in range(4):
        monitor.observe(full, reading("N", t=k * 0.04))
    monitor.observe(short, reading("H"))
    judged = monitor.new_shot(0.5)
    assert judged == [full] and full.judged_by == "scene cut"
    assert short.judged_by == "scene cut with too few readings" and monitor.shot == 2
    late = monitor.seen(1, 0.6, BOX, readable=True)      # same tracker id, new shot
    assert late.number == 3 and late.shot == 2
    for k in range(4):
        monitor.observe(late, reading("H", t=0.6 + k * 0.04))
    assert monitor.finish(1.0) == [late] and monitor.finish(1.0) == []
    assert late.judged_by == "video end"
    assert logic.compliance_pct(monitor.bikes) == 50.0


def test_rate_rows_bin_bikes_by_the_moment_they_were_judged():
    monitor = logic.HelmetMonitor(logic.JudgeRules(every_s=0.0))
    for track, (t, seat) in enumerate([(10.0, "H"), (50.0, "N"), (70.0, "H")]):
        bike = monitor.seen(track, t, BOX, readable=True)
        for _ in range(4):
            monitor.observe(bike, reading(seat, "H", t=t))
        monitor._judge(bike, t, "test")
    rows = logic.rate_rows(monitor.bikes, 60.0, 90.0)
    assert [r["time_s"] for r in rows] == [0.0, 60.0]
    assert (rows[0]["bikes_judged"], rows[0]["violations"], rows[0]["compliance_pct"]) == \
        (2, 1, 50.0)
    assert (rows[0]["riders"], rows[0]["riders_no_helmet"]) == (4, 1)
    assert rows[1]["compliance_pct"] == 100.0
    assert logic.rate_rows([], 60.0, 10.0)[0]["compliance_pct"] == ""
    with pytest.raises(ValueError):
        logic.rate_rows([], 0.0, 10.0)


# --------------------------------------------------------------------------- privacy


def test_face_band_leaves_only_the_top_edge_of_a_riders_head():
    box = (100, 100, 200, 300)
    rider = logic.face_band(box, None, riding=True)
    small, large = 0.3 * 100, 0.27 * 200                  # the lesser and the greater guess
    assert rider[1] == int(100 + 0.2 * small) and rider[3] == int(np.ceil(100 + 1.1 * large))
    walker = logic.face_band(box, None, riding=False)
    assert walker[1] < 100 and walker[3] == rider[3]


def test_face_band_follows_the_head_in_the_mask():
    mask = np.zeros((400, 400), bool)
    mask[100:140, 170:190] = True      # the head, on the right of the box
    mask[140:300, 110:200] = True      # the body
    band = logic.face_band((100, 100, 200, 300), mask, riding=True)
    centre = (band[0] + band[2]) / 2
    assert centre == pytest.approx(180, abs=2) and band[2] - band[0] == pytest.approx(32, abs=2)


@pytest.mark.parametrize("riding", [True, False])
@pytest.mark.parametrize("bottom", [487, 562, 645, 705])
def test_the_face_stays_covered_when_the_persons_box_loses_its_legs(bottom, riding):
    """The cause of the jumping blur: at 11.1-11.2 s of the sample the box of the driver of
    bike 13 ends at the feet, then at the handlebar. The head does not move (hair from y 270,
    brows at 296, chin at 345), but a blur placed by a share of the box height does."""
    mask = np.zeros((720, 1280), bool)
    mask[270:345, 640:695] = True                         # the head
    mask[345:bottom, 595:774] = True                      # shoulders and below
    x0, y0, x1, y1 = logic.face_band((595, 270, 774, bottom), mask, riding=riding)
    assert y0 <= 290 and y1 >= 350 and x0 <= 640 and x1 >= 695


def test_the_face_is_covered_when_a_car_hides_all_but_the_head():
    mask = np.zeros((720, 1280), bool)
    mask[182:268, 60:122] = True                          # little more than a head in a helmet
    band = logic.face_band((52, 180, 144, 268), mask, riding=False)
    assert band[1] <= 180 and band[3] >= 260              # the mouth is at y 250


def test_blur_region_changes_only_the_band():
    image = np.zeros((100, 100, 3), np.uint8)
    image[::2, ::2] = 255                                 # a fine pattern a blur removes
    before = image.copy()
    logic.blur_region(image, (20, 30, 60, 70))
    assert np.array_equal(image[:30], before[:30]) and np.array_equal(image[:, 60:], before[:, 60:])
    assert image[35:65, 25:55].std() < before[35:65, 25:55].std() / 4
    logic.blur_region(image, (95, 95, 140, 140))          # clipped, no error


def test_face_memory_holds_a_lost_face_for_hold_s():
    memory = logic.FaceMemory(0.5)
    assert memory.update(0.0, [(0, 0, 10, 10)]) == []
    assert memory.update(0.3, []) == [(0, 0, 10, 10)]
    assert memory.update(0.6, []) == []
    assert memory.faces == []


def test_face_memory_follows_a_moving_face_through_a_missed_frame():
    memory = logic.FaceMemory(0.5)
    for k in range(10):                                   # 10 px a frame to the right
        assert memory.update(k / 25, [(100 + 10 * k, 50, 140 + 10 * k, 90)]) == [], \
            "a face seen again is not held at its old place too"
    (x0, _, x1, _), = memory.update(10 / 25, [])
    assert x0 <= 200 and x1 >= 237, "the face is at 200-240 now"
    (x0, _, x1, _), = memory.update(20 / 25, [])
    assert x1 - x0 <= 60 + 1, "a held band never runs further than half its width"


def test_face_memory_holds_only_people_the_detector_was_sure_of():
    memory = logic.FaceMemory(0.5)
    memory.update(0.0, [(0, 0, 10, 10), (50, 0, 60, 10)], [True, False])
    memory.update(0.04, [(0, 0, 10, 10), (50, 0, 60, 10)], [False, False])
    assert memory.update(0.08, []) == [(0, 0, 10, 10)]


# --------------------------------------------------------------------------- scene cuts


def test_scene_cut_detector_finds_a_hard_cut_only():
    detector = logic.SceneCutDetector()
    grey = np.full((90, 160, 3), 120, np.uint8)
    moved = grey.copy()
    moved[10:30, 10:40] = 200
    green = np.zeros_like(grey)
    green[..., 1] = 200
    assert [detector.update(f, t) for t, f in enumerate([grey, moved, green, grey])] == \
        [False, False, True, True]


def test_labels():
    monitor = logic.HelmetMonitor(logic.JudgeRules(every_s=0.0))
    bike = monitor.seen(1, 0.0, BOX, readable=True)
    assert logic.bike_label(bike, 4) == "#1"
    monitor.observe(bike, reading("H", "N"))
    assert logic.bike_label(bike, 4) == "#1 checking"
    for _ in range(3):
        monitor.observe(bike, reading("H", "N"))
    monitor.finish(1.0)
    assert logic.bike_label(bike, 4) == "#1 2 riders, 1 NO HELMET"
    assert logic.verdict_text(bike.verdict) == "2 riders: D helmet, P1 NO helmet"


# --------------------------------------------------------------------------- the download


def test_fetch_checks_the_hash_and_renames_only_a_good_download(tmp_path: Path):
    source = tmp_path / "published.onnx"
    source.write_bytes(b"model bytes")
    digest = hashlib.sha256(b"model bytes").hexdigest()
    target = tmp_path / "weights" / "helmet_classifier.onnx"
    with pytest.raises(ValueError, match="Checksum mismatch"):
        classifier.fetch(target, source.as_uri(), "0" * 64)
    assert not target.exists() and list(target.parent.iterdir()) == []
    assert classifier.fetch(target, source.as_uri(), digest) == target
    assert target.read_bytes() == b"model bytes"
    target.write_bytes(b"something else")                 # replaced on disk: refused
    with pytest.raises(ValueError, match="not the pinned"):
        classifier.fetch(target, source.as_uri(), digest)


def test_fetch_says_clearly_when_the_file_is_gone(tmp_path: Path):
    target = tmp_path / "helmet_classifier.onnx"
    with pytest.raises(FileNotFoundError, match="put it at"):
        classifier.fetch(target, (tmp_path / "missing.onnx").as_uri(), "0" * 64)
    assert not target.exists()


def test_the_pinned_url_is_one_commit():
    assert classifier.REVISION in classifier.URL and len(classifier.SHA256) == 64


# --------------------------------------------------------------------------- whole pipeline


WIDTH, HEIGHT, FPS = 480, 320, 10.0
SHOT, FRAMES = 30, 60
GREY, SAND = (128, 128, 128), (150, 190, 210)
BIKE, BODY = (40, 40, 40), (200, 80, 20)
HELMET_COLOUR, HAIR_COLOUR = (0, 220, 255), (0, 0, 230)


class FakeDetector:
    """Dark blocks are motorbikes, blue blocks with their head are people."""

    device = "cpu"
    class_names = {0: "person", 3: "motorcycle"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        boxes, masks, classes = [], [], []
        near = lambda colour: np.all(np.abs(frame.astype(int) - colour) < 30, axis=2)  # noqa: E731
        people = near(BODY) | near(HELMET_COLOUR) | near(HAIR_COLOUR)
        for class_id, pixels in ((0, people), (3, near(BIKE))):
            count, labels = cv2.connectedComponents(pixels.astype(np.uint8))
            for label in range(1, count):
                mask = labels == label
                if mask.sum() < 200:
                    continue
                ys, xs = np.nonzero(mask)
                boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
                masks.append(mask)
                classes.append(class_id)
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(xyxy=np.array(boxes, np.float32), mask=np.array(masks),
                             confidence=np.full(len(boxes), 0.9, np.float32),
                             class_id=np.array(classes))


class FakeClassifier:
    """The driver has no helmet when the top quarter of the crop shows a red head."""

    positions = logic.POSITIONS
    classes = logic.CLASSES

    def __init__(self) -> None:
        self.crops: list[tuple[int, int]] = []

    def predict(self, crop: np.ndarray) -> np.ndarray:
        self.crops.append(crop.shape[:2])
        top = crop[: crop.shape[0] // 3]
        red = np.all(np.abs(top.astype(int) - HAIR_COLOUR) < 30, axis=2).mean() > 0.01
        probs = np.tile([1.0, 0.0, 0.0], (5, 1))
        probs[1] = [0.0, 0.1, 0.9] if red else [0.0, 0.9, 0.1]
        return probs


def draw_rider(frame, x, head, *, rider=True):
    frame[220:300, x:x + 70] = BIKE
    if rider:
        frame[150:260, x + 20:x + 50] = BODY
        frame[128:150, x + 24:x + 46] = head


def write_video(path: Path) -> None:
    with VideoWriter(path, fps=FPS, crf=12) as writer:
        for index in range(FRAMES):
            if index < SHOT:  # shot 1: a rider with a helmet, one without, a parked bike
                frame = np.full((HEIGHT, WIDTH, 3), GREY, np.uint8)
                draw_rider(frame, 40 + index, HELMET_COLOUR)
                draw_rider(frame, 250 + index // 2, HAIR_COLOUR)
                draw_rider(frame, 390, None, rider=False)
            else:  # shot 2, another street: one rider with a helmet
                frame = np.full((HEIGHT, WIDTH, 3), SAND, np.uint8)
                draw_rider(frame, 150, HELMET_COLOUR)
            writer.write(frame)


def make(tmp_path: Path, **extra):
    source = tmp_path / "street.mp4"
    write_video(source)
    data = {"source": source, "output_dir": tmp_path / "out",
            "model": ModelConfig(classes=["person", "motorcycle"], duplicate_iou=None)}
    data.update(extra)
    config = pipeline.HelmetConfig(**data)
    fake = FakeClassifier()
    return config, pipeline.HelmetCheckPipeline(config, segmenter=FakeDetector(),
                                                classifier=fake), fake


def test_pipeline_judges_each_bike_once_and_logs_the_violation(tmp_path: Path):
    config, built, fake = make(tmp_path, events=EventsConfig())
    result = run_pipeline(built, config.source, config.output_dir)
    summary = result.summary
    assert result.frames == FRAMES
    assert summary["scene_cuts_s"] == [pytest.approx(SHOT / FPS)]
    assert (summary["bikes_judged"], summary["violations"]) == (3, 1)
    assert (summary["riders"], summary["riders_no_helmet"]) == (3, 1)
    assert summary["compliance_pct"] == pytest.approx(66.7)
    assert [(r["shot"], r["bikes_judged"], r["violations"]) for r in result.table] == \
        [(1, 2, 1), (2, 1, 0)]
    assert summary["classifier_calls"] == 30, "10 readings for each of the 3 ridden bikes"
    assert all(h >= 160 for h, _ in fake.crops), "bike + rider + margin"

    bikes = {b["bike"]: b for b in summary["bikes"]}
    assert len(bikes) == 3, "the parked bike is never read"
    bad = [b for b in bikes.values() if b["status"] == logic.VIOLATION]
    assert len(bad) == 1 and bad[0]["seats"] == "D:N" and bad[0]["shot"] == 1
    assert bad[0]["judged_by"] == "enough readings" and bad[0]["no_votes"] == "10"

    records = [json.loads(line) for line in
               result.events_path.read_text(encoding="utf-8").splitlines()]
    assert [r["type"] for r in records] == ["helmet_violation"]
    event = records[0]
    assert event["track_id"] == bad[0]["bike"] and event["episode"] == f"bike-{bad[0]['bike']}"
    assert event["values"]["no_votes"] == [10] and event["values"]["votes_needed"] == 5
    assert event["message"] == f"bike {bad[0]['bike']}: 1 of 1 rider without a helmet " \
                               "(D NO helmet)"
    x0, y0, x1, y1 = event["box"]
    assert y1 - y0 == pytest.approx(172, abs=4) and x1 - x0 == pytest.approx(70, abs=4)
    assert (result.evidence_dir.parent / event["evidence"]["snapshot"]).is_file()

    assert set(result.extras) == {"bikes", "per minute", "timeline", "readings", "snapshots",
                                  "sheet", "event log"}
    with result.extras["bikes"].open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == list(pipeline.BIKE_COLUMNS) and len(rows) == 3
    for row in rows:
        assert cv2.imread(str(result.extras["snapshots"] / row["snapshot"])) is not None
    with result.extras["per minute"].open(encoding="utf-8") as handle:
        minute = list(csv.DictReader(handle))
    assert len(minute) == 1 and minute[0]["bikes_judged"] == "3"
    with result.extras["timeline"].open(encoding="utf-8") as handle:
        timeline = list(csv.DictReader(handle))
    assert [float(r["time_s"]) for r in timeline] == [float(k) for k in range(6)]
    assert cv2.imread(str(result.extras["sheet"])) is not None
    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height, annotated.total_frames) == (WIDTH, HEIGHT, FRAMES)


def test_event_pictures_the_bike_where_it_was_best_seen(tmp_path: Path):
    """Judged at the scene cut, the violation bike's event still gets a snapshot: the frame
    where it was read at its largest (here its first reading, at x = 250), with the box it had
    there - not the box of its last frame (x = 264) on a frame of the next shot."""
    judge = pipeline.JudgeConfig(max_readings=50)  # never enough readings: judged at the cut
    config, built, _ = make(tmp_path, events=EventsConfig(), judge=judge)
    result = run_pipeline(built, config.source, config.output_dir)
    records = [json.loads(line) for line in
               result.events_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    event = records[0]
    assert event["values"]["judged_by"] == "scene cut" and event["frame"] == SHOT
    assert event["values"]["seen_s"] <= 0.2, "its first readings: the box is as tall later"
    x0, _, x1, _ = event["box"]
    assert x0 == pytest.approx(250, abs=2) and x1 == pytest.approx(320, abs=2)
    folder = result.evidence_dir.parent
    snapshot = cv2.imread(str(folder / event["evidence"]["snapshot"]))
    assert snapshot.shape == (HEIGHT, WIDTH, 3)
    assert snapshot[200:215, 100:200].mean(axis=(0, 1)) == pytest.approx(GREY, abs=12), \
        "the picture is of shot 1 (grey street), not of the sandy shot 2"
    crop = cv2.imread(str(folder / event["evidence"]["extras"]["crop"]))
    assert crop is not None and crop.shape[0] >= 160, "bike + rider + margin"
    assert built.best_frames == {}, "frames are kept only while a bike is being read"


def test_pipeline_blurs_faces_unless_turned_off(tmp_path: Path):
    def frame_10(blur: bool) -> np.ndarray:
        folder = tmp_path / ("blur" if blur else "plain")
        folder.mkdir()
        config, built, _ = make(folder, privacy=pipeline.PrivacyConfig(blur_faces=blur))
        result = run_pipeline(built, config.source, config.output_dir, max_frames=11)
        capture = cv2.VideoCapture(str(result.video_path))
        for _ in range(11):
            ok, frame = capture.read()
        capture.release()
        return frame

    blurred, plain = frame_10(True), frame_10(False)
    # the rider without a helmet at x = 255..: the head changes, the body below it does not
    band = (slice(134, 160), slice(282, 298))
    assert np.abs(blurred[band].astype(int) - plain[band].astype(int)).mean() > 20
    body = (slice(180, 215), slice(282, 298))
    assert np.abs(blurred[body].astype(int) - plain[body].astype(int)).mean() < 10


def test_people_the_detector_doubts_are_blurred_but_never_judged(tmp_path: Path):
    config, built, fake = make(tmp_path)
    assert pipeline.detector_config(config).confidence == 0.1
    assert pipeline.detector_config(config.model_copy(update={
        "privacy": pipeline.PrivacyConfig(blur_faces=False)})).confidence == 0.3
    sure = built.segmenter.predict

    def doubtful(frame):
        found = sure(frame)
        found.confidence = np.where(found.class_id == 0, 0.2, 0.9).astype(np.float32)
        return found

    built.segmenter.predict = doubtful
    built.start(video_info(config.source))
    capture = cv2.VideoCapture(str(config.source))
    ok, frame = capture.read()
    capture.release()
    scene = built.process(frame, 0)
    head = (slice(134, 160), slice(276, 294))             # the bare-headed rider at x = 250..
    assert np.abs(scene[head].astype(int) - frame[head].astype(int)).mean() > 20
    assert fake.crops == [] and all(not b.readings for b in built.monitor.bikes)


def test_config_rejects_a_model_without_people_or_bikes(tmp_path: Path):
    with pytest.raises(ValueError, match="motorcycle"):
        pipeline.HelmetConfig(source=tmp_path / "x.mp4", output_dir=tmp_path,
                              model=ModelConfig(classes=["person"]))
    with pytest.raises(ValueError, match="max_readings"):
        pipeline.JudgeConfig(min_readings=5, max_readings=4)
