"""Action recognition: model-free tests of sampling, crops, voting and segments, plus end-to-end
runs with a fake person detector and a fake action model on synthetic videos (no network
weights are loaded)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import supervision as sv
from conftest import REPO_ROOT, load_project_module

from core.config import NULL, ModelConfig, load_config
from core.models import Segmenter
from core.runner import run_pipeline
from core.video import VideoWriter, video_info

logic = load_project_module("action-recognition", "logic")


# ---------------------------------------------------------------- temporal sampling


def sampled(source_fps: float, frames: int, target: float = 15.0) -> list[int]:
    resampler = logic.Resampler(source_fps, target)
    out = []
    for index in range(frames):
        out += [index] * resampler.take(index)
    return out


def test_resampler_matches_the_reference_indices():
    # read_video_at_fps: output frame n is source frame round(n * source_fps / 15)
    assert sampled(24.0, 240) == [round(n * 1.6) for n in range(150)]
    assert sampled(24.0, 240)[:8] == [0, 2, 3, 5, 6, 8, 10, 11]
    assert sampled(30.0, 10) == [0, 2, 4, 6, 8]


def test_resampler_keeps_a_source_close_to_the_target_and_repeats_a_slower_one():
    assert sampled(15.2, 6) == [0, 1, 2, 3, 4, 5]
    assert sampled(10.0, 4) == [0, 1, 1, 2, 3, 3]     # 1.5 output frames per source frame
    with pytest.raises(ValueError):
        logic.Resampler(0, 15)


def test_resampler_fills_frames_skipped_by_a_live_source():
    resampler = logic.Resampler(30.0, 15.0)
    assert resampler.take(0) == 1
    assert resampler.take(9) == 4     # output frames 1-4 (source 2, 4, 6, 8) were skipped


# ---------------------------------------------------------------- spatial views


def test_resize_centre_crop_is_the_reference_view():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[:, :, 0] = np.linspace(0, 255, 1280, dtype=np.uint8)[None, :]
    view = logic.resize_centre_crop(frame)
    assert view.shape == (112, 112, 3)
    resized = np.linspace(0, 255, 171)
    # columns 30..141 of the 171-wide image (round((171 - 112) / 2) = 30)
    assert view[0, 0, 0] == pytest.approx(resized[30], abs=3)
    assert view[0, -1, 0] == pytest.approx(resized[141], abs=3)


def test_square_box_adds_the_margin_to_the_longer_side():
    assert logic.square_box((100, 100, 140, 200), margin=0.1) == pytest.approx(
        (60, 90, 180, 210))
    assert logic.square_box((0, 0, 50, 50), margin=0.0) == pytest.approx((0, 0, 50, 50))


def test_crop_square_pads_outside_the_frame_with_black():
    frame = np.full((100, 100, 3), 200, dtype=np.uint8)
    crop = logic.crop_square(frame, (-50, 0, 50, 100), size=20)
    assert crop.shape == (20, 20, 3)
    assert crop[:, :9].max() == 0          # left half was outside the frame
    assert crop[:, 11:].min() == 200


def test_person_boxes_need_enough_frames_and_cover_the_whole_window():
    samples = [{1: (10, 10, 20, 30), 2: (50, 50, 60, 60)}] * 3 + [{1: (14, 10, 24, 30)}] * 5
    boxes = logic.person_boxes(samples, min_samples=8, margin=0.0)
    assert list(boxes) == [1]                 # track 2 was seen on 3 of 8 frames only
    assert boxes[1] == pytest.approx((7, 10, 27, 30))   # union 10..24 x 10..30, squared
    assert logic.person_boxes(samples, min_samples=3, margin=0.0).keys() == {1, 2}
    assert logic.person_boxes([], min_samples=1) == {}


def test_to_model_input_is_rgb_channels_first_in_0_1():
    clip = np.zeros((16, 112, 112, 3), dtype=np.uint8)
    clip[..., 2] = 255                         # red in BGR
    x = logic.to_model_input(clip)
    assert x.shape == (1, 3, 16, 112, 112) and x.dtype == np.float32
    assert x[0, 0].min() == 1.0 and x[0, 1:].max() == 0.0
    with pytest.raises(ValueError):
        logic.to_model_input(np.zeros((16, 112, 112), dtype=np.uint8))


# ---------------------------------------------------------------- votes and segments


def test_top_k_sorts_and_checks_lengths():
    assert logic.top_k([0.1, 0.6, 0.3], ["a", "b", "c"], k=2) == [("b", 0.6), ("c", 0.3)]
    with pytest.raises(ValueError):
        logic.top_k([0.5, 0.5], ["a"])


def result(window, label, p=0.8, subject="#1", second=("other", 0.1), hop=0.5):
    mid = 0.5 + window * hop
    return logic.WindowResult(window, subject, mid - 0.5, mid, mid + 0.5,
                              ((label, p), second))


def test_majority_vote_and_tie_break():
    assert logic.majority_vote([result(0, "a"), result(1, "b"), result(2, "a")]) == "a"
    # one vote each: the label with the larger summed probability wins
    tie = [result(0, "a", 0.5, second=("b", 0.4)), result(1, "b", 0.6, second=("a", 0.3))]
    assert logic.majority_vote(tie) == "b"   # b: 0.4 + 0.6 = 1.0, a: 0.5 + 0.3 = 0.8
    assert logic.majority_vote([result(0, "a", 0.5), result(1, "b", 0.5)]) == "b"   # newest
    with pytest.raises(ValueError):
        logic.majority_vote([])


def test_vote_span():
    assert logic.vote_span(5, 3) == (4, 6)
    assert logic.vote_span(5, 2) == (5, 6)
    assert logic.vote_span(5, 1) == (5, 5)


def timeline_of(labels, smoothing=3, subject="#1"):
    timeline = logic.ActionTimeline(hop_s=0.5, smoothing=smoothing)
    for window, label in enumerate(labels):
        if label is not None:
            timeline.add(result(window, label, subject=subject))
        timeline.end_window(window)
    return timeline


def test_smoothing_removes_a_one_window_blip_and_segments_tile_time():
    timeline = timeline_of(["run"] * 4 + ["jump"] + ["run"] * 3 + ["swim"] * 4)
    segments = timeline.segments()
    assert [(s.label, s.windows) for s in segments] == [("run", 8), ("swim", 4)]
    assert segments[0].start_s == 0.25 and segments[0].end_s == pytest.approx(4.25)
    assert segments[1].start_s == pytest.approx(4.25)      # no gap, no overlap
    assert segments[1].end_s == pytest.approx(6.25)
    unsmoothed = timeline_of(["run"] * 4 + ["jump"] + ["run"] * 3, smoothing=1).segments()
    assert [s.label for s in unsmoothed] == ["run", "jump", "run"]


def test_a_missing_window_splits_a_segment():
    segments = timeline_of(["run", "run", None, "run", "run"]).segments()
    assert [(s.start_s, s.end_s, s.windows) for s in segments] == [
        (0.25, 1.25, 2), (1.75, 2.75, 2)]


def test_latest_waits_for_the_next_window():
    timeline = timeline_of(["run", "run", "jump"])
    latest, label = timeline.latest("#1")
    assert latest.window == 1 and label == "run"     # window 2 needs window 3 to be final
    assert [s.windows for s in timeline.segments(final_only=True)] == [2]
    assert timeline.latest("#9") is None
    assert timeline.smoothed("#1", 7) is None


def test_window_rows_hold_top_k_and_the_smoothed_label():
    timeline = timeline_of(["run", "jump", "run"])
    timeline.add(logic.WindowResult(2, logic.SCENE, 1, 1.5, 2, (("yoga", 0.9),)))
    rows = timeline.window_rows(k=3)
    assert [r["subject"] for r in rows] == ["#1", "#1", "scene", "#1"]
    assert rows[1]["label_1"] == "jump" and rows[1]["smoothed"] == "run"
    assert rows[2]["label_2"] == "" and rows[2]["prob_3"] == 0.0
    assert {"time_s", "label_3", "prob_3"} <= rows[0].keys()
    assert rows[2]["crop_x1"] == "" and rows[0]["crop_x1"] == ""   # results without a box


def test_main_labels_per_subject():
    segments = timeline_of(["run"] * 5 + ["swim"] * 2).segments()
    main = logic.main_labels(segments)
    assert main["#1"]["main_label"] == "run" and main["#1"]["labels"] == 2
    assert main["#1"]["main_share"] == pytest.approx(2.5 / 3.5, abs=0.01)


def test_label_colour_is_stable():
    assert logic.label_colour("push up") == logic.label_colour("push up")
    assert all(0 <= c <= 255 for c in logic.label_colour("yoga"))


def test_add_rejects_out_of_order_windows():
    timeline = timeline_of(["run", "run"])
    with pytest.raises(ValueError):
        timeline.add(result(1, "run"))


# ---------------------------------------------------------------- scene cuts and shots


def test_scene_cut_detector_fires_on_a_jump_in_grey_level_only():
    cuts = logic.SceneCutDetector(threshold=20)
    dark, light = np.full((36, 64), 40, np.uint8), np.full((36, 64), 200, np.uint8)
    noisy = dark.copy()
    noisy[:10] = 100                       # local motion: mean change 60 * 10/36 = 17
    assert [cuts.update(f) for f in (dark, dark, noisy, light, light)] == [
        False, False, False, True, False]
    off = logic.SceneCutDetector(threshold=None)
    assert not off.update(dark) and not off.update(light)
    assert logic.grey_thumbnail(np.zeros((720, 1280, 3), np.uint8)).shape == (36, 64)


def test_shot_ids_never_reuse_an_id_after_the_tracker_restarts():
    ids = logic.ShotIds()
    assert [ids.map(0), ids.map(1), ids.map(0)] == [0, 1, 0]
    ids.new_shot()                         # ByteTrack restarts at 0 after a reset
    assert [ids.map(0), ids.map(1)] == [2, 3]
    ids.new_shot()
    ids.new_shot()                         # a shot without anybody uses no id
    assert ids.map(0) == 4


def test_shot_frames_repeat_the_nearest_frame_of_the_own_shot():
    shots = [0] * 12 + [1] * 4
    assert logic.shot_frames(shots, 0) == list(range(12)) + [11] * 4
    assert logic.shot_frames(shots, 1) == [12] * 12 + [12, 13, 14, 15]
    assert logic.shot_frames([0, 1, 1, 2], 1) == [1, 1, 2, 2]
    with pytest.raises(ValueError):
        logic.shot_frames(shots, 2)
    assert logic.main_shot(shots) == 0
    assert logic.main_shot([0] * 8 + [1] * 8) == 1       # a tie goes to the later shot


def test_sample_buffer_keeps_the_shot_of_each_frame():
    buffer = logic.SampleBuffer(4)
    frame = np.zeros((2, 2, 3), np.uint8)
    buffer.add(frame, {0: (0, 0, 1, 1)}, 0.0, repeat=2, shot=0)
    buffer.add(frame, {2: (0, 0, 1, 1)}, 0.1, repeat=2, shot=1)
    assert list(buffer.shots) == [0, 0, 1, 1]
    assert buffer.shot_of(0) == 0 and buffer.shot_of(2) == 1 and buffer.shot_of(5) is None


def shot_result(window, label, shot, p=0.8, subject="scene"):
    mid = 0.5 + window * 0.5
    return logic.WindowResult(window, subject, mid - 0.5, mid, mid + 0.5,
                              ((label, p), ("other", 0.1)), shot=shot)


def test_votes_and_segments_stop_at_a_cut():
    timeline = logic.ActionTimeline(hop_s=0.5, smoothing=3)
    labels = [("run", 0.8), ("run", 0.8), ("swim", 0.6), ("swim", 0.8), ("swim", 0.8)]
    for window, (label, p) in enumerate(labels):
        if window == 3:
            timeline.add_cut(1.7)
        timeline.add(shot_result(window, label, shot=int(window >= 3), p=p))
        timeline.end_window(window)
    # across the cut, window 2 would side with window 3 (swim, 2 votes to 1); within its shot
    # it is a tie with window 1, won by run's larger probability
    assert timeline.smoothed("scene", 2) == "run"
    assert timeline.smoothed("scene", 3) == "swim"
    segments = timeline.segments()
    assert [(s.label, s.shot, s.windows) for s in segments] == [("run", 0, 3), ("swim", 1, 2)]
    assert segments[0].end_s == pytest.approx(1.7)      # clipped to the cut
    assert segments[1].start_s == pytest.approx(1.75)   # half a hop before its first centre
    assert timeline.shot_span(0) == (0.0, 1.7)
    assert timeline.shot_span(1) == (1.7, float("inf"))


def test_unsure_segments_are_flagged_in_segments_and_window_rows():
    timeline = logic.ActionTimeline(hop_s=0.5, smoothing=1, unsure_below=0.5)
    for window, (label, p) in enumerate([("run", 0.9), ("run", 0.8), ("jump", 0.3),
                                         ("jump", 0.6)]):
        timeline.add(shot_result(window, label, 0, p, subject="#1"))
        timeline.end_window(window)
    segments = timeline.segments()
    assert [(s.label, s.unsure) for s in segments] == [("run", False), ("jump", True)]
    assert segments[1].mean_probability == pytest.approx(0.45)
    assert segments[1].row()["unsure"] is True and segments[1].window_ids == [2, 3]
    rows = timeline.window_rows(k=2)
    assert [r["unsure"] for r in rows] == [False, False, True, True]
    assert rows[0]["shot"] == 0
    assert logic.label_text("long jump", 0.294, True) == "? long jump 29%"
    assert logic.label_text("long jump", 0.9, False) == "long jump"
    grey = logic.muted_colour((0, 0, 255))
    assert max(grey) - min(grey) < 255 * 0.35            # far less saturated


def test_pack_rows_shares_rows_between_people_never_seen_together():
    spans = {"#0": (0, 5), "#1": (5, 10), "#2": (6, 7), "#3": (10, 15), "#4": (11, 15)}
    assert logic.pack_rows(spans, 3) == [["#0", "#1", "#3"], ["#2", "#4"]]
    # one row only: the most recently seen subjects that fit are kept
    assert logic.pack_rows(spans, 1) == [["#0", "#1", "#4"]]
    assert logic.pack_rows({}, 3) == []
    crowd = {f"#{i}": (i, 20) for i in range(5)}        # all on screen together at the end
    assert logic.pack_rows(crowd, 2) == [["#3"], ["#4"]]
    segments = timeline_of(["run", "run"]).segments()
    assert logic.subject_spans(segments) == {"#1": (0.25, 1.25)}


# ---------------------------------------------------------------- end to end, fake models

FPS, WIDTH, HEIGHT, FRAMES = 30.0, 320, 240, 150   # 5 s; 75 sampled frames at 15 fps


def brightness_at(index: int) -> int:
    """Ground truth of the synthetic video: a grey square, dark for 2.5 s, then bright."""
    return 60 if index < 75 else 200


class FakePerson(Segmenter):
    """One person around the square, on every frame."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        self.device = "cpu"
        self.calls = 0

    @property
    def class_names(self) -> dict[int, str]:
        return {0: "person"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        self.calls += 1
        return sv.Detections(xyxy=np.array([[100, 60, 200, 200]], dtype=np.float32),
                             confidence=np.array([0.9], dtype=np.float32),
                             class_id=np.array([0]))


class NoOne(FakePerson):
    def predict(self, frame: np.ndarray) -> sv.Detections:
        self.calls += 1
        return sv.Detections.empty()


class FakeClassifier:
    """Says "dark" or "bright" from the mean of the clip: the clip's centre holds the square."""

    labels = ["dark", "bright", "other"]

    def __init__(self) -> None:
        self.shapes = []
        self.levels = []       # mean of the clip's centre, per frame
        self.calls = 0
        self.seconds = 0.0

    def predict(self, clip: np.ndarray) -> np.ndarray:
        self.shapes.append(clip.shape)
        self.levels.append(clip[:, 40:72, 40:72].mean(axis=(1, 2, 3)))
        self.calls += 1
        level = float(clip[:, 40:72, 40:72].mean())
        return np.array([0.9, 0.05, 0.05] if level < 130 else [0.05, 0.9, 0.05])


def write_synthetic_video(path: Path, cut: bool = False) -> None:
    """The square turns bright at 2.5 s; with ``cut`` the background jumps too (a hard cut)."""
    with VideoWriter(path, fps=FPS, crf=10) as writer:
        for index in range(FRAMES):
            background = 150 if cut and index >= 75 else 30
            frame = np.full((HEIGHT, WIDTH, 3), background, dtype=np.uint8)
            frame[80:180, 110:190] = brightness_at(index)
            writer.write(frame)


def run(tmp_path: Path, segmenter, overrides=None, cut: bool = False):
    project = load_project_module("action-recognition", "pipeline")
    source = tmp_path / ("synthetic_cut.mp4" if cut else "synthetic.mp4")
    if not source.exists():
        write_synthetic_video(source, cut)
    config = load_config(REPO_ROOT / "projects/action-recognition/config.yaml",
                         project.ActionRecognitionConfig,
                         {"source": str(source), "output_dir": str(tmp_path / "out"),
                          **(overrides or {})})
    classifier = FakeClassifier()
    pipeline = project.ActionRecognitionPipeline(config, segmenter=segmenter,
                                                 classifier=classifier)
    return run_pipeline(pipeline, config.source, config.output_dir,
                        max_frames=config.max_frames), classifier


def test_pipeline_end_to_end_per_person(tmp_path: Path):
    detector = FakePerson()
    result, classifier = run(tmp_path, detector)
    assert result.frames == FRAMES
    assert detector.calls == 75                   # detection runs on the 15 fps frames only
    assert classifier.calls == 8                  # windows end at sampled frames 15, 23, ... 71
    assert set(classifier.shapes) == {(16, 112, 112, 3)}

    assert [row["label"] for row in result.table] == ["dark", "bright"]
    subject = result.table[0]["subject"]
    assert subject.startswith("#") and result.table[1]["subject"] == subject
    boundary = result.table[0]["end_s"]
    assert 2.0 <= boundary <= 3.2                 # the switch at 2.5 s, within a window
    assert result.table[1]["start_s"] == boundary

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["windows"] == 8 and summary["sampled_fps"] == 15.0
    assert summary["subjects"][subject]["labels"] == 2
    assert len(summary["segments"]) == 2

    with result.extras["windows"].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 8 and {"label_1", "prob_3", "smoothed", "time_s"} <= rows[0].keys()
    assert rows[0]["label_1"] == "dark" and rows[-1]["label_1"] == "bright"

    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height, annotated.total_frames) == (WIDTH, HEIGHT, FRAMES)


def test_a_cut_gives_new_ids_and_no_clip_mixes_two_shots(tmp_path: Path):
    result, classifier = run(tmp_path, FakePerson(), cut=True)
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["scene_cuts_s"] == [2.5]
    # the same box on both sides of the cut, yet two people, one per shot
    assert [(row["subject"], row["shot"], row["label"]) for row in result.table] == [
        ("#0", 0, "dark"), ("#1", 1, "bright")]
    assert result.table[0]["end_s"] <= 2.5 <= result.table[1]["start_s"]
    # every clip stays on one side of the cut (dark square 60, bright square 200)
    assert all(levels.max() - levels.min() < 30 for levels in classifier.levels)
    assert classifier.calls == 8     # in each window only one of the two has 8 frames
    assert summary["unsure"] == {"below": 0.5, "segments": 0, "windows": 0, "of_segments": 2,
                                 "of_windows": classifier.calls}


def test_without_cut_detection_one_id_runs_through(tmp_path: Path):
    result, _ = run(tmp_path, FakePerson(), {"action.scene_cut_threshold": NULL}, cut=True)
    assert {row["subject"] for row in result.table} == {"#0"}


def test_low_probabilities_are_flagged_unsure(tmp_path: Path):
    result, _ = run(tmp_path, FakePerson(), {"action.unsure_below": 0.95})
    assert [row["unsure"] for row in result.table] == [True, True]   # 0.9 < 0.95
    with result.extras["windows"].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["unsure"] for row in rows} == {"True"}


def test_nobody_tracked_falls_back_to_the_whole_frame(tmp_path: Path):
    result, classifier = run(tmp_path, NoOne())
    assert {row["subject"] for row in result.table} == {"scene"}
    assert classifier.calls == 8


def test_frame_mode_needs_no_detector(tmp_path: Path):
    result, classifier = run(tmp_path, None, {"action.mode": "frame", "action.smoothing": 1})
    assert [row["label"] for row in result.table] == ["dark", "bright"]
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["detector"] is None


def test_a_video_shorter_than_one_window_still_writes_every_file(tmp_path: Path):
    result, classifier = run(tmp_path, FakePerson(), {"max_frames": 20})
    assert result.table == [] and classifier.calls == 0
    header = result.extras["windows"].read_text(encoding="utf-8").splitlines()[0]
    assert header.startswith("time_s,window,subject") and header.endswith("crop_y2")


def test_app_builds_without_loading_a_model():
    import gradio as gr

    app = load_project_module("action-recognition", "app")
    demo = app.build_demo()
    assert isinstance(demo, gr.Blocks)
    assert app.get_classifier.cache_info().currsize == 0
