"""Collision, source-clock and end-to-end checks without model weights."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import PROJECTS_DIR, load_project_module
from pydantic import ValidationError

from core.config import load_config
from core.runner import run_pipeline
from core.video import VideoInfo, VideoWriter, read_frame, video_info

logic = load_project_module("video-synopsis")
p = load_project_module("video-synopsis", "pipeline")


def patch(frame, x=0, y=0):
    return logic.Patch(frame, x, y, np.zeros((8, 10, 3), np.uint8), np.ones((8, 10), np.uint8))


def test_clearance_boundary_and_both_coordinates():
    a = patch(2)
    assert a.conflicts(patch(8, 15, 13), 6)
    assert not a.conflicts(patch(8, 16, 13), 6)
    assert not a.conflicts(patch(8, 15, 14), 6)
    assert not a.conflicts(patch(8, 10), 0)


def test_no_speedup_even_over_holes_and_multiple_sources_in_one_frame():
    tracks = {5: [patch(6), patch(8)], 2: [patch(1, 80), patch(2, 80)], 7: [patch(9)]}
    plan = logic.schedule(tracks, 10, 6)
    assert plan.composite and plan.frames == 3
    assert plan.offsets == {5: 6, 2: 1, 7: 8}
    assert [[(k, box.source) for k, box in plan.slots[t]] for t in range(3)] == [
        [(5, 6), (2, 1)], [(2, 2), (7, 9)], [(5, 8)]]
    for t, visible in plan.slots.items():
        assert all(t + plan.offsets[key] == crop.source for key, crop in visible)


@pytest.mark.parametrize("length", [3, 4])
def test_never_show_a_composite_unless_it_saves_time(length):
    plan = logic.schedule({1: [patch(1), patch(2)], 2: [patch(0), patch(1)]}, length, 0)
    assert not plan.composite and plan.frames == 4
    assert plan.reason == "no_time_saved"


def test_plan_bails_out_rather_than_silently_omitting_vehicles():
    assert logic.schedule({}, 90, 0).reason == "no_complete_tracks"
    assert logic.schedule({1: []}, 90, 0).reason == "missing_masks"
    plan = logic.schedule({1: [patch(4), patch(5)]}, 90, 0, work_limit=1)
    assert plan.reason == "scheduling_limit" and not plan.slots


def test_background_and_review_use_only_available_frames():
    images = [np.full((43, 12, 3), i, np.uint8) for i in [0, 50, 60, 100]]
    assert np.all(logic.median_background(images) == 55)
    row = {"first_frame": 1, "last_frame": 12}
    assert logic.review_bounds(row, 25, 14) == (0, 14)
    assert logic.review_bounds(row, 25, 40, padding_s=0) == (1, 13)


def test_no_collisions_or_lost_observations():
    rng = np.random.default_rng(41)
    tracks = {n: [patch(n + j, *rng.integers(0, 40, size=2)) for j in range(7)]
              for n in range(24)}
    plan = logic.schedule(tracks, 200, 4)
    assert plan.composite
    assert sum(map(len, plan.slots.values())) == 24 * 7
    for items in plan.slots.values():
        for i, (_, a) in enumerate(items):
            assert not any(a.conflicts(b, 4) for _, b in items[i + 1:])


def config(**settings):
    return load_config(PROJECTS_DIR / "video-synopsis/config.yaml", p.SynopsisConfig, settings)


def test_defaults_and_invalid_values():
    cfg = config()
    assert cfg.source.is_file() and cfg.source.parent.name == "turning-counts"
    assert cfg.synopsis.gap_px == 6
    with pytest.raises(ValidationError):
        config(**{"synopsis.gap_px": -1})
    with pytest.raises(ValidationError):
        config(gates=[cfg.gates[0], cfg.gates[0]])


class ColourSegmenter:
    device = "cpu"
    class_names = {2: "car"}

    def predict(self, frame):
        mask = frame[:, :, 2] > 180
        if not mask.any():
            return sv.Detections.empty()
        x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
        return sv.Detections(xyxy=np.array([[x, y, x + w, y + h]], np.float32),
                             confidence=np.array([.95]), class_id=np.array([2]),
                             mask=mask[None])


def movie(tmp_path):
    src = tmp_path / "test.mp4"
    with VideoWriter(src, fps=10) as writer:
        for i in range(88):
            frame = np.zeros((180, 320, 3), np.uint8)
            j = i % 44
            if 6 <= j < 38:
                x = 7 + 9 * (j - 6)
                y = 75 if i < 44 else 115
                frame[y:y + 24, x:x + 27] = [0, 0, 255]
            writer.write(frame)
    return src


def setup(**overrides):
    gates = [
        dict(name="west", points=[[0, 0], [.24, 0], [.24, 1], [0, 1]]),
        dict(name="east", points=[[.76, 0], [1, 0], [1, 1], [.76, 1]]),
    ]
    return p.SynopsisPipeline(config(gates=gates, **overrides), ColourSegmenter())


def test_composite_source_mapping_and_review(tmp_path: Path):
    src = movie(tmp_path)
    pipe = setup()
    result = run_pipeline(pipe, src, tmp_path / "out")
    summary = result.summary
    assert summary["mode"] == "composite"
    assert summary["completed_movements"] == 2 and summary["mixed_frames"] > 0
    assert summary["overlapping_mask_pixels"] == 0
    assert video_info(result.video_path).total_frames == summary["replay_frames"] < 88
    assert len(result.table) == 2
    with result.extras["frame index"].open(newline="") as f:
        index = list(csv.DictReader(f))
    assert len(index) == sum(row["visible_frames"] for row in result.table)
    offsets = {row["vehicle"]: row["offset_frames"] for row in result.table}
    for row in index:
        assert int(row["source_frame"]) - int(row["replay_frame"]) == offsets[int(row["vehicle"])]
    assert result.table[1]["first_frame"] > 44
    review = p.write_review(src, result.table[1], 88, tmp_path / "clip.mp4")
    assert video_info(review).total_frames < 60
    assert read_frame(review, 12)[115:139, :, 2].max() > 180


def test_prefix_fallback_is_unmodified_and_can_reset(tmp_path: Path):
    src = movie(tmp_path)
    pipe = setup()
    result = run_pipeline(pipe, src, tmp_path / "out", max_frames=16)
    assert result.summary["fallback_reason"] == "no_complete_tracks"
    assert result.summary["mode"] == "original"
    assert video_info(result.video_path).total_frames == 16
    np.testing.assert_allclose(read_frame(result.video_path), read_frame(src), atol=4)
    pipe.start(VideoInfo(320, 180, 10, 88))
    assert not pipe.table()


def test_source_index_uses_observed_timestamps_independent_of_replay_clock(tmp_path):
    pipe = setup()
    pipe.start(VideoInfo(320, 180, 10, 48))
    for i in range(48):
        frame = np.zeros((180, 320, 3), np.uint8)
        if i < 32:
            x = 7 + 9 * i
            frame[65:89, x:x+27] = [0, 0, 255]
        pipe.observe(frame, i, i / 10 + (0.025 if i > 15 else 0))
    assert len(list(pipe.render(tmp_path / "unused.mp4"))) < 48
    index = pipe.finish(tmp_path, "observed")["frame index"]
    with index.open(newline="") as f:
        row = next(r for r in csv.DictReader(f) if r["source_frame"] == "20")
    assert float(row["source_s"]) == 2.025
    assert float(row["replay_s"]) == int(row["replay_frame"]) / 10


@pytest.mark.parametrize("limit,reason", [
    ({"synopsis.cache_mib": 1}, "cache_limit"),
    ({"synopsis.frame_limit": 12}, "frame_limit"),
    ({"synopsis.detection_limit": 5}, "detection_limit"),
])
def test_bounds_fall_back_without_returning_partial_tracks(tmp_path, limit, reason):
    result = run_pipeline(setup(**limit), movie(tmp_path), tmp_path / "out")
    assert result.summary["fallback_reason"] == reason
    assert not result.table
    assert result.summary["replay_frames"] == 88


def test_if_longer_return_original_even_when_routes_are_complete(tmp_path):
    """An artificial traffic bottleneck cannot fit multiple long tracks in the source."""
    src = movie(tmp_path)
    pipe = setup(**{"synopsis.gap_px": 400})
    # Build two full-length, simultaneous candidate tracks, both through the same gate.
    pipe.start(video_info(src))
    for index in range(32):
        x = 7 + 9 * index
        red = np.zeros((180, 320, 3), np.uint8)
        red[65:89, x:x + 27] = [0, 0, 255]
        pipe.observe(red, index, index / 10)
    original = next(iter(pipe.crops))
    copy_key = original + 1
    n = len(pipe.crops[original])
    for crop in pipe.crops[original]:
        pipe.counter.update(crop.source, [copy_key], [2], [[crop.left + 13, 120]])
        pipe.crops[copy_key].append(logic.Patch(crop.source, crop.left, 120,
                                               crop.image, crop.mask))
    frames = list(pipe.render(src))
    assert pipe.summary()["fallback_reason"] == "no_time_saved"
    assert pipe.summary()["candidate_frames"] == 2 * n
    assert len(frames) == 32
    assert all(r["offset_frames"] == "" for r in pipe.table())
    np.testing.assert_array_equal(frames[10], read_frame(src, 10))


def test_app_selects_original_source_on_the_server(tmp_path, monkeypatch):
    app = load_project_module("video-synopsis", "app")
    video = str(movie(tmp_path))
    app.build_demo()
    cfg = setup().config
    gates = app.gates_to_yaml(cfg.gates)
    assert app.preview(video, gates).shape == (180, 320, 3)
    monkeypatch.setattr(app, "detector", ColourSegmenter)

    def upload(pipe, source, *, max_seconds, progress):
        return run_pipeline(pipe, Path(source), tmp_path / "app", max_seconds=max_seconds)

    monkeypatch.setattr(app, "run_upload", upload)
    result = app.analyse(video, gates, 10, 6, progress=lambda *a, **kw: None)
    state = result[4]
    assert "Composite" in result[1] and len(state["rows"]) == 2
    assert "2 complete and 0 incomplete" in result[1]
    assert "Only complete tracks appear" in result[1]
    assert app.original_window(None, state) is None
    clip = app.original_window(str(state["rows"][0]["vehicle"]), state)
    assert Path(clip).is_file()
    with pytest.raises(app.gr.Error):
        app.original_window("../not-an-id", state)


# Development cases. Fixtures are geometric shapes with known trajectories and colours.
def segment(first, x, step, colour, count=12):
    return [logic.Patch(first + i, x + step*i, 160,
                        np.full((30, 50, 3), colour, np.uint8), np.ones((30, 50), np.uint8))
            for i in range(count)]


def test_join_uses_motion_and_visible_appearance():
    a = segment(0, 20, 4, 70)
    assert logic.check_link(a, segment(20, 100, 4, 86), 30)["reason"] == ""
    assert logic.check_link(a, segment(20, 100, -4, 70), 30)["reason"] == "opposite_motion"
    assert logic.check_link(a, segment(20, 100, 4, 205), 30)["reason"] == "colour_change"
    assert logic.check_link(a, a, 30)["reason"] == "simultaneous_tracks"
    assert logic.check_link(a, a[:2], 30)["reason"] == "few_observations"


def test_partial_warning_leaves_measured_silhouette_alone():
    mask = np.ones((20, 40), np.uint8)
    near = np.array([[0, 0, 40, 20], [30, 0, 60, 25]])
    assert logic.partial_reason(mask, 0, 0, near, 0) == "foreground_box"
    assert logic.partial_reason(mask, 0, 0, near[:1], 0) == ""
    mask[4:16, :20] = 0
    snapshot = mask.copy()
    assert logic.partial_reason(mask, 0, 0, near[:1], 0) == "mask_gap"
    np.testing.assert_array_equal(snapshot, mask)


def test_cancel_a_bad_join_and_recount_with_the_unmerged_ids():
    pipe = setup()
    pipe.start(VideoInfo(320, 180, 10, 40))
    # One upstream identity ends in the junction. A different, much lighter car
    # appears right on the predicted path and leaves by the east gate.
    for i in range(30):
        x = 10 + 10*i
        key = 7 if i < 15 else 12
        obs = (i, [key], np.array([2]), np.array([[x, 110]]))
        pipe.counter.update(*obs)
        pipe.observations.append(obs)
        pipe.crops[key].extend(segment(i, x, 0, 20 if key == 7 else 220, count=1))
        pipe.times.append(i / 10)
        pipe.frames += 1
    assert pipe.counter.links == [(7, 12)]
    pipe._arrange()
    assert [row["tracker_ids"] for row in pipe.table()] == ["7", "12"]
    assert all(row["status"] != "complete" for row in pipe.table())
    assert pipe.plan.reason == "no_complete_tracks"
    assert pipe.summary()["rejected_links"] == 1
    msg = p.coverage_message(pipe.summary())
    assert "0 complete and 2 incomplete" in msg
    assert "Rejected 1 of 1" in msg
    assert "Only complete tracks" not in msg


def test_tags_fit_dense_scene_and_do_not_cover_masks():
    bg = np.zeros((720, 1280, 3), dtype=np.uint8)
    items = [(i, segment(i, 450 + 62*i, 0, 97)[0]) for i in range(6)]
    layout = p.LayoutStats()
    image = p.compose(bg, items, 0, 5, 20, 20, [i/20 for i in range(20)], layout)
    assert layout.placed == len(items)
    assert layout.on_vehicle == layout.on_tag == layout.omitted == 0
    # Every interior vehicle pixel is unchanged, even directly under leader lines.
    for _, crop in items:
        assert np.all(image[crop.top+3:crop.bottom-3, crop.left+3:crop.right-3] == 97)


def test_reject_first_join_and_preserve_the_next_in_a_chain():
    pipe = setup()
    pipe.start(VideoInfo(320, 180, 10, 30))
    for i in range(30):
        key = [7, 12, 13][i//10]
        x = 10 * (i + 1)
        obs = (i, [key], np.array([2]), np.array([[x, 80]]))
        pipe.counter.update(*obs)
        pipe.observations.append(obs)
        pipe.crops[key].extend(segment(i, x, 0, 20 if key == 7 else 220, count=1))
        pipe.times.append(i/10)
        pipe.frames += 1
    pipe._arrange()
    assert [r["reason"] for r in pipe.links] == ["colour_change", ""]
    assert [(r["tracker_ids"], r["visible_frames"]) for r in pipe.table()] == [
        ("7", 10), ("12+13", 20)]
    assert pipe.plan.reason == "no_complete_tracks"


def test_renderer_keeps_a_hole_in_a_partial_vehicle():
    frame = np.full((360, 640, 3), 30, np.uint8)
    visible = segment(0, 320, 0, 245)[0]
    visible.mask[5:25, :25] = 0
    region = logic.Patch(0, 320, 160, visible.image, visible.mask, "mask_gap")
    stats = p.LayoutStats()
    composed = p.compose(frame, [(7, region)], 0, 1, 2, 1, [0], stats)
    assert stats.placed == 1
    assert np.all(composed[170:180, 325:340] == 30)
    assert np.all(composed[170:180, 350:365] == 245)


def test_no_space_means_omit_label_and_record_it_instead_of_covering_vehicle():
    frame = np.full((120, 160, 3), 125, np.uint8)
    full = logic.Patch(0, 0, 0, frame, np.ones(frame.shape[:2], np.uint8))
    stats = p.LayoutStats()
    p.compose(frame, [(7, full)], 0, 1, 2, 1, [0], stats)
    assert stats.placed == 0 and stats.omitted == 1
    assert stats.mask_pixels == stats.on_vehicle == stats.on_tag == 0


# Evaluation after fixing the checks above. New random profiles, no changes to
# detector, gate or link settings. These are unit probes, not clips of real traffic.
def test_consistency_on_random_fragments_and_coloured_lookalikes():
    rng = np.random.default_rng(971044)
    for j in range(120):
        col = int(rng.integers(20, 110))
        step = int(rng.integers(2, 6))
        a = segment(0, 12, step, col)
        b = segment(16, 12 + step*16, -step if j % 3 == 1 else step,
                    col+100 if j % 3 == 2 else col+int(rng.integers(-15, 15)))
        assert bool(logic.check_link(a, b, 24)["reason"]) == bool(j % 3)
    # Identical colour and motion can still leave two different cars indistinguishable.
    assert not logic.check_link(segment(0, 10, 4, 80), segment(15, 70, 4, 80), 30)["reason"]
