"""click-to-track without weights: prompt parsing and units, clicks in the app, mask
measurements, lost intervals and suspect flags, the config, the model guard, and an end-to-end
run with a fake video model on a synthetic video."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest
from conftest import PROJECTS_DIR, load_project_module

from core.config import ModelConfig, load_config
from core.runner import run_pipeline
from core.video import VideoWriter

logic = load_project_module("click-to-track", "logic")
project = load_project_module("click-to-track", "pipeline")
sam2_video = load_project_module("click-to-track", "sam2_video")


# --- parsing and units ----------------------------------------------------------------------


def test_parse_box_point_and_correction():
    assert logic.parse_box("0.5, 0.2, 0.3, 0.4") == (0.3, 0.2, 0.5, 0.4)
    assert logic.parse_point("2:0.25,0.5") == (2, (0.25, 0.5))
    assert logic.parse_correction("150:1:0.6,0.5,0.4,0.3") == (150, 1, (0.4, 0.3, 0.6, 0.5))
    for bad in ("0.1,0.2,0.3", "a,b,c,d", ""):
        with pytest.raises(ValueError, match="four numbers"):
            logic.parse_box(bad)
    for bad in ("0.2,0.3", "x:0.2,0.3", "1:0.2"):
        with pytest.raises(ValueError, match="OBJECT:x,y"):
            logic.parse_point(bad)
    with pytest.raises(ValueError, match="numbered from 1"):
        logic.parse_point("0:0.2,0.3")
    with pytest.raises(ValueError, match="FRAME:OBJECT"):
        logic.parse_correction("150:0.4,0.3,0.6,0.5")


def test_check_box_and_point_units():
    assert logic.check_box([0.4, 0.4, 0.2, 0.1], "relative") == (0.2, 0.1, 0.4, 0.4)
    assert logic.check_box([10, 20, 300, 400], "pixel") == (10, 20, 300, 400)
    with pytest.raises(ValueError, match="within 0-1"):
        logic.check_box([10, 20, 300, 400], "relative")
    with pytest.raises(ValueError, match="no area"):
        logic.check_box([0.2, 0.2, 0.2, 0.5], "relative")
    with pytest.raises(ValueError, match="within 0-1"):
        logic.check_point([1.2, 0.5], "relative")
    assert logic.check_point([640, 360], "pixel") == (640.0, 360.0)


def test_relative_prompts_scale_like_core_lines_and_back():
    assert logic.box_to_pixels((0.0, 0.5, 1.0, 1.0), "relative", 1281, 721) == (
        0.0, 360.0, 1280.0, 720.0)
    assert logic.box_to_pixels((10, 20, 30, 40), "pixel", 100, 100) == (10, 20, 30, 40)
    assert logic.pixels_to_relative((640, 360), 1281, 721) == (0.5, 0.5)
    assert logic.pixels_to_relative((-5, 2000), 101, 101) == (0.0, 1.0)
    spec = logic.ObjectSpec(box=(0.0, 0.0, 0.5, 0.5), include=[(0.25, 0.25)], exclude=[(1, 1)])
    prompt = spec.to_pixels("relative", 101, 201)
    assert prompt.box == (0.0, 0.0, 50.0, 100.0)
    assert prompt.points == ((25.0, 50.0), (100.0, 200.0))
    assert prompt.labels == (logic.INCLUDE, logic.EXCLUDE)


def test_build_objects_numbers_boxes_first_then_clicks():
    objects = logic.build_objects([(0, 0, 0.1, 0.1), (0.5, 0.5, 0.6, 0.6)],
                                  [(2, [(0.55, 0.55)], [(0.7, 0.7)]), (3, [(0.9, 0.9)], [])])
    assert len(objects) == 3
    assert objects[1].box == (0.5, 0.5, 0.6, 0.6) and objects[1].include == [(0.55, 0.55)]
    assert objects[1].exclude == [(0.7, 0.7)]
    assert objects[2].box is None and objects[2].include == [(0.9, 0.9)]
    with pytest.raises(ValueError, match="Object 2 has no box"):
        logic.build_objects([(0, 0, 0.1, 0.1)], [(3, [(0.5, 0.5)], [])])  # a gap at 2
    with pytest.raises(ValueError, match="Object 1 has no box"):
        logic.build_objects([], [(1, [], [(0.5, 0.5)])])  # exclude points only
    with pytest.raises(ValueError, match="at least one object"):
        logic.build_objects([], [])


def test_pixel_prompt_needs_a_box_or_an_include_point():
    logic.PixelPrompt(points=((1, 2),), labels=(logic.INCLUDE,))
    with pytest.raises(ValueError, match="box or at least one include"):
        logic.PixelPrompt(points=((1, 2),), labels=(logic.EXCLUDE,))
    with pytest.raises(ValueError, match="one label per point"):
        logic.PixelPrompt(box=(0, 0, 5, 5), points=((1, 2),), labels=())


# --- what a mask says -----------------------------------------------------------------------


def test_mask_stats_area_centroid_box():
    mask = np.zeros((50, 80), dtype=bool)
    mask[10:20, 30:50] = True
    stats = logic.mask_stats(mask)
    assert stats.area == 200
    assert (stats.cx, stats.cy) == (39.5, 14.5)
    assert stats.box == (30, 10, 49, 19)
    assert stats.diagonal == pytest.approx(np.hypot(20, 10))
    assert logic.mask_stats(np.zeros((5, 5), dtype=bool)) is None


def square(cx: float, cy: float, half: float = 10.0) -> logic.MaskStats:
    side = int(2 * half)
    return logic.MaskStats(area=side * side, cx=cx, cy=cy,
                           box=(int(cx - half), int(cy - half), int(cx + half) - 1,
                                int(cy + half) - 1))


def test_lost_intervals_open_close_and_until_end():
    log = logic.ObjectLog(1)
    for index in range(5):
        log.update(index, square(50, 50))
    for index in range(5, 9):
        assert log.update(index, None) == []
        assert log.is_lost and log.lost_since == 5
    log.update(9, square(52, 50))
    assert not log.is_lost
    assert [(i.start, i.end, i.frames, i.until_end) for i in log.lost] == [(5, 8, 4, False)]
    log.update(10, None)
    log.update(11, None)
    log.close()
    assert [(i.start, i.end, i.until_end) for i in log.lost] == [(5, 8, False), (10, 11, True)]
    log.close()  # closing twice adds nothing
    assert len(log.lost) == 2
    assert log.visible_frames == 6 and log.frames == 12


def test_lost_interval_ends_at_the_last_frame_seen_with_gaps():
    """On a live source frame indices jump: a lost stretch ends at the last missing frame."""
    log = logic.ObjectLog(3)
    log.update(0, square(10, 10))
    log.update(4, None)
    log.update(9, None)
    log.update(15, square(11, 10))
    assert [(i.object, i.start, i.end) for i in log.lost] == [(3, 4, 9)]


def test_jump_and_area_flags():
    log = logic.ObjectLog(1, logic.SuspectRules(jump=0.25, area=2.0))
    for index in range(5):
        assert log.update(index, square(100 + index, 100)) == []  # 1 px per frame: fine
    diagonal = np.hypot(20, 20)
    flags = log.update(5, square(104 + 0.3 * diagonal, 100))
    assert [f.reason for f in flags] == ["jump"]
    assert flags[0].value == pytest.approx(0.3, abs=0.02)
    flags = log.update(6, square(log.trail[-1][1], 100, half=15))  # area 400 -> 900
    assert [f.reason for f in flags] == ["area"] and flags[0].value == 2.25
    assert "grew" in flags[0].detail
    assert [f.frame for f in log.suspects] == [5, 6]


def test_small_masks_skip_jump_and_area_rules():
    log = logic.ObjectLog(1, logic.SuspectRules(min_area=100))
    log.update(0, square(10, 10, half=2))   # 16 px
    assert log.update(1, square(40, 10, half=4)) == []  # far and 4x larger, but tiny


def test_reappear_far_is_flagged_near_is_not():
    rules = logic.SuspectRules(reappear=0.5)
    near, far = logic.ObjectLog(1, rules), logic.ObjectLog(2, rules)
    for log in (near, far):
        for index in range(5):
            log.update(index, square(100, 100))
        log.update(5, None)
    assert near.update(6, square(105, 100)) == []
    flags = far.update(6, square(100 + np.hypot(20, 20), 100))
    assert [f.reason for f in flags] == ["reappear"] and flags[0].value == pytest.approx(1.0)
    assert "frame 4" in flags[0].detail


def test_trail_segments_break_where_lost_and_age_out():
    log = logic.ObjectLog(1)
    for index in range(3):
        log.update(index, square(10 + index, 10))
    log.update(3, None)
    for index in range(4, 6):
        log.update(index, square(20 + index, 10))
    assert log.trail_segments(5, max_age=10) == [[(10, 10), (11, 10), (12, 10)],
                                                 [(24, 10), (25, 10)]]
    assert log.trail_segments(5, max_age=1) == [[(24, 10), (25, 10)]]


# --- clicks in the app ----------------------------------------------------------------------


def test_click_prompts_boxes_points_new_object_and_undo():
    clicks = logic.ClickPrompts()
    clicks.click(10, 10, "box")
    assert clicks.pending == (10, 10)
    clicks.click(12, 50, "box")  # too thin: becomes the new first corner
    assert clicks.pending == (12, 50) and clicks.current.box is None
    clicks.click(60, 10, "box")
    assert clicks.current.box == (12, 10, 60, 50) and clicks.pending is None
    clicks.click(30, 30, "exclude")
    clicks.new_object()
    clicks.new_object()  # still empty: no third object
    clicks.click(100, 100, "include")
    assert len(clicks.objects) == 2
    prompts = clicks.prompts()
    assert prompts[0].box == (12, 10, 60, 50) and prompts[0].labels == (logic.EXCLUDE,)
    assert prompts[1].box is None and prompts[1].points == ((100.0, 100.0),)
    clicks.undo()  # the include point
    clicks.undo()  # the second object
    assert len(clicks.objects) == 1
    clicks.undo()  # the exclude point
    clicks.undo()  # the box
    assert clicks.current.empty
    clicks.click(5, 5, "box")
    clicks.undo()  # a pending corner goes first
    assert clicks.pending is None
    with pytest.raises(ValueError, match="click mode"):
        clicks.click(1, 1, "lasso")


def test_click_prompts_number_boxed_objects_first_and_refuse_exclude_only():
    clicks = logic.ClickPrompts()
    clicks.click(50, 50, "include")
    clicks.new_object()
    clicks.click(0, 0, "box")
    clicks.click(20, 20, "box")
    numbered = clicks.numbered()
    assert [(n, item.box is not None) for n, item in numbered] == [(1, True), (2, False)]
    clicks.new_object()
    clicks.click(70, 70, "exclude")
    with pytest.raises(ValueError, match="Object 3 has only exclude points"):
        clicks.prompts()
    clicks.clear()
    assert clicks.prompts() == []


def test_command_flags_round_trip_through_the_parsers():
    prompts = [logic.PixelPrompt(box=(0, 0, 100, 50), points=((50, 25),), labels=(0,)),
               logic.PixelPrompt(points=((200, 100),), labels=(1,))]
    corrections = [logic.ClickedCorrection(30, 2, (150, 50, 250, 150))]
    flags = logic.command_flags(prompts, corrections, 201, 101)
    assert flags == ("--box 0,0,0.5,0.5 --exclude 1:0.25,0.25 --include 2:1,1 "
                     "--correct 30:2:0.75,0.5,1,1")
    parts = flags.split()
    assert logic.parse_box(parts[1]) == (0, 0, 0.5, 0.5)
    assert logic.parse_point(parts[3]) == (1, (0.25, 0.25))
    assert logic.parse_correction(parts[7]) == (30, 2, (0.75, 0.5, 1, 1))
    with pytest.raises(ValueError, match="box must come before"):
        logic.command_flags(prompts[::-1], [], 201, 101)


# --- config and model guard -----------------------------------------------------------------


def test_default_config_loads_with_two_boxed_objects():
    config = load_config(PROJECTS_DIR / "click-to-track" / "config.yaml",
                         project.ClickToTrackConfig)
    assert config.model.backend == "sam2-video" and config.model.weights == "sam2.1_t.pt"
    assert config.model.imgsz == 512
    specs = config.objects.specs()
    assert len(specs) == 2 and all(spec.box is not None for spec in specs)
    assert config.objects.names == ["fish 1", "fish 2"]
    assert config.corrections == []


def write_config(tmp_path, text: str):
    path = tmp_path / "config.yaml"
    path.write_text("source: video.mp4\noutput_dir: out\n" + text, encoding="utf-8")
    return path


def test_config_fills_sam_defaults_and_checks_corrections(tmp_path):
    path = write_config(tmp_path, (
        "model: {imgsz: 1024}\nobjects:\n  boxes: [[0.1, 0.1, 0.2, 0.2]]\n"
        "corrections:\n  - {frame: 5, object: 1, box: [0.3, 0.3, 0.2, 0.2]}\n"))
    config = load_config(path, project.ClickToTrackConfig)
    assert (config.model.backend, config.model.weights, config.model.imgsz) == (
        "sam2-video", "sam2.1_t.pt", 1024)
    assert config.corrections[0].box == (0.2, 0.2, 0.3, 0.3)
    without_model = load_config(write_config(tmp_path, "objects:\n  boxes: [[0, 0, 0.2, 0.2]]\n"),
                                project.ClickToTrackConfig)
    assert without_model.model.backend == "sam2-video"
    bad = write_config(tmp_path, "objects:\n  boxes: [[0.1, 0.1, 0.2, 0.2]]\ncorrections:\n"
                                 "  - {frame: 5, object: 2, box: [0.3, 0.3, 0.2, 0.2]}\n")
    with pytest.raises(ValueError, match="there are 1 objects"):
        load_config(bad, project.ClickToTrackConfig)
    names = write_config(tmp_path, "objects:\n  boxes: [[0.1, 0.1, 0.2, 0.2]]\n  names: [a, b]\n")
    with pytest.raises(ValueError, match="2 names for 1 objects"):
        load_config(names, project.ClickToTrackConfig)
    nothing = write_config(tmp_path, "objects: {}\n")
    with pytest.raises(ValueError, match="at least one object"):
        load_config(nothing, project.ClickToTrackConfig)


def test_model_guard_refuses_what_sam2_does_not_use():
    good = ModelConfig(backend="sam2-video", weights="sam2.1_t.pt", imgsz=512)
    sam2_video.check_model_config(good)
    for update, message in (({"backend": "yolo-seg"}, "sam2-video"),
                            ({"weights": "yolo26n-seg.pt"}, "not a SAM 2 checkpoint"),
                            ({"imgsz": 600}, "multiple of 64"),
                            ({"classes": ["fish"]}, "do not apply")):
        with pytest.raises(ValueError, match=message):
            sam2_video.check_model_config(good.model_copy(update=update))


# --- end to end with a fake model -----------------------------------------------------------


class FakeVideoModel:
    """Knows where two squares are on each frame and returns their masks, SAM-style."""

    device = "cpu"

    def __init__(self, positions):
        self.positions = positions  # frame -> [(cx, cy) or None per object]
        self.calls: list[tuple[int, list]] = []

    def start(self, objects, num_frames):
        self.objects = objects
        self.num_frames = num_frames
        self.count = 0

    def step(self, frame, corrections=()):
        self.calls.append((self.count, list(corrections)))
        height, width = frame.shape[:2]
        masks = np.zeros((len(self.objects), height, width), dtype=bool)
        for k, position in enumerate(self.positions(self.count)):
            if position is not None:
                x, y = position
                masks[k, y - 8:y + 8, x - 8:x + 8] = True
        self.count += 1
        return masks


def positions(frame: int):
    """Object 1 walks right and is hidden on frames 10-14; object 2 jumps on frame 20."""
    first = None if 10 <= frame <= 14 else (20 + 2 * frame, 30)
    second = (40, 90) if frame < 20 else (110, 90)
    return [first, second]


def test_end_to_end_with_a_fake_model(tmp_path):
    video = tmp_path / "video.mp4"
    with VideoWriter(video, fps=10) as writer:
        for _ in range(30):
            writer.write(np.full((120, 160, 3), 90, dtype=np.uint8))
    config_path = write_config(tmp_path, (
        "objects:\n  units: pixel\n  names: [walker]\n  boxes: [[12, 22, 28, 38]]\n"
        "  clicks: [{object: 2, include: [[40, 90]], exclude: [[60, 90]]}]\n"
        "corrections:\n  - {frame: 25, object: 2, box: [102, 82, 118, 98]}\n"
        "suspects: {reappear: 0.5, jump: 0.25}\n"))
    config = load_config(config_path, project.ClickToTrackConfig)
    model = FakeVideoModel(positions)
    pipeline = project.ClickToTrackPipeline(config, model=model)
    result = run_pipeline(pipeline, video, tmp_path / "out")

    assert model.num_frames == 30
    assert model.objects[0].box == (12, 22, 28, 38)
    assert model.objects[1].points == ((40, 90), (60, 90)) and model.objects[1].labels == (1, 0)
    corrected = [(index, items) for index, items in model.calls if items]
    assert len(corrected) == 1 and corrected[0][0] == 25
    assert corrected[0][1][0][0] == 1  # object 2 is index 1
    assert corrected[0][1][0][1].box == (102, 82, 118, 98)

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["lost_intervals"] == [{"object": 1, "start_frame": 10, "end_frame": 14,
                                          "start_s": 1.0, "end_s": 1.5, "frames": 5,
                                          "until_end": False}]
    reasons = {(s["frame"], s["object"], s["reason"]) for s in summary["suspect_frames"]}
    assert (15, 1, "reappear") in reasons  # back 12 px from where it was hidden
    assert (20, 2, "jump") in reasons
    assert summary["objects"][0]["name"] == "walker" and summary["objects"][1]["name"] == "object 2"
    assert summary["corrections"]["applied"][0]["applied_on_frame"] == 25
    assert summary["corrections"]["not_reached"] == []

    rows = list(csv.DictReader((tmp_path / "out" / "video_frames.csv").open(encoding="utf-8")))
    assert len(rows) == 60
    hidden = [row for row in rows if row["object"] == "1" and row["visible"] == "0"]
    assert [int(row["frame"]) for row in hidden] == list(range(10, 15))
    assert rows[0]["area_px"] == "256" and float(rows[0]["cx"]) == pytest.approx(19.5)
    table = {row["object"]: row for row in result.table}
    assert table[1]["visible"] == "25/30" and table[1]["lost_intervals"] == 1
    for name in ("masks", "prompts", "frames", "suspects"):
        assert result.extras[name].is_file()


def test_prompts_and_corrections_from_the_app_replace_the_config(tmp_path):
    video = tmp_path / "video.mp4"
    with VideoWriter(video, fps=10) as writer:
        for _ in range(4):
            writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    config = load_config(write_config(tmp_path, "objects:\n  boxes: [[0, 0, 0.5, 0.5]]\n"
                                                "display: {mask_video: false}\n"),
                         project.ClickToTrackConfig)
    model = FakeVideoModel(lambda frame: [(20, 30), None])
    prompts = [logic.PixelPrompt(box=(10, 20, 30, 40)),
               logic.PixelPrompt(points=((80, 80),), labels=(1,))]
    corrections = [logic.ClickedCorrection(9, 2, (70, 70, 90, 90))]
    pipeline = project.ClickToTrackPipeline(config, model=model, prompts=prompts,
                                            corrections=corrections)
    result = run_pipeline(pipeline, video, tmp_path / "out")
    assert len(model.objects) == 2
    assert result.summary["lost_intervals"][0]["until_end"] is True
    assert result.summary["corrections"]["not_reached"] == [{"frame": 9, "object": 2}]
    assert "masks" not in result.extras
    wrong = [logic.ClickedCorrection(2, 3, (0, 0, 5, 5))]
    bad = project.ClickToTrackPipeline(config, model=model, prompts=prompts, corrections=wrong)
    with pytest.raises(ValueError, match="names object 3"):
        run_pipeline(bad, video, tmp_path / "bad")
