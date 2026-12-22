"""Synthetic page decisions and file outputs without weights or external data."""

import cv2
import numpy as np
import pytest
from conftest import load_project_module

logic = load_project_module("document-capture")
CORNERS = np.float32([[270, 60], [689, 60], [689, 653], [270, 653]])


def reading(score=1.0, shift=0, state="clear"):
    return logic.Observation(CORNERS + [shift, 0], 4.5, score, state)


def scene():
    frame = np.full((720, 960, 3), 45, np.uint8)
    cv2.rectangle(frame, (270, 60), (689, 653), (220, 220, 220), -1)
    for y in range(119, 620, 30):
        cv2.putText(frame, "VisionForge  284", (315, y), 0, 1, (12, 12, 12), 2, cv2.LINE_AA)
    return frame


@pytest.mark.parametrize("n", [0, 1, 2])
def test_short_sequence_requests_retake(n):
    result = logic.decide([reading()] * n)
    assert result.status == "retake"
    assert result.chosen is None


def test_selects_strongest_stable_frame_and_earlier_tie():
    result = logic.decide([reading(s) for s in (99, 1, 8, 8, 10, 99)])
    assert result.chosen == 4
    assert result.states[0] == result.states[-1] == "unconfirmed"
    assert logic.decide([reading()] * 6).chosen == 1


@pytest.mark.parametrize("state", ["soft", "clipped", "low_detail"])
def test_neighbours_confirm_outline_only(state):
    weak = reading(20, state=state)
    assert logic.decide([weak, reading(), weak]).chosen == 1
    assert logic.decide([reading(), weak, reading()]).chosen is None


def test_dropout_and_motion_limit():
    blank = logic.Observation(None)
    assert logic.decide([reading(), reading(), blank, reading()]).status == "retake"
    assert logic.decide([reading(), reading(shift=55), reading()]).states[1] == "unstable"
    assert logic.decide([reading(), reading(shift=54), reading()]).chosen == 1


def test_both_sides_of_page_are_preserved():
    quad = logic.order_corners(CORNERS[[2, 1, 3, 0]])
    np.testing.assert_array_equal(quad, CORNERS)
    detected = logic.observe(scene())
    assert detected.quality == "clear"
    assert np.linalg.norm(detected.quad - CORNERS, axis=1).max() < 5
    scan = logic.rectify(scene(), detected.quad)
    assert scan.shape == (594, 420, 3)
    assert scan[35:75].min() < 50 and scan[-90:-35].min() < 50


def test_no_page_when_flat_cut_or_sideways():
    blank = np.full_like(scene(), 128)
    for frame in (
        blank,
        blank[:20, :20],
        scene()[:, 480:],
        cv2.rotate(scene(), cv2.ROTATE_90_CLOCKWISE),
    ):
        assert logic.observe(frame).quad is None


def test_clipping_and_smear_are_rejected():
    glare = scene()
    cv2.circle(glare, (480, 210), 65, (255, 255, 255), -1)
    assert logic.observe(glare).quality == "clipped"
    smeared = cv2.blur(scene(), (31, 1))
    assert logic.decide([logic.observe(smeared)] * 3).status == "retake"


def test_recordings_only(tmp_path):
    mod = load_project_module("document-capture", "pipeline")
    with pytest.raises(ValueError, match="recorded video"):
        mod.DocumentConfig(source="0", output_dir=tmp_path)


def test_pipeline_outputs_and_reset(tmp_path):
    import csv

    from core.runner import run_pipeline
    from core.video import VideoWriter, read_frame, video_info

    mod = load_project_module("document-capture", "pipeline")
    video = tmp_path / "input.mp4"
    with VideoWriter(video, fps=20, crf=16) as writer:
        for level in (80, 76, 72, 74, 78):
            frame = scene()
            frame[:, :120] = level
            writer.write(frame)
    cfg = mod.DocumentConfig(source=video, output_dir=tmp_path)
    pipe = mod.DocumentCapturePipeline(cfg)
    result = run_pipeline(pipe, video, tmp_path)
    chosen = result.summary["frame"]
    assert result.summary["status"] == "captured"
    assert 1 <= chosen <= 3
    assert result.summary["time_s"] == pytest.approx(chosen / 20)
    assert video_info(result.video_path).total_frames == 5
    with result.extras["frames"].open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert [i for i, row in enumerate(rows) if row["chosen"] == "True"] == [chosen]
    assert rows[chosen]["state"] == "candidate"
    saved = cv2.imread(str(result.extras["result"]))
    source = read_frame(video, chosen)
    expected = logic.rectify(source, logic.observe(source).quad)
    np.testing.assert_array_equal(saved, expected)
    # A shorter rerun with the same output stem must not leave a previous scan.
    again = run_pipeline(pipe, video, tmp_path, max_frames=2)
    assert again.summary["status"] == "retake"
    assert again.summary["frame"] is None
    assert again.summary["corners_tl_tr_br_bl"] is None
    assert video_info(again.video_path).total_frames == 2
    card = cv2.imread(str(again.extras["result"]))
    assert card.shape == saved.shape and not np.array_equal(saved, card)


def test_evaluation_counts_a_misplaced_corner_and_missing_predictions():
    check = load_project_module("document-capture", "evaluate")
    assert check.metrics(CORNERS, CORNERS)["meets_geometry"]
    assert not check.metrics(None, CORNERS)["meets_geometry"]
    bad = CORNERS.copy()
    bad[2, 1] += 24
    result = check.metrics(bad, CORNERS)
    assert result["max_px"] == 24
    assert not result["meets_geometry"]


def test_each_edge_needs_a_colour_step():
    frame = scene()
    # Extend the outline below the printed sheet onto an illuminated strip of desk.
    frame[655:] = np.linspace(46, 145, 65, dtype=np.uint8)[:, None, None]
    enlarged = CORNERS.copy()
    enlarged[2:, 1] += 45
    assert logic.edge_support(frame, CORNERS) == 1
    assert logic.edge_support(frame, enlarged) < logic.MIN_EDGE_SUPPORT
    wrong = logic.Observation(enlarged, 6.0, 9.0, "clear", 0.15)
    result = logic.decide([wrong] * 3)
    assert result.states[1] == "weak_edge"
    assert result.status == "retake"
    assert logic.decide([wrong] * 3, baseline=True).chosen == 1


def test_local_detail_is_only_a_fallback():
    alternate = logic.Observation(CORNERS, 3.6, 7.0, "soft", 0.95, 4.1)
    result = logic.decide([alternate] * 3)
    assert result.chosen == 1 and result.states[1] == "alternate"
    assert logic.decide([alternate] * 3, baseline=True).chosen is None
    # Prefer a clear whole page even when its area-weighted score is lower.
    assert logic.decide([alternate, alternate, reading(2), alternate]).chosen == 2
    assert logic.decide([alternate, reading(2), alternate, alternate]).chosen == 1


@pytest.mark.parametrize("sharpness,edge,local", [(3.3, 1, 9), (3.8, 0.75, 9), (3.8, 1, 3.8)])
def test_local_detail_cannot_rescue_a_bad_outline_or_blur(sharpness, edge, local):
    item = logic.Observation(CORNERS, sharpness, 5.0, "soft", edge, local)
    assert logic.decide([item] * 3).chosen is None


def test_blank_or_isolated_detail_does_not_count():
    lap = np.zeros((60, 60), np.float32)
    lap[:10:2, :10] = 130
    assert logic.local_detail(lap, lap / 3) is None
    lap[::2] = 130
    assert logic.local_detail(lap, lap / 3) == pytest.approx(9, abs=0.01)
