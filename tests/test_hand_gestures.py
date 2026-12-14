"""Hand gestures: model-free tests on synthetic landmarks (geometry around the three networks,
finger counting, tracking, smoothing, commands, timeline), plus one end-to-end run of the real
pipeline with fake ONNX sessions on a synthetic video (no network weights are loaded)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import REPO_ROOT, load_project_module

from core.config import load_config
from core.runner import run_pipeline
from core.video import VideoWriter

logic = load_project_module("hand-gestures", "logic")

FPS = 25.0
GESTURE = {name: i for i, name in enumerate(logic.GESTURES)}


# ---------------------------------------------------------------- synthetic hands

MCP = {"index": (-25.0, -90.0), "middle": (-5.0, -95.0), "ring": (15.0, -90.0),
       "pinky": (32.0, -80.0)}


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def synthetic_hand(extended=("thumb", "index", "middle", "ring", "pinky"), *, angle_deg=0.0,
                   scale=1.0, centre=(300.0, 300.0)) -> np.ndarray:
    """21 landmarks (x, y, z=0) of an upright right hand seen from the palm, fingers up
    (towards -y), with the named fingers stretched out and the others curled; then turned by
    ``angle_deg`` (clockwise on screen), scaled and moved to ``centre``."""
    points = np.zeros((21, 3))
    for name, (mcp, pip, dip, tip) in logic.FINGERS.items():
        base = np.array(MCP[name])
        up = _unit(base)                                  # away from the wrist
        points[mcp, :2] = base
        if name in extended:
            points[pip, :2] = base + 30 * up
            points[dip, :2] = base + 55 * up
            points[tip, :2] = base + 75 * up
        else:                                             # curled back towards the palm
            points[pip, :2] = base + 25 * up
            points[dip, :2] = base + 12 * up + np.array([4.0, 6.0])
            points[tip, :2] = base - 5 * up + np.array([6.0, 10.0])
    cmc, mcp = np.array([-20.0, -25.0]), np.array([-40.0, -45.0])
    points[logic.THUMB_CMC, :2], points[logic.THUMB_MCP, :2] = cmc, mcp
    if "thumb" in extended:
        direction = _unit(mcp - cmc)
        points[logic.THUMB_IP, :2] = mcp + 25 * direction
        points[logic.THUMB_TIP, :2] = mcp + 47 * direction
    else:                                                 # folded over the index finger
        points[logic.THUMB_IP, :2] = mcp + np.array([5.0, -25.0])
        points[logic.THUMB_TIP, :2] = points[6, :2] + np.array([4.0, 6.0])
    theta = math.radians(angle_deg)
    rotation = np.array([[math.cos(theta), -math.sin(theta)],
                         [math.sin(theta), math.cos(theta)]])
    points[:, :2] = points[:, :2] @ rotation.T * scale + np.asarray(centre)
    return points


def make_hand(gesture="Thumb_Up", confidence=0.9, centre=(300.0, 300.0), scale=1.0,
              handedness=0.9) -> object:
    probs = np.full(len(logic.GESTURES), (1 - confidence) / (len(logic.GESTURES) - 1))
    probs[GESTURE[gesture]] = confidence
    return logic.Hand(synthetic_hand(centre=centre, scale=scale), 0.95, handedness, probs)


# ---------------------------------------------------------------- palm detector geometry


def test_letterbox_of_a_wide_frame_pads_top_and_bottom():
    fit = logic.letterbox(720, 1280, 256)
    assert fit.scale == pytest.approx(0.2)
    assert (fit.width, fit.height, fit.pad_x, fit.pad_y) == (256, 144, 0, 56)


def test_decode_palms_undoes_the_letterbox_and_suppresses_duplicates():
    fit = logic.letterbox(720, 1280, 256)
    coords = np.zeros((4, 18), dtype=np.float32)
    # A palm box 100..120 x 100..120 in network pixels with keypoints at its centre.
    coords[0, :4] = [100, 100, 120, 120]
    coords[0, 4:] = 110
    coords[1] = coords[0] + 1          # the same palm again, a little lower score
    coords[2, :4] = [10, 60, 20, 70]   # a second palm, below the threshold
    scores = np.array([0.95, 0.9, 0.5, 0.0], dtype=np.float32)
    palms = logic.decode_palms(coords, scores, fit, score_threshold=0.75, nms_iou=0.3,
                               offset=(5, 7))
    assert len(palms) == 1
    palm = palms[0]
    assert palm.score == pytest.approx(0.95)
    # x: (100 - 0) / 0.2 + 5 = 505; y: (100 - 56) / 0.2 + 7 = 227
    np.testing.assert_allclose(palm.box, [505, 227, 605, 327], atol=1e-3)
    assert palm.keypoints.shape == (7, 2)


def test_side_tiles_add_two_squares_to_a_wide_frame():
    assert logic.side_tiles(1280, 720) == [(0, 0, 1280, 720), (0, 0, 720, 720),
                                           (560, 0, 1280, 720)]
    assert logic.side_tiles(500, 500) == [(0, 0, 500, 500)]


# ---------------------------------------------------------------- crop regions


def test_palm_roi_of_an_upright_palm_is_shifted_towards_the_fingers_and_enlarged():
    keypoints = np.zeros((7, 2))
    keypoints[0] = (100, 140)        # wrist centre
    keypoints[2] = (100, 60)         # middle-finger base, straight above
    palm = logic.Palm(0.9, np.array([60.0, 60.0, 140.0, 140.0]), keypoints)
    roi = logic.palm_roi(palm)
    centre = roi.mean(axis=0)
    np.testing.assert_allclose(centre, [100, 100 - 0.5 * 80], atol=1e-6)
    assert logic.roi_side(roi) == pytest.approx(2.5 * 80)
    np.testing.assert_allclose(roi[0], [100 - 100, 60 - 100], atol=1e-6)   # top-left corner


def test_vector_rotation_is_zero_for_an_upright_hand_and_follows_a_turn():
    assert logic.vector_rotation((0, 10), (0, 0)) == pytest.approx(0)
    assert logic.vector_rotation((0, 0), (10, 0)) == pytest.approx(math.pi / 2)


@pytest.mark.parametrize("angle", [0.0, 30.0, -75.0, 180.0])
def test_landmark_roi_turns_with_the_hand_and_contains_it(angle):
    hand = synthetic_hand(angle_deg=angle)
    roi = logic.landmark_roi(hand)
    # Its top edge (top-left -> top-right) is turned by the hand's angle (the synthetic hand
    # leans 3 degrees: its middle-finger base is not straight above the wrist).
    upright = synthetic_hand()
    lean = math.degrees(logic.vector_rotation(upright[0, :2], upright[9, :2]))
    edge = roi[2] - roi[0]
    turned = math.degrees(math.atan2(edge[1], edge[0]))
    assert (turned - angle - lean + 180) % 360 - 180 == pytest.approx(0, abs=1e-6)
    # Every landmark lies inside the square.
    to_crop = logic.crop_affine(roi, 224)
    inside = hand[:, :2] @ to_crop[:, :2].T + to_crop[:, 2]
    assert inside.min() > 0 and inside.max() < 223


def test_crop_affine_matches_opencv_and_landmarks_map_back_to_the_frame():
    roi = logic.rotated_square(400.0, 250.0, 180.0, math.radians(25))
    matrix = logic.crop_affine(roi, 224)
    expected = cv2.getAffineTransform(roi[:3].astype(np.float32),
                                      np.array([[0, 0], [0, 223], [223, 0]], np.float32))
    np.testing.assert_allclose(matrix, expected, atol=1e-3)
    frame_points = synthetic_hand(centre=(400.0, 250.0), scale=0.6)
    frame_points[:, 2] = np.linspace(-5, 5, 21)
    crop_points = frame_points.copy()
    crop_points[:, :2] = frame_points[:, :2] @ matrix[:, :2].T + matrix[:, 2]
    crop_points[:, 2] /= 180.0 / 224          # depth as the network gives it, in crop pixels
    back = logic.landmarks_to_frame(crop_points.reshape(1, 63), roi, 224)
    np.testing.assert_allclose(back, frame_points, atol=1e-6)


# ---------------------------------------------------------------- classifier input


def test_hand_features_are_centred_scaled_and_carry_handedness():
    points = synthetic_hand()
    features = logic.hand_features(points, 0.8)
    assert features.shape == (64,) and features.dtype == np.float32
    assert features[-1] == pytest.approx(0.8)
    xyz = features[:63].reshape(21, 3)
    np.testing.assert_allclose(xyz[[0, 1, 5, 9, 13, 17]].mean(0), 0, atol=1e-6)
    assert max(np.ptp(xyz[:, 0]), np.ptp(xyz[:, 1])) == pytest.approx(1, abs=1e-4)
    # Moving and scaling the hand changes nothing.
    moved = synthetic_hand(scale=2.5, centre=(900.0, 100.0))
    np.testing.assert_allclose(logic.hand_features(moved, 0.8), features, atol=1e-5)


def test_mirrored_features_flip_x_and_handedness():
    points = synthetic_hand()
    plain, mirrored = logic.hand_features(points, 0.8), logic.hand_features(points, 0.8, True)
    assert mirrored[-1] == pytest.approx(0.2)
    np.testing.assert_allclose(mirrored[0:63:3], -plain[0:63:3], atol=1e-6)
    np.testing.assert_allclose(mirrored[1:63:3], plain[1:63:3], atol=1e-6)


def test_classifier_gets_depth_in_crop_pixels():
    hand = logic.Hand(synthetic_hand(), 0.9, 0.5, np.zeros(8), depth_scale=2.0)
    hand.landmarks[:, 2] = 4.0
    assert np.all(hand.classifier_landmarks()[:, 2] == 2.0)
    assert np.all(hand.landmarks[:, 2] == 4.0), "the hand's own landmarks are left alone"


# ---------------------------------------------------------------- hands


def test_duplicate_hands_keep_the_most_confident():
    a = logic.Hand(synthetic_hand(), 0.95, 0.5, np.zeros(8))
    shifted = logic.Hand(synthetic_hand(centre=(305.0, 302.0)), 0.97, 0.5, np.zeros(8))
    inner = logic.Hand(synthetic_hand(scale=0.5, centre=(300.0, 280.0)), 0.99, 0.5,
                       np.zeros(8))
    other = logic.Hand(synthetic_hand(centre=(700.0, 300.0)), 0.91, 0.5, np.zeros(8))
    kept = logic.dedupe_hands([a, shifted, other])
    assert kept == [shifted, other]
    # A smaller skeleton lying inside a bigger one is the same hand, though their IoU is low.
    assert logic.box_iou(a.box, inner.box) < 0.5
    assert logic.dedupe_hands([a, inner]) == [inner]


def test_side_follows_the_network_and_swaps_for_a_mirrored_view():
    assert logic.side_of(0.99) == "R" and logic.side_of(0.01) == "L"
    assert logic.side_of(0.99, mirrored=True) == "L" and logic.side_of(0.01, mirrored=True) == "R"


# ---------------------------------------------------------------- finger counting


@pytest.mark.parametrize(("fingers", "expected"), [
    (("thumb", "index", "middle", "ring", "pinky"), 5),   # open palm
    ((), 0),                                              # fist
    (("thumb",), 1),                                      # thumbs up
    (("index", "middle"), 2),                             # victory
    (("index",), 1),                                      # pointing
    (("index", "middle", "ring", "pinky"), 4),            # four, thumb folded
    (("thumb", "index", "pinky"), 3),                     # I love you
])
@pytest.mark.parametrize(("angle", "scale"), [(0.0, 1.0), (90.0, 0.4), (-150.0, 3.0)])
def test_count_fingers_on_synthetic_hands(fingers, expected, angle, scale):
    points = synthetic_hand(fingers, angle_deg=angle, scale=scale)
    assert logic.count_fingers(points) == expected
    states = logic.finger_states(points)
    assert {name for name, out in states.items() if out} == set(fingers)


def test_a_finger_pointing_at_the_camera_counts_only_with_depth():
    points = synthetic_hand(("index",))
    # Foreshorten the index finger: it points at the camera, so it looks short in 2-D but
    # its depth runs away from the palm.
    base = points[5].copy()
    for k, joint in enumerate((6, 7, 8), start=1):
        points[joint, :2] = base[:2] + (points[joint, :2] - base[:2]) * 0.15
        points[joint, 2] = -30.0 * k
    assert logic.count_fingers(points) == 1
    assert logic.count_fingers(points, use_depth=False) == 0


# ---------------------------------------------------------------- thumb rule

FIST_FINGER_BASES = {"index": -30.0, "middle": -5.0, "ring": 20.0, "pinky": 42.0}


def thumb_fist(*, tilt_deg=0.0, scale=1.0, mirror=False, centre=(300.0, 300.0),
               thumb="up", fingers="folded") -> np.ndarray:
    """A right fist seen from the side, knuckles to the right, thumb on top pointing up
    (``thumb="up"``) or folded over the fingers (``"folded"``); ``fingers="open"`` stretches
    the four fingers out to the right, ``"loose"`` half-curls them (a hand holding something).
    Then mirrored (a left hand), turned by ``tilt_deg`` (clockwise), scaled and moved."""
    points = np.zeros((21, 3))
    points[logic.WRIST, :2] = (-70.0, 20.0)
    for name, y in FIST_FINGER_BASES.items():
        mcp, pip, dip, tip = logic.FINGERS[name]
        points[mcp, :2] = (0.0, y)
        if fingers == "open":
            points[pip, :2], points[dip, :2], points[tip, :2] = (30, y), (50, y), (68, y)
        elif fingers == "loose":
            points[pip, :2], points[dip, :2], points[tip, :2] = (30, y), (50, y + 12), (58, y + 30)
        else:
            points[pip, :2], points[dip, :2], points[tip, :2] = (30, y), (30, y + 12), (12, y + 14)
    points[logic.THUMB_CMC, :2], points[logic.THUMB_MCP, :2] = (-45.0, -10.0), (-25.0, -40.0)
    if thumb == "up":
        points[logic.THUMB_IP, :2], points[logic.THUMB_TIP, :2] = (-20.0, -75.0), (-17.0, -105.0)
    else:                                   # folded across the index finger's middle joint
        points[logic.THUMB_IP, :2], points[logic.THUMB_TIP, :2] = (5.0, -42.0), (28.0, -36.0)
    if mirror:
        points[:, 0] *= -1
    theta = math.radians(tilt_deg)
    rotation = np.array([[math.cos(theta), -math.sin(theta)],
                         [math.sin(theta), math.cos(theta)]])
    points[:, :2] = points[:, :2] @ rotation.T * scale + np.asarray(centre)
    return points


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("scale", [0.3, 1.0, 4.0])
@pytest.mark.parametrize("tilt", [-30.0, -15.0, 0.0, 15.0, 30.0])
def test_thumb_rule_says_up_for_a_tilted_thumb_whatever_the_side_and_size(tilt, scale, mirror):
    rule = logic.ThumbRule()
    assert rule(thumb_fist(tilt_deg=tilt, scale=scale, mirror=mirror)) == "Thumb_Up"


@pytest.mark.parametrize(("tilt", "mirror"), [(50.0, False), (-50.0, True)])
def test_thumb_rule_follows_a_thumb_leaning_far_away_from_the_knuckles(tilt, mirror):
    # Leaning the other way, the knuckles rise above the thumb tip: then it is not called up.
    assert logic.ThumbRule()(thumb_fist(tilt_deg=tilt, mirror=mirror)) == "Thumb_Up"
    assert logic.ThumbRule()(thumb_fist(tilt_deg=-tilt, mirror=mirror)) == "None"


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("tilt", [150.0, 180.0, 210.0])
def test_thumb_rule_says_down_for_a_thumb_pointing_down(tilt, mirror):
    assert logic.ThumbRule()(thumb_fist(tilt_deg=tilt, mirror=mirror)) == "Thumb_Down"


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("tilt", [-100.0, -90.0, -75.0, 80.0, 90.0, 105.0])
def test_thumb_rule_says_none_for_a_sideways_thumb(tilt, mirror):
    # The thumb is ~7 degrees off the hand's own axis, so -75 / 80 are about 70 / 85 degrees
    # from straight up: outside the default 60.
    assert logic.ThumbRule()(thumb_fist(tilt_deg=tilt, mirror=mirror)) == "None"


def test_thumb_rule_tilt_limit_is_configurable():
    tilted = thumb_fist(tilt_deg=45.0)
    assert logic.ThumbRule(max_tilt_deg=60.0)(tilted) == "Thumb_Up"
    assert logic.ThumbRule(max_tilt_deg=30.0)(tilted) == "None"


@pytest.mark.parametrize("tilt", [0.0, 180.0])
def test_thumb_rule_says_none_for_a_fist_and_a_hand_holding_something(tilt):
    rule = logic.ThumbRule()
    assert rule(thumb_fist(tilt_deg=tilt, thumb="folded")) == "None"         # fist
    assert rule(thumb_fist(tilt_deg=tilt, fingers="open")) == "None"         # open hand
    assert rule(thumb_fist(tilt_deg=tilt, fingers="loose")) == "None"        # holding a cup
    assert rule(synthetic_hand()) == "None"                                  # open palm, up
    assert rule(synthetic_hand(())) == "None"                                # front fist


def test_thumb_rule_needs_the_thumb_tip_beyond_the_fingers():
    points = thumb_fist(centre=(0.0, 0.0))
    # A thumb that points up but hardly clears the fist (0.34 hand lengths above it).
    points[logic.THUMB_IP, :2], points[logic.THUMB_TIP, :2] = (-23.0, -48.0), (-22.0, -55.0)
    assert logic.ThumbRule()(points) == "None"
    assert logic.ThumbRule(min_beyond=0.3, min_reach=0.4)(points) == "Thumb_Up"


def fist_hand(gesture: str, *, p=0.7, **pose):
    """A ``Hand`` with ``thumb_fist`` landmarks and the classifier's top class ``gesture``."""
    return logic.Hand(thumb_fist(**pose), 0.95, 0.9, onehot(gesture, p))


def test_the_rule_labels_only_hands_the_classifier_calls_none():
    analytics = logic.GestureAnalytics(FPS, smoothing_seconds=0.2, thumb_rule=logic.ThumbRule(),
                                       commands={"Thumb_Up": "like"})
    for index in range(20):
        states = analytics.update([fist_hand("None", tilt_deg=40.0, centre=(200.0, 300.0)),
                                   fist_hand("Victory", centre=(600.0, 300.0)),
                                   fist_hand("None", tilt_deg=90.0, centre=(1000.0, 300.0))],
                                  index)
    assert [(s.label, s.source) for s in states] == [
        ("Thumb_Up", "rule"),                 # tilted thumb the classifier missed
        ("Victory", "classifier"),            # a label other than None is never replaced
        ("None", "classifier")]               # a sideways thumb is not up
    assert states[0].raw_label == "None"
    assert analytics.command_rows()[0]["source"] == "rule"
    table = {row["gesture"]: row for row in analytics.gesture_table()}
    assert table["Thumb_Up"]["by_rule_s"] == table["Thumb_Up"]["hand_seconds"]
    assert table["Victory"]["by_rule_s"] == 0
    assert analytics.segment_rows()[0]["source"] == "rule"


def test_a_turning_hand_gets_no_rule_label_the_rule_did_not_see():
    # Thumbs down (the classifier and the rule agree), then the thumb swings through sideways
    # to up while the classifier says None. The smoothed probabilities still remember the
    # thumbs down, but the rule last saw a thumb up: no Thumb_Down "by the rule" on the way.
    analytics = logic.GestureAnalytics(FPS, smoothing_seconds=0.3, thumb_rule=logic.ThumbRule())
    labels = []
    for index in range(40):
        if index < 20:
            hand = fist_hand("Thumb_Down", p=0.8, tilt_deg=180.0)
        else:
            hand = fist_hand("None", p=0.8, tilt_deg=90.0 if index < 24 else 0.0)
        state = analytics.update([hand], index)[0]
        labels.append((state.label, state.source))
    assert ("Thumb_Down", "rule") not in labels
    assert labels[19] == ("Thumb_Down", "classifier") and labels[-1] == ("Thumb_Up", "rule")


def test_without_the_rule_every_label_is_the_classifiers():
    analytics = logic.GestureAnalytics(FPS, smoothing_seconds=0.2)
    for index in range(10):
        state = analytics.update([fist_hand("None", tilt_deg=40.0)], index)[0]
    assert (state.label, state.source) == ("None", "classifier")


def test_a_thumb_held_while_the_classifier_drops_out_fires_once():
    analytics = logic.GestureAnalytics(FPS, smoothing_seconds=0.2, hold_seconds=0.2,
                                       cooldown_seconds=0.0, thumb_rule=logic.ThumbRule(),
                                       commands={"Thumb_Up": "like"})
    pattern = ["Thumb_Up"] * 15 + ["None"] * 20 + ["Thumb_Up"] * 15 + ["None"] * 20
    sources = []
    for index, gesture in enumerate(pattern):
        sources.append(analytics.update([fist_hand(gesture, p=0.9)], index)[0].source)
    assert "rule" in sources and sources[-1] == "rule"
    assert [(e["gesture"], e["source"]) for e in analytics.command_rows()] == [
        ("Thumb_Up", "classifier")]
    # Without the rule the same hand drops to None twice and fires twice.
    plain = logic.GestureAnalytics(FPS, smoothing_seconds=0.2, hold_seconds=0.2,
                                   cooldown_seconds=0.0, commands={"Thumb_Up": "like"})
    for index, gesture in enumerate(pattern):
        plain.update([fist_hand(gesture, p=0.9)], index)
    assert len(plain.command_rows()) == 2


def test_thumb_rule_config_switch():
    project = load_project_module("hand-gestures", "pipeline")
    config = load_config(REPO_ROOT / "projects/hand-gestures/config.yaml",
                         project.HandGesturesConfig)
    assert config.gestures.thumb_rule.enabled
    rule = config.gestures.thumb_rule.rule()
    assert (rule.max_tilt_deg, rule.min_beyond, rule.min_reach, rule.max_fold) == (
        60.0, 0.4, 0.5, 1.2)
    off = load_config(REPO_ROOT / "projects/hand-gestures/config.yaml",
                      project.HandGesturesConfig, {"gestures.thumb_rule.enabled": False})
    assert off.gestures.thumb_rule.rule() is None


# ---------------------------------------------------------------- tracking


def boxes_at(*centres, size=60.0):
    return [np.array([x - size / 2, y - size / 2, x + size / 2, y + size / 2])
            for x, y in centres]


def test_tracker_keeps_ids_while_hands_move_and_swap_order():
    tracker = logic.HandTracker(max_missed_frames=5)
    assert tracker.update(boxes_at((100, 100), (400, 100)), 0) == [1, 2]
    assert tracker.update(boxes_at((410, 105), (110, 98)), 1) == [2, 1]
    assert tracker.update(boxes_at((120, 96)), 2) == [1]
    assert tracker.update(boxes_at((420, 110), (125, 96)), 3) == [2, 1], "back after a gap"


def test_tracker_ends_a_track_after_too_long_a_gap():
    tracker = logic.HandTracker(max_missed_frames=3)
    assert tracker.update(boxes_at((100, 100)), 0) == [1]
    assert tracker.update(boxes_at((100, 100)), 10) == [2]


def test_tracker_follows_a_small_fast_hand_by_its_centre():
    tracker = logic.HandTracker(max_missed_frames=3, max_jump=0.6)
    tracker.update(boxes_at((100, 100), size=30), 0)
    assert tracker.update(boxes_at((115, 100), size=30), 1) == [1], "no overlap, half a size"
    assert tracker.update(boxes_at((200, 100), size=30), 2) == [2], "too far: a new hand"


# ---------------------------------------------------------------- smoothing


def onehot(gesture, p=0.9):
    probs = np.full(len(logic.GESTURES), (1 - p) / (len(logic.GESTURES) - 1))
    probs[GESTURE[gesture]] = p
    return probs


def test_one_odd_frame_does_not_flip_the_label():
    smoother = logic.LabelSmoother(window_frames=5)
    labels = [smoother.update(1, onehot(g), i)[0]
              for i, g in enumerate(["Thumb_Up"] * 4 + ["Victory"] + ["Thumb_Up"] * 3)]
    assert set(labels) == {"Thumb_Up"}


def test_a_held_change_does_flip_the_label():
    smoother = logic.LabelSmoother(window_frames=4)
    labels = [smoother.update(1, onehot(g), i)[0]
              for i, g in enumerate(["Thumb_Up"] * 5 + ["Thumb_Down"] * 5)]
    assert labels[:5] == ["Thumb_Up"] * 5 and labels[-1] == "Thumb_Down"
    assert labels.index("Thumb_Down") in (6, 7)


def test_hysteresis_keeps_a_label_that_is_only_just_beaten():
    smoother = logic.LabelSmoother(window_frames=1, margin=0.1)
    up = np.zeros(8)
    up[GESTURE["Thumb_Up"]], up[GESTURE["None"]] = 0.6, 0.4
    hover = np.zeros(8)
    hover[GESTURE["Thumb_Up"]], hover[GESTURE["None"]] = 0.47, 0.53
    gone = np.zeros(8)
    gone[GESTURE["Thumb_Up"]], gone[GESTURE["None"]] = 0.3, 0.7
    assert smoother.update(1, up, 0)[0] == "Thumb_Up"
    assert smoother.update(1, hover, 1) == ("Thumb_Up", pytest.approx(0.47))
    assert smoother.update(1, gone, 2)[0] == "None"
    assert smoother.update(2, hover, 2)[0] == "None", "each hand on its own"


# ---------------------------------------------------------------- commands


def run_commands(labels, *, hold=3, cooldown=0, hand=1, mapper=None):
    mapper = mapper or logic.CommandMapper({"Thumb_Up": "like", "Thumb_Down": "dislike"},
                                           hold, cooldown, FPS)
    for index, label in enumerate(labels):
        mapper.update(hand, label, index, "R")
    return mapper


def test_a_command_fires_once_after_the_hold_time():
    mapper = run_commands(["None"] * 2 + ["Thumb_Up"] * 10)
    assert [(e.frame, e.command) for e in mapper.events] == [(5, "like")]
    assert mapper.events[0].time_s == pytest.approx(5 / FPS)
    assert mapper.events[0].row()["gesture"] == "Thumb_Up"


def test_a_short_flash_fires_nothing_and_unmapped_gestures_never_fire():
    assert run_commands(["Thumb_Up"] * 2 + ["None"] * 5 + ["Victory"] * 10).events == []


def test_the_hand_must_change_gesture_to_fire_again():
    labels = ["Thumb_Up"] * 6 + ["None"] * 2 + ["Thumb_Up"] * 6 + ["Thumb_Down"] * 6
    assert [e.command for e in run_commands(labels).events] == ["like", "like", "dislike"]


def test_cooldown_between_two_commands_of_one_hand():
    labels = ["Thumb_Up"] * 4 + ["Thumb_Down"] * 10
    events = run_commands(labels, hold=3, cooldown=8).events
    assert [(e.frame, e.command) for e in events] == [(3, "like"), (11, "dislike")]


def test_hands_are_debounced_separately():
    mapper = logic.CommandMapper({"Thumb_Up": "like"}, 2, 100, FPS)
    for index in range(5):
        mapper.update(1, "Thumb_Up", index)
        mapper.update(2, "Thumb_Up", index)
    assert sorted(e.hand for e in mapper.events) == [1, 2]


def test_unknown_gesture_in_the_map_is_an_error():
    with pytest.raises(ValueError, match="Thumbs_Up"):
        logic.CommandMapper({"Thumbs_Up": "like"}, 1, 1, FPS)


# ---------------------------------------------------------------- timeline and analytics


def test_timeline_splits_on_a_change_and_on_a_long_gap():
    timeline = logic.GestureTimeline(max_gap_frames=2)
    for index in range(0, 5):
        timeline.update(1, "R", "Thumb_Up", index, 0.9, 1)
    for index in range(5, 8):
        timeline.update(1, "R", "Victory", index, 0.8, 2)
    for index in range(20, 23):
        timeline.update(1, "R", "Victory", index, 0.7, 2)
    rows = [s.row(FPS) for s in timeline.segments]
    assert [(r["gesture"], r["start_frame"], r["end_frame"]) for r in rows] == [
        ("Thumb_Up", 0, 4), ("Victory", 5, 7), ("Victory", 20, 22)]
    assert rows[0]["duration_s"] == pytest.approx(5 / FPS)
    assert rows[1]["fingers"] == 2 and rows[1]["mean_score"] == pytest.approx(0.8)
    assert [s.start for s in timeline.recent(1, since=10)] == [20]


def test_scene_cut_detector():
    cuts = logic.SceneCutDetector(threshold=20)
    dark, light = np.zeros((36, 64)), np.full((36, 64), 200.0)
    assert [cuts.update(f) for f in (dark, dark + 5, light, light)] == [False, False, True,
                                                                       False]
    assert logic.SceneCutDetector(threshold=None).update(dark) is False


def test_analytics_tracks_smooths_and_fires_commands():
    analytics = logic.GestureAnalytics(FPS, smoothing_seconds=0.12, hold_seconds=0.2,
                                       cooldown_seconds=0.5,
                                       commands={"Thumb_Up": "like", "Victory": "next"},
                                       min_hand_seconds=0.2)
    for index in range(50):
        left = make_hand("Thumb_Up" if index < 25 else "Victory", centre=(200.0, 300.0),
                         handedness=0.1)
        right = make_hand("None", centre=(700.0, 300.0))
        states = analytics.update([left, right], index, fingers=[1, 0])
    assert [s.hand for s in states] == [1, 2]
    assert [s.side for s in states] == ["L", "R"]
    assert states[0].label == "Victory" and states[1].label == "None"
    assert [(e["hand"], e["command"]) for e in analytics.command_rows()] == [
        (1, "like"), (1, "next")]
    table = {row["gesture"]: row for row in analytics.gesture_table()}
    assert table["Thumb_Up"]["hands"] == 1 and table["Thumb_Up"]["commands"] == 1
    assert table["None"]["hand_seconds"] == pytest.approx(2.0)
    hands = analytics.hand_rows()
    assert hands[0]["gestures"] == "Thumb_Up > Victory"
    assert hands[0]["main_gesture"] in {"Thumb_Up", "Victory"}
    assert hands[1]["main_gesture"] == "None"


def test_a_scene_cut_gives_every_hand_a_new_number():
    analytics = logic.GestureAnalytics(FPS)
    analytics.update([make_hand()], 0)
    analytics.scene_cut(1)
    assert analytics.update([make_hand()], 1)[0].hand == 2
    assert analytics.scene_cuts == [1]


def test_short_lived_hands_are_left_out_of_the_tables():
    analytics = logic.GestureAnalytics(FPS, min_hand_seconds=0.4)
    for index in range(3):
        analytics.update([make_hand(centre=(100.0, 100.0))], index)
    assert analytics.hand_rows() == [] and analytics.gesture_table() == []


# ---------------------------------------------------------------- end to end, fake networks

WIDTH, HEIGHT, FRAMES = 320, 240, 50


class FakePalmDetector:
    """One palm in the middle of the letterboxed input, every frame."""

    def run(self, _outputs, feeds):
        assert feeds["image"].shape == (1, 3, 256, 256)
        coords = np.zeros((1, 2944, 18), dtype=np.float32)
        coords[0, 0, :4] = [113, 113, 143, 143]
        coords[0, 0, 4:6] = [128, 143]      # wrist centre, below
        coords[0, 0, 8:10] = [128, 113]     # middle-finger base, above: an upright palm
        scores = np.zeros((1, 2944), dtype=np.float32)
        scores[0, 0] = 0.9
        return coords, scores


class FakeLandmarks:
    """An upright open hand in the middle of the crop; presence 0.95, a left hand."""

    def run(self, _outputs, feeds):
        assert feeds["image"].shape == (1, 3, 224, 224)
        points = synthetic_hand(centre=(112.0, 150.0), scale=0.8)
        return (points.reshape(1, 63).astype(np.float32), np.array([[0.95]], np.float32),
                np.array([[0.05]], np.float32), np.zeros((1, 63), np.float32))


class FakeClassifier:
    """Thumb_Up for the first half of the video, Victory after (frames counted by calls)."""

    def __init__(self):
        self.calls = 0

    def run(self, _outputs, feeds):
        assert feeds["hand"].shape == (1, 64) and feeds["mirrored_hand"].shape == (1, 64)
        self.calls += 1
        return [onehot("Thumb_Up" if self.calls <= 2 * FRAMES // 2 else "Victory")[None]]


def write_video(path: Path) -> None:
    with VideoWriter(path, fps=FPS) as writer:
        for _ in range(FRAMES):
            writer.write(np.full((HEIGHT, WIDTH, 3), 90, dtype=np.uint8))


def test_pipeline_end_to_end_with_fake_networks(tmp_path: Path):
    model_module = load_project_module("hand-gestures", "gesture_model")
    project = load_project_module("hand-gestures", "pipeline")
    source = tmp_path / "synthetic.mp4"
    write_video(source)
    config = load_config(REPO_ROOT / "projects/hand-gestures/config.yaml",
                         project.HandGesturesConfig,
                         {"source": str(source), "output_dir": str(tmp_path / "out")})
    assert config.hands.mode == "track" and config.hands.landmark_score == 0.9
    model = model_module.HandGestureModel(sessions={
        "palm_detector": FakePalmDetector(), "hand_landmark_detector": FakeLandmarks(),
        "canned_gesture_classifier": FakeClassifier()})
    result = run_pipeline(project.HandGesturesPipeline(config, model=model), config.source,
                          config.output_dir)

    # The palm and the last frame's region find the same hand: one hand, one number.
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["hands_found"] == 1
    assert summary["hands"][0]["side"] == "L"
    assert summary["hands"][0]["gestures"] == "Thumb_Up > Victory"
    assert [c["command"] for c in summary["commands"]] == ["like", "next"]
    assert summary["scene_cuts_s"] == []
    assert {row["gesture"] for row in result.table} == {"Thumb_Up", "Victory"}

    with open(result.extras["commands"], encoding="utf-8") as handle:
        commands = list(csv.DictReader(handle))
    assert [row["command"] for row in commands] == ["like", "next"]
    assert {row["source"] for row in commands} == {"classifier"}   # open hand: no rule
    assert float(commands[0]["time_s"]) == pytest.approx(0.5, abs=0.05)   # hold_seconds
    with open(result.extras["gestures"], encoding="utf-8") as handle:
        segments = list(csv.DictReader(handle))
    assert [row["gesture"] for row in segments] == ["Thumb_Up", "Victory"]
    assert segments[0]["fingers"] == "5" and segments[0]["source"] == "classifier"
    with open(result.extras["counts"], encoding="utf-8") as handle:
        counts = list(csv.DictReader(handle))
    assert len(counts) == FRAMES and counts[0]["hands"] == "1" and counts[0]["by_rule"] == "0"
    assert result.video_path.exists()


def test_no_hand_still_writes_every_file(tmp_path: Path):
    model_module = load_project_module("hand-gestures", "gesture_model")
    project = load_project_module("hand-gestures", "pipeline")

    class NoPalm(FakePalmDetector):
        def run(self, outputs, feeds):
            coords, scores = super().run(outputs, feeds)
            return coords, scores * 0

    source = tmp_path / "empty.mp4"
    write_video(source)
    config = load_config(REPO_ROOT / "projects/hand-gestures/config.yaml",
                         project.HandGesturesConfig,
                         {"source": str(source), "output_dir": str(tmp_path / "out")})
    model = model_module.HandGestureModel(sessions={
        "palm_detector": NoPalm(), "hand_landmark_detector": FakeLandmarks(),
        "canned_gesture_classifier": FakeClassifier()})
    result = run_pipeline(project.HandGesturesPipeline(config, model=model), source,
                          config.output_dir)
    assert result.table == []
    for label in ("gestures", "commands", "counts"):
        assert result.extras[label].read_text(encoding="utf-8").startswith(
            "hand," if label == "gestures" else "time_s,")


def test_config_rejects_an_unknown_gesture_in_the_command_map(tmp_path: Path):
    project = load_project_module("hand-gestures", "pipeline")
    with pytest.raises(ValueError, match="Thumbs_Up"):
        load_config(REPO_ROOT / "projects/hand-gestures/config.yaml", project.HandGesturesConfig,
                    {"commands.map": {"Thumbs_Up": "like"}})
