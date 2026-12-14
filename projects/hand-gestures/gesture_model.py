"""MediaPipe Hand Gesture Recognition as exported by Qualcomm AI Hub: three ONNX networks run
on ONNX Runtime (CPU), loaded through ``core.qaihub``.

* ``palm_detector`` - 256 x 256 letterboxed frame -> palm boxes with 7 keypoints;
* ``hand_landmark_detector`` - 224 x 224 rotated crop around one hand -> 21 landmarks, a
  hand-presence score and a right-hand probability;
* ``canned_gesture_classifier`` - the landmarks (and their mirror image) -> 8 gesture classes.

The release zip holds only the networks. The steps between them (letterbox, palm decoding,
crop regions, landmark projection, classifier input) are in ``logic.py``, re-implemented from
qai_hub_models (github.com/quic/ai-hub-models) and MediaPipe; each function there says where it
comes from. ``HandGestureModel.find_hands`` adds two things the qai_hub_models demo app does not
have: it keeps every palm (the app keeps the first), and in "track" mode it also re-runs the
landmark network on the regions of the hands found on the previous frame, as MediaPipe's own
hand-tracking graph does.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from logic import (
    GESTURES,
    LANDMARK_INPUT,
    PALM_INPUT,
    Hand,
    Palm,
    crop_affine,
    decode_palms,
    dedupe_hands,
    hand_features,
    landmark_roi,
    landmarks_to_frame,
    letterbox,
    palm_roi,
    roi_side,
    side_tiles,
    suppress,
)

from core import qaihub

SLUG = "mediapipe_hand_gesture"
PARTS = ("palm_detector", "hand_landmark_detector", "canned_gesture_classifier")


class HandGestureModel:
    """Finds hands on a frame, their 21 landmarks and their gesture.

    ``sessions`` maps part name -> an object with ONNX Runtime's ``run(outputs, feeds)``;
    by default the three networks are loaded with ``core.qaihub.load`` (downloaded once).
    """

    def __init__(self, *, palm_score: float = 0.75, nms_iou: float = 0.3,
                 landmark_score: float = 0.9, duplicate_iou: float = 0.5,
                 threads: int | None = None,
                 sessions: dict | None = None) -> None:
        self.palm_score = palm_score
        self.nms_iou = nms_iou
        self.landmark_score = landmark_score
        self.duplicate_iou = duplicate_iou
        self.sessions = sessions or {part: qaihub.load(SLUG, part=part, device="cpu",
                                                       threads=threads)
                                     for part in PARTS}
        self.device = "cpu (ONNX Runtime)"

    # ---------------------------------------------------------------- the three networks

    def detect_palms(self, rgb: np.ndarray, offset: tuple[int, int] = (0, 0)) -> list[Palm]:
        """Palms on an RGB image (a frame or a tile whose top-left is at ``offset``)."""
        height, width = rgb.shape[:2]
        fit = letterbox(height, width, PALM_INPUT)
        canvas = np.zeros((PALM_INPUT, PALM_INPUT, 3), dtype=np.float32)
        resized = cv2.resize(rgb, (fit.width, fit.height), interpolation=cv2.INTER_LINEAR)
        canvas[fit.pad_y:fit.pad_y + fit.height, fit.pad_x:fit.pad_x + fit.width] = resized / 255.0
        coords, scores = self.sessions["palm_detector"].run(
            None, {"image": canvas.transpose(2, 0, 1)[None]})
        return decode_palms(coords[0], scores[0], fit, score_threshold=self.palm_score,
                            nms_iou=self.nms_iou, offset=offset)

    def landmarks(self, rgb: np.ndarray, roi: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Landmarks (frame pixels, see ``logic.landmarks_to_frame``), hand score and
        right-hand probability for one region."""
        affine = crop_affine(roi, LANDMARK_INPUT)
        crop = cv2.warpAffine(rgb, affine, (LANDMARK_INPUT, LANDMARK_INPUT))
        net_input = (crop.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        raw, score, handedness, _world = self.sessions["hand_landmark_detector"].run(
            None, {"image": net_input})
        points = landmarks_to_frame(raw, roi, LANDMARK_INPUT)
        return points, float(np.ravel(score)[0]), float(np.ravel(handedness)[0])

    def classify(self, landmarks: np.ndarray, handedness: float) -> np.ndarray:
        """Probabilities over ``logic.GESTURES`` (the classifier ends in a softmax)."""
        feeds = {"hand": hand_features(landmarks, handedness)[None],
                 "mirrored_hand": hand_features(landmarks, handedness, mirror=True)[None]}
        return np.asarray(self.sessions["canned_gesture_classifier"].run(None, feeds)[0][0],
                          dtype=np.float64)

    # ---------------------------------------------------------------- one frame

    def find_hands(self, rgb: np.ndarray, previous: Sequence[Hand] = (),
                   tiles: bool = False) -> tuple[list[Hand], list[Palm]]:
        """All hands on an RGB frame.

        ``previous`` are the hands of the last frame ("track" mode: their landmark regions are
        searched again, so a hand the palm detector misses on this frame is still followed);
        ``tiles`` also runs the palm detector on a left and a right square tile.
        """
        height, width = rgb.shape[:2]
        regions = side_tiles(width, height) if tiles else [(0, 0, width, height)]
        palms: list[Palm] = []
        for x1, y1, x2, y2 in regions:
            palms += self.detect_palms(rgb[y1:y2, x1:x2], offset=(x1, y1))
        if len(regions) > 1:
            palms = suppress(palms, self.nms_iou)      # the same palm found in two tiles
        rois = [palm_roi(p) for p in palms] + [landmark_roi(h.landmarks) for h in previous]
        hands = []
        for roi in rois:
            points, score, handedness = self.landmarks(rgb, roi)
            if score < self.landmark_score:
                continue
            hand = Hand(points, score, handedness, np.zeros(len(GESTURES)), roi,
                        depth_scale=roi_side(roi) / LANDMARK_INPUT)
            hand.probs = self.classify(hand.classifier_landmarks(), handedness)
            hands.append(hand)
        return dedupe_hands(hands, self.duplicate_iou), palms
