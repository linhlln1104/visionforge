"""Model-free logic of the hand-gesture demo: geometry around the three networks, finger
counting, hand tracking, label smoothing, the gesture timeline and the debounced commands.

Nothing here runs a network, so all of it is unit-tested on synthetic landmarks
(``tests/test_hand_gestures.py``). Where a function re-implements pre- or post-processing of
the MediaPipe hand pipeline, its docstring names the source:

* qai_hub_models = github.com/quic/ai-hub-models (BSD-3-Clause), release v0.68.0 files
  ``models/mediapipe_hand_gesture/{app,model}.py``, ``models/mediapipe_hand/model.py``,
  ``models/templates/mediapipe/{app,utils}.py`` and
  ``models/templates/corevision/{bounding_box_processing,image_processing}.py``;
* MediaPipe = github.com/google-ai-edge/mediapipe (Apache-2.0), the hand-tracking graph
  ``hand_landmark_landmarks_to_roi.pbtxt`` and ``RectTransformationCalculator``.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

GESTURES: tuple[str, ...] = ("None", "Closed_Fist", "Open_Palm", "Pointing_Up", "Thumb_Down",
                             "Thumb_Up", "Victory", "ILoveYou")
"""Classes of the canned gesture classifier, in output order (qai_hub_models GESTURE_LABELS)."""
NONE = "None"
CLASSIFIER, RULE = "classifier", "rule"
"""Where a hand's label came from: the canned classifier, or the ``ThumbRule`` fallback."""

PALM_INPUT = 256
"""Side of the palm detector's square input (letterboxed RGB, 0-1)."""
LANDMARK_INPUT = 224
"""Side of the landmark network's square input (rotated hand crop, RGB, 0-1)."""

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # pinky and the palm's edge
)
"""Bones of the 21-point hand (MediaPipe's HAND_CONNECTIONS)."""

WRIST, THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 0, 1, 2, 3, 4
FINGERS: dict[str, tuple[int, int, int, int]] = {
    "index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20),
}
"""MCP, PIP, DIP and tip of the four long fingers."""
THUMB_REST = (5, 6, 9, 10)
"""Index and middle MCP and PIP: where the thumb tip lies when the thumb is folded."""


# --------------------------------------------------------------------------- palm detector

@dataclass(frozen=True)
class Letterbox:
    """How a frame (or tile) was scaled and padded into the square network input."""

    scale: float
    width: int
    height: int
    pad_x: int
    pad_y: int


def letterbox(height: int, width: int, size: int = PALM_INPUT) -> Letterbox:
    """Fit ``height x width`` into ``size x size`` without distortion, centred.

    qai_hub_models ``resize_pad``: floor of the scaled size, the odd pixel of padding at the
    bottom / right.
    """
    scale = min(size / height, size / width)
    new_w, new_h = math.floor(width * scale), math.floor(height * scale)
    return Letterbox(scale, new_w, new_h, (size - new_w) // 2, (size - new_h) // 2)


@dataclass(frozen=True)
class Palm:
    """One palm detection in frame pixels."""

    score: float
    box: np.ndarray
    """``x1, y1, x2, y2``."""
    keypoints: np.ndarray
    """``(7, 2)``: wrist centre, index / middle / ring / pinky MCP area, thumb CMC and MCP."""


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two ``x1, y1, x2, y2`` boxes."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def suppress(palms: Iterable[Palm], iou: float) -> list[Palm]:
    """Greedy non-maximum suppression, best score first (qai_hub_models ``batched_nms``)."""
    kept: list[Palm] = []
    for palm in sorted(palms, key=lambda p: -p.score):
        if all(box_iou(palm.box, other.box) <= iou for other in kept):
            kept.append(palm)
    return kept


def decode_palms(coords: np.ndarray, scores: np.ndarray, fit: Letterbox, *,
                 score_threshold: float, nms_iou: float,
                 offset: tuple[float, float] = (0.0, 0.0)) -> list[Palm]:
    """Palms from the detector's outputs, in the pixels of the frame the tile came from.

    The AI Hub export of ``mediapipe_hand_gesture`` includes the anchor decoding and the
    sigmoid (qai_hub_models ``DETECT_DEFAULT_INCLUDE_POSTPROCESSING = True``), so ``coords``
    is ``(2944, 18)`` - box ``x1, y1, x2, y2`` then 7 keypoints - in network pixels and
    ``scores`` is a probability. Undoing the letterbox follows ``denormalize_coordinates``;
    unlike the qai_hub_models app, which keeps only the first box, every palm is kept.
    """
    coords = np.asarray(coords, dtype=np.float32).reshape(-1, 18)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    keep = scores >= score_threshold
    palms = []
    for row, score in zip(coords[keep], scores[keep], strict=True):
        points = row.reshape(9, 2).copy()
        points[:, 0] = (points[:, 0] - fit.pad_x) / fit.scale + offset[0]
        points[:, 1] = (points[:, 1] - fit.pad_y) / fit.scale + offset[1]
        palms.append(Palm(float(score), points[:2].reshape(4), points[2:]))
    return suppress(palms, nms_iou)


def side_tiles(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """The whole frame plus a left and a right square tile (``x1, y1, x2, y2``).

    In a wide frame each square tile reaches the detector at a larger scale than the whole
    frame, so small hands in a crowd are found more often (at about twice the CPU time).
    """
    tiles = [(0, 0, width, height)]
    if width > height:
        tiles += [(0, 0, height, height), (width - height, 0, width, height)]
    elif height > width:
        tiles += [(0, 0, width, width), (0, height - width, width, height)]
    return tiles


# --------------------------------------------------------------------------- regions of interest

def rotated_square(xc: float, yc: float, side: float, theta: float) -> np.ndarray:
    """Corners of a square turned by ``theta``: top-left, bottom-left, top-right,
    bottom-right (qai_hub_models ``compute_box_corners_with_rotation``)."""
    unit = np.array([[-1, -1, 1, 1], [-1, 1, -1, 1]], dtype=np.float64) * (side / 2)
    rotation = np.array([[math.cos(theta), -math.sin(theta)],
                         [math.sin(theta), math.cos(theta)]])
    return (rotation @ unit).T + np.array([xc, yc])


def vector_rotation(start: Sequence[float], end: Sequence[float]) -> float:
    """Rotation that turns the vector ``start -> end`` to point straight up (0 = upright).

    qai_hub_models ``compute_vector_rotation`` with ``ROTATION_VECTOR_OFFSET_RADS = pi / 2``.
    """
    return math.atan2(start[1] - end[1], start[0] - end[0]) - math.pi / 2


def palm_roi(palm: Palm, shift: float = 0.5, scale: float = 2.5) -> np.ndarray:
    """Crop region for the landmark network from a palm detection.

    qai_hub_models ``MediaPipeApp._compute_object_roi``: rotate by the wrist -> middle-finger
    keypoint vector (keypoints 0 and 2), move the centre ``shift`` box widths along it
    (``DETECT_DXY``) and enlarge the box ``scale`` times (``DETECT_DSCALE``). The box is square
    for palms, so the larger side is used.
    """
    x1, y1, x2, y2 = (float(v) for v in palm.box)
    start, end = palm.keypoints[0], palm.keypoints[2]
    theta = vector_rotation(start, end)
    vector = np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)
    length = float(np.linalg.norm(vector)) or 1.0
    width = x2 - x1
    xc = (x1 + x2) / 2 + shift * width * vector[0] / length
    yc = (y1 + y2) / 2 + shift * width * vector[1] / length
    return rotated_square(xc, yc, max(width, y2 - y1) * scale, theta)


ROI_LANDMARKS = [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18]
"""Landmarks MediaPipe uses to place the next frame's crop (palm and finger bases)."""


def landmark_roi(landmarks: np.ndarray, scale: float = 2.0, shift: float = 0.1) -> np.ndarray:
    """Crop region for the next frame from this frame's 21 landmarks ("track" mode).

    MediaPipe ``hand_landmark_landmarks_to_roi.pbtxt``: rotation from the wrist (0) to the
    middle-finger MCP (9); the box around ``ROI_LANDMARKS`` in that rotated frame; the centre
    moved ``shift`` box heights towards the fingers; the long side made square and enlarged
    ``scale`` times (``RectTransformationCalculator``: scale 2.0, shift_y -0.1, square_long).
    """
    points = np.asarray(landmarks, dtype=np.float64)[:, :2]
    theta = vector_rotation(points[WRIST], points[9])
    cos, sin = math.cos(-theta), math.sin(-theta)
    to_upright = np.array([[cos, -sin], [sin, cos]])
    subset = points[ROI_LANDMARKS]
    centre = (subset.min(0) + subset.max(0)) / 2
    upright = (subset - centre) @ to_upright.T
    low, high = upright.min(0), upright.max(0)
    centre = centre + ((low + high) / 2) @ to_upright       # back to image axes
    width, height = high - low
    towards_fingers = np.array([math.sin(theta), -math.cos(theta)])
    centre = centre + shift * height * towards_fingers
    return rotated_square(centre[0], centre[1], max(width, height) * scale, theta)


def roi_side(roi: np.ndarray) -> float:
    """Side length of a square region given by ``rotated_square`` corners."""
    return float(np.linalg.norm(np.asarray(roi[1]) - np.asarray(roi[0])))


def crop_affine(roi: np.ndarray, size: int = LANDMARK_INPUT) -> np.ndarray:
    """2x3 matrix that maps the region's top-left, bottom-left and top-right corners to the
    corners of a ``size x size`` crop (qai_hub_models ``compute_box_affine_crop_resize_matrix``).
    """
    src = np.asarray(roi[:3], dtype=np.float64)
    dst = np.array([[0, 0], [0, size - 1], [size - 1, 0]], dtype=np.float64)
    # Solve dst = A @ [x, y, 1] for the three point pairs (what cv2.getAffineTransform does).
    design = np.hstack([src, np.ones((3, 1))])
    return np.linalg.solve(design, dst).T


def invert_affine(matrix: np.ndarray) -> np.ndarray:
    """Inverse of a 2x3 affine matrix (``cv2.invertAffineTransform``)."""
    full = np.vstack([np.asarray(matrix, dtype=np.float64), [0, 0, 1]])
    return np.linalg.inv(full)[:2]


def landmarks_to_frame(raw: np.ndarray, roi: np.ndarray,
                       size: int = LANDMARK_INPUT) -> np.ndarray:
    """21 landmarks from crop pixels to frame pixels.

    x and y go through the inverse crop transform (qai_hub_models
    ``MediaPipeHandGestureApp._run_landmark_detector``). The network's relative depth z is in
    crop pixels too; it is multiplied by the crop's scale (``roi_side / size``) so that it
    keeps the units of x and y, as MediaPipe's ``LandmarkProjectionCalculator`` does. The
    qai_hub_models app leaves z in crop pixels; ``Hand.depth_scale`` undoes the scaling for
    the classifier's input.
    """
    points = np.asarray(raw, dtype=np.float64).reshape(21, 3).copy()
    inverse = invert_affine(crop_affine(roi, size))
    points[:, :2] = points[:, :2] @ inverse[:, :2].T + inverse[:, 2]
    points[:, 2] *= roi_side(roi) / size
    return points


# --------------------------------------------------------------------------- classifier input

def hand_features(landmarks: np.ndarray, handedness: float, mirror: bool = False) -> np.ndarray:
    """The 64 inputs of the canned gesture classifier (qai_hub_models ``preprocess_hand_x64``).

    Optionally mirror x (and flip the handedness), centre on the mean of the wrist and the five
    finger bases (0, 1, 5, 9, 13, 17), divide by the larger of the x / y extents, flatten the
    21 x 3 values and append the handedness.
    """
    points = np.asarray(landmarks, dtype=np.float64).reshape(21, 3).copy()
    if mirror:
        points[:, 0] *= -1.0
        handedness = 1.0 - handedness
    points -= points[[0, 1, 5, 9, 13, 17]].mean(0)
    extent = max(np.ptp(points[:, 0]), np.ptp(points[:, 1])) + 1e-5
    return np.concatenate([(points / extent).reshape(63), [handedness]]).astype(np.float32)


# --------------------------------------------------------------------------- hands

@dataclass
class Hand:
    """One hand found on a frame: landmarks plus what the networks said about it."""

    landmarks: np.ndarray
    """``(21, 3)`` x, y in frame pixels and relative depth z."""
    score: float
    """Landmark network's confidence that the crop holds a hand (0-1)."""
    handedness: float
    """Landmark network's right-hand output (0-1), as the qai_hub_models app reads it
    (``round(lr) == 1`` is a right hand). See ``side_of``."""
    probs: np.ndarray
    """Classifier probabilities over ``GESTURES``."""
    roi: np.ndarray | None = None
    depth_scale: float = 1.0
    """Factor applied to z by ``landmarks_to_frame`` (crop side / network input side)."""

    def classifier_landmarks(self) -> np.ndarray:
        """Landmarks as the qai_hub_models app gives them to the classifier: x, y in frame
        pixels, z in the network's crop pixels."""
        points = np.asarray(self.landmarks, dtype=np.float64).copy()
        points[:, 2] /= self.depth_scale or 1.0
        return points

    @property
    def label(self) -> str:
        return GESTURES[int(np.argmax(self.probs))]

    @property
    def box(self) -> np.ndarray:
        return landmark_box(self.landmarks)


def landmark_box(landmarks: np.ndarray) -> np.ndarray:
    """``x1, y1, x2, y2`` around the landmarks."""
    points = np.asarray(landmarks)[:, :2]
    return np.concatenate([points.min(0), points.max(0)])


def box_overlap_of_smaller(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection of two boxes over the area of the smaller one (1 = one inside the other)."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter / smaller) if smaller > 0 else 0.0


def same_hand(a: np.ndarray, b: np.ndarray, iou: float = 0.5, inside: float = 0.7) -> bool:
    """Two landmark boxes are one hand if they overlap by more than ``iou``, or if the smaller
    lies mostly (``inside``) within the larger: a crop that caught a turning hand badly gives
    a second, differently shaped skeleton on the same hand."""
    return box_iou(a, b) > iou or box_overlap_of_smaller(a, b) > inside


def dedupe_hands(hands: Iterable[Hand], iou: float = 0.5, inside: float = 0.7) -> list[Hand]:
    """Keep one hand where several crops found the same one (palm detection, last frame's
    region, a tile): the most confident first, then any hand that is the ``same_hand`` as a
    kept one is dropped."""
    kept: list[Hand] = []
    for hand in sorted(hands, key=lambda h: -h.score):
        if not any(same_hand(hand.box, other.box, iou, inside) for other in kept):
            kept.append(hand)
    return kept


def side_of(handedness: float, mirrored: bool = False) -> str:
    """``"R"`` or ``"L"``: which of the person's hands it is.

    Read as the qai_hub_models app reads it: 0.5 or more is a right hand. MediaPipe's
    Gesture Recognizer guide says handedness is the subject's hand, not the viewer's, and
    that a horizontally mirrored image inverts it. The sample agrees: the doctor's and the
    woman's left hands score 0.00-0.01. For a mirrored view (``mirrored=True``, e.g. a
    selfie-style webcam preview) the answer is swapped back.
    """
    right = handedness >= 0.5
    return "R" if right != mirrored else "L"


# --------------------------------------------------------------------------- finger counting

def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at ``b`` in degrees (180 = straight)."""
    u, v = a - b, c - b
    cos = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def finger_states(landmarks: np.ndarray, *, straight_deg: float = 140.0,
                  reach: float = 1.2, thumb_straight_deg: float = 140.0,
                  thumb_reach: float = 0.4, use_depth: bool = True) -> dict[str, bool]:
    """Which fingers are stretched out, by rules on the landmarks (no network).

    A long finger is out when it is straight at its PIP and DIP joints and its tip is further
    from the wrist than its PIP joint (``reach`` times). The thumb is out when it is straight
    at its MCP and IP joints and its tip is far from where a folded thumb rests (the bases
    and middle joints of the index and middle fingers): more than ``thumb_reach`` palm
    widths (index MCP to pinky MCP). ``use_depth`` measures the angles in
    3-D with the network's relative depth, so a finger pointing at the camera is not called
    bent just because it looks short.
    """
    points = np.asarray(landmarks, dtype=np.float64).reshape(21, 3)
    points = points if use_depth else points * np.array([1.0, 1.0, 0.0])
    wrist = points[WRIST]
    states = {}
    for name, (mcp, pip, dip, tip) in FINGERS.items():
        straight = (_angle(points[mcp], points[pip], points[dip]) >= straight_deg
                    and _angle(points[pip], points[dip], points[tip]) >= straight_deg - 20)
        far = (np.linalg.norm(points[tip] - wrist)
               > reach * np.linalg.norm(points[pip] - wrist))
        states[name] = bool(straight and far)
    palm_width = float(np.linalg.norm(points[5] - points[17])) or 1.0
    thumb_straight = (_angle(points[THUMB_MCP], points[THUMB_IP], points[THUMB_TIP])
                      >= thumb_straight_deg
                      and _angle(points[THUMB_CMC], points[THUMB_MCP], points[THUMB_IP])
                      >= thumb_straight_deg - 10)
    # Far from the base and the middle joints of the index and middle fingers, where a
    # thumb folded over a fist rests.
    thumb_far = min(np.linalg.norm(points[THUMB_TIP] - points[i]) for i in THUMB_REST) \
        > thumb_reach * palm_width
    states["thumb"] = bool(thumb_straight and thumb_far)
    return states


def count_fingers(landmarks: np.ndarray, **rules) -> int:
    """Number of stretched-out fingers, 0-5 (rules, approximate: see ``finger_states``)."""
    return sum(finger_states(landmarks, **rules).values())


# --------------------------------------------------------------------------- thumb rule

THUMB_UP, THUMB_DOWN = "Thumb_Up", "Thumb_Down"
LONG_FINGER_POINTS = [i for joints in FINGERS.values() for i in joints]
"""MCP, PIP, DIP and tip of the index, middle, ring and pinky fingers (16 points)."""


@dataclass(frozen=True)
class ThumbRule:
    """A hand-written fallback for the thumbs the canned classifier calls None.

    Written for this demo, not part of MediaPipe: the classifier wants a thumb pointing
    straight up and calls a tilted thumbs-up None. The rule says ``Thumb_Up`` (or
    ``Thumb_Down``) when all of these hold, else ``None``:

    * **the thumb points up (down)**: the vector from the thumb's MCP joint to its tip, in the
      image, is within ``max_tilt_deg`` of straight up (down) - the image y axis, whichever
      way the thumb leans, so left and right hands are treated alike; a sideways thumb fails;
    * **the thumb sticks out of the fist**: its tip is above (below) every point of the four
      long fingers by at least ``min_beyond`` hand lengths, and at least ``min_reach`` hand
      lengths away from the bases and middle joints of the index and middle fingers, where a
      thumb folded over a fist rests;
    * **the four long fingers are folded**: each fingertip is at most ``max_fold`` times as
      far from the wrist as the finger's middle (PIP) joint (an open finger is about 1.4).

    The hand length is the 3-D distance from the wrist to the middle finger's base (depth in
    frame pixels, see ``landmarks_to_frame``), so the rule does not depend on the hand's size.
    """

    max_tilt_deg: float = 60.0
    min_beyond: float = 0.4
    min_reach: float = 0.5
    max_fold: float = 1.2

    def __call__(self, landmarks: np.ndarray) -> str:
        points = np.asarray(landmarks, dtype=np.float64).reshape(21, 3)
        length = float(np.linalg.norm(points[9] - points[WRIST]))
        if length <= 0:
            return NONE
        thumb = points[THUMB_TIP, :2] - points[THUMB_MCP, :2]
        norm = float(np.linalg.norm(thumb))
        if norm <= 0:
            return NONE
        # Angle to straight up in the image (y grows downwards): 0 = up, 180 = down.
        from_up = math.degrees(math.acos(max(-1.0, min(1.0, -thumb[1] / norm))))
        if from_up <= self.max_tilt_deg:
            gesture = THUMB_UP
            beyond = points[LONG_FINGER_POINTS, 1].min() - points[THUMB_TIP, 1]
        elif from_up >= 180.0 - self.max_tilt_deg:
            gesture = THUMB_DOWN
            beyond = points[THUMB_TIP, 1] - points[LONG_FINGER_POINTS, 1].max()
        else:
            return NONE
        reach = min(np.linalg.norm(points[THUMB_TIP] - points[i]) for i in THUMB_REST)
        wrist = points[WRIST]
        folded = all(np.linalg.norm(points[tip] - wrist)
                     <= self.max_fold * np.linalg.norm(points[pip] - wrist)
                     for _, pip, _, tip in FINGERS.values())
        if beyond >= self.min_beyond * length and reach >= self.min_reach * length and folded:
            return gesture
        return NONE


# --------------------------------------------------------------------------- tracking

@dataclass
class _Track:
    track_id: int
    box: np.ndarray
    first_index: int
    last_index: int


class HandTracker:
    """Gives each hand a stable number from frame to frame.

    Hands are matched to the tracks of earlier frames greedily, by the overlap (IoU) of their
    landmark boxes, or, for a small fast hand that overlaps nothing, by the distance between
    the box centres (under ``max_jump`` box sizes). A track not matched for more than
    ``max_missed_frames`` frames ends.
    """

    def __init__(self, max_missed_frames: int = 12, min_iou: float = 0.1,
                 max_jump: float = 0.6) -> None:
        self.max_missed_frames = max_missed_frames
        self.min_iou = min_iou
        self.max_jump = max_jump
        self.tracks: dict[int, _Track] = {}
        self._next_id = 1

    def _closeness(self, box: np.ndarray, track: _Track) -> float:
        iou = box_iou(box, track.box)
        if iou >= self.min_iou:
            return 1.0 + iou
        size = max(np.ptp(box[[0, 2]]), np.ptp(box[[1, 3]]),
                   np.ptp(track.box[[0, 2]]), np.ptp(track.box[[1, 3]]), 1.0)
        centre = (box[:2] + box[2:]) / 2 - (track.box[:2] + track.box[2:]) / 2
        jump = float(np.linalg.norm(centre)) / size
        return 1.0 - jump if jump < self.max_jump else 0.0

    def update(self, boxes: Sequence[np.ndarray], index: int) -> list[int]:
        """Track ids for ``boxes`` (one per hand on frame ``index``)."""
        live = [t for t in self.tracks.values() if index - t.last_index <= self.max_missed_frames]
        self.tracks = {t.track_id: t for t in live}
        pairs = sorted(((self._closeness(np.asarray(box, float), track), i, track.track_id)
                        for i, box in enumerate(boxes) for track in live),
                       reverse=True)
        ids: list[int | None] = [None] * len(boxes)
        taken: set[int] = set()
        for closeness, i, track_id in pairs:
            if closeness <= 0 or ids[i] is not None or track_id in taken:
                continue
            ids[i] = track_id
            taken.add(track_id)
        for i, box in enumerate(boxes):
            if ids[i] is None:
                ids[i] = self._next_id
                self.tracks[self._next_id] = _Track(self._next_id, np.asarray(box, float),
                                                    index, index)
                self._next_id += 1
            track = self.tracks[ids[i]]
            track.box = np.asarray(box, float)
            track.last_index = index
        return [int(i) for i in ids]


# --------------------------------------------------------------------------- smoothing

class LabelSmoother:
    """Per tracked hand, a label that does not flicker.

    The classifier's probabilities are averaged over the last ``window_frames`` frames. The
    hand keeps its current label until another gesture's average beats the current one's by
    more than ``margin`` (hysteresis): a hand hovering between Thumb_Up 0.48 and None 0.52
    stays whatever it was.
    """

    def __init__(self, window_frames: int = 8, margin: float = 0.1) -> None:
        self.window_frames = max(1, window_frames)
        self.margin = margin
        self.history: dict[int, deque[tuple[int, np.ndarray]]] = {}
        self.current: dict[int, int] = {}

    def update(self, hand_id: int, probs: np.ndarray, index: int) -> tuple[str, float]:
        """Add this frame's probabilities; return the smoothed label and its mean score."""
        history = self.history.setdefault(hand_id, deque())
        history.append((index, np.asarray(probs, dtype=np.float64)))
        while history and index - history[0][0] >= self.window_frames:
            history.popleft()
        mean = np.mean([p for _, p in history], axis=0)
        best = int(np.argmax(mean))
        current = self.current.get(hand_id)
        if current is not None and mean[best] - mean[current] <= self.margin:
            best = current
        self.current[hand_id] = best
        return GESTURES[best], float(mean[best])

    def forget(self) -> None:
        """Drop every hand's history (after a scene cut)."""
        self.history.clear()
        self.current.clear()


# --------------------------------------------------------------------------- commands

@dataclass(frozen=True)
class CommandEvent:
    frame: int
    time_s: float
    hand: int
    side: str
    gesture: str
    command: str
    source: str = CLASSIFIER
    """Where the gesture label came from when the command fired (``classifier`` / ``rule``)."""

    def row(self) -> dict:
        return {"time_s": round(self.time_s, 2), "frame": self.frame, "hand": self.hand,
                "side": self.side, "gesture": self.gesture, "command": self.command,
                "source": self.source}


COMMAND_COLUMNS = ("time_s", "frame", "hand", "side", "gesture", "command", "source")


@dataclass
class _HandCommandState:
    label: str
    since: int
    fired: bool = False
    last_fired: int | None = None


class CommandMapper:
    """Debounced gesture -> command map.

    A hand fires the command mapped to its (smoothed) gesture once the gesture has been held
    for ``hold_frames`` frames. It fires once per hold: the hand must change gesture (to
    another gesture or to None) before the same command can fire again, and ``cooldown_frames``
    must have passed since that hand's last command. Each hand is debounced on its own.
    """

    def __init__(self, mapping: Mapping[str, str], hold_frames: int, cooldown_frames: int,
                 fps: float) -> None:
        unknown = sorted(set(mapping) - set(GESTURES))
        if unknown:
            raise ValueError(f"unknown gestures {unknown}; use {list(GESTURES)}")
        self.mapping = dict(mapping)
        self.hold_frames = max(0, hold_frames)
        self.cooldown_frames = max(0, cooldown_frames)
        self.fps = fps
        self.state: dict[int, _HandCommandState] = {}
        self.events: list[CommandEvent] = []

    def update(self, hand: int, label: str, index: int, side: str = "",
               source: str = CLASSIFIER) -> CommandEvent | None:
        """The label's ``source`` is only recorded: a label held across a change of source
        (classifier -> rule -> classifier) is one hold and fires once."""
        state = self.state.get(hand)
        if state is None or state.label != label:
            last = state.last_fired if state else None
            state = self.state[hand] = _HandCommandState(label, index, last_fired=last)
        command = self.mapping.get(label)
        if command is None or state.fired or index - state.since < self.hold_frames:
            return None
        if state.last_fired is not None and index - state.last_fired < self.cooldown_frames:
            return None
        state.fired, state.last_fired = True, index
        event = CommandEvent(index, index / self.fps, hand, side, label, command, source)
        self.events.append(event)
        return event


# --------------------------------------------------------------------------- timeline

@dataclass
class Segment:
    """A stretch of frames during which one hand held one (smoothed) gesture, from one
    source (the classifier, or the thumb rule)."""

    hand: int
    side: str
    gesture: str
    start: int
    end: int
    scores: list[float] = field(default_factory=list)
    fingers: list[int] = field(default_factory=list)
    source: str = CLASSIFIER

    def row(self, fps: float) -> dict:
        return {
            "hand": self.hand, "side": self.side, "gesture": self.gesture, "source": self.source,
            "start_s": round(self.start / fps, 2), "end_s": round((self.end + 1) / fps, 2),
            "duration_s": round((self.end + 1 - self.start) / fps, 2),
            "mean_score": round(float(np.mean(self.scores)), 3) if self.scores else None,
            "fingers": int(np.median(self.fingers)) if self.fingers else None,
            "start_frame": self.start, "end_frame": self.end,
        }


SEGMENT_COLUMNS = ("hand", "side", "gesture", "source", "start_s", "end_s", "duration_s",
                   "mean_score", "fingers", "start_frame", "end_frame")


class GestureTimeline:
    """Per hand, the list of gesture segments. A segment ends when the gesture or its source
    changes, or the hand is not seen for more than ``max_gap_frames`` frames."""

    def __init__(self, max_gap_frames: int) -> None:
        self.max_gap_frames = max_gap_frames
        self.segments: list[Segment] = []
        self.open: dict[int, Segment] = {}

    def update(self, hand: int, side: str, gesture: str, index: int, score: float,
               fingers: int | None = None, source: str = CLASSIFIER) -> None:
        segment = self.open.get(hand)
        if (segment is None or segment.gesture != gesture or segment.source != source
                or index - segment.end > self.max_gap_frames + 1):
            segment = Segment(hand, side, gesture, index, index, source=source)
            self.open[hand] = segment
            self.segments.append(segment)
        segment.end = index
        segment.scores.append(score)
        if fingers is not None:
            segment.fingers.append(fingers)

    def recent(self, hand: int, since: int) -> list[Segment]:
        """Segments of ``hand`` that end at or after frame ``since`` (for drawing)."""
        return [s for s in self.segments if s.hand == hand and s.end >= since]


# --------------------------------------------------------------------------- scene cuts

class SceneCutDetector:
    """Spots the cuts of an edited video, so that a hand in the new shot is not given the
    number (and the gesture history) of a hand that happened to be at the same place.

    Feed it a small grey copy of every frame (e.g. 64 x 36); a cut is a mean absolute
    difference to the previous one above ``threshold`` grey levels (0-255). A live camera
    has no cuts; set ``threshold`` to ``None`` to switch it off.
    """

    def __init__(self, threshold: float | None = 20.0) -> None:
        self.threshold = threshold
        self.previous: np.ndarray | None = None

    def update(self, small_grey: np.ndarray) -> bool:
        current = np.asarray(small_grey, dtype=np.float32)
        previous, self.previous = self.previous, current
        if self.threshold is None or previous is None or previous.shape != current.shape:
            return False
        return float(np.mean(np.abs(current - previous))) > self.threshold


# --------------------------------------------------------------------------- per-frame analysis

@dataclass
class HandState:
    """What the pipeline knows about one hand on the current frame."""

    hand: int
    side: str
    raw_label: str
    raw_score: float
    label: str
    score: float
    fingers: int | None
    box: np.ndarray
    command: CommandEvent | None = None
    source: str = CLASSIFIER
    """``rule`` when the classifier said None and ``ThumbRule`` gave the label."""


class GestureAnalytics:
    """Ties tracking, smoothing, the timeline and the commands together for one video.

    Feed it the hands of every frame (``update``); ask it for the tables at the end.
    """

    def __init__(self, fps: float, *, smoothing_seconds: float = 0.3,
                 max_missed_seconds: float = 0.5, hold_seconds: float = 0.5,
                 cooldown_seconds: float = 1.0, commands: Mapping[str, str] | None = None,
                 mirrored: bool = False, min_hand_seconds: float = 0.3,
                 label_margin: float = 0.1, thumb_rule: ThumbRule | None = None) -> None:
        self.fps = fps
        self.thumb_rule = thumb_rule
        self.mirrored = mirrored
        self.min_hand_frames = max(1, round(min_hand_seconds * fps))
        max_missed = max(1, round(max_missed_seconds * fps))
        self.tracker = HandTracker(max_missed_frames=max_missed)
        self.smoother = LabelSmoother(max(1, round(smoothing_seconds * fps)), label_margin)
        # A second smoother sees the classifier's probabilities with the thumb rule applied
        # (see ``_fallback``), with the same window and margin, so rule labels do not flicker.
        self.fallback_smoother = LabelSmoother(max(1, round(smoothing_seconds * fps)),
                                               label_margin)
        self.rule_votes: dict[int, tuple[str, int]] = {}
        """hand -> the thumb the rule last saw on it, and on which frame."""
        self.timeline = GestureTimeline(max_gap_frames=max_missed)
        self.commands = CommandMapper(commands or {}, round(hold_seconds * fps),
                                      round(cooldown_seconds * fps), fps)
        self.frames_seen: dict[int, int] = {}
        self.sides: dict[int, list[str]] = {}
        self.scene_cuts: list[int] = []

    def scene_cut(self, index: int) -> None:
        """A cut in an edited video: every hand so far is gone, the next ones are new."""
        self.scene_cuts.append(index)
        self.tracker.tracks.clear()
        self.smoother.forget()
        self.fallback_smoother.forget()
        self.rule_votes.clear()
        self.timeline.open.clear()

    def update(self, hands: Sequence[Hand], index: int,
               fingers: Sequence[int | None] | None = None) -> list[HandState]:
        fingers = list(fingers) if fingers is not None else [None] * len(hands)
        ids = self.tracker.update([h.box for h in hands], index)
        states = []
        for hand, hand_id, count in zip(hands, ids, fingers, strict=True):
            self.frames_seen[hand_id] = self.frames_seen.get(hand_id, 0) + 1
            self.sides.setdefault(hand_id, []).append(side_of(hand.handedness, self.mirrored))
            side = self.side(hand_id)                       # majority over the hand's life
            label, score = self.smoother.update(hand_id, hand.probs, index)
            label, score, source = self._fallback(hand, hand_id, index, label, score)
            self.timeline.update(hand_id, side, label, index, score, count, source)
            event = self.commands.update(hand_id, label, index, side, source)
            states.append(HandState(hand_id, side, hand.label, float(np.max(hand.probs)),
                                    label, score, count, hand.box, event, source))
        return states

    def _fallback(self, hand: Hand, hand_id: int, index: int, label: str,
                  score: float) -> tuple[str, float, str]:
        """The smoothed classifier label, or - only where that is None - a thumb label from
        the rule.

        On every frame where the classifier's top class is None and ``ThumbRule`` says
        Thumb_Up (Down), None's probability is moved to Thumb_Up (Down); the result is
        smoothed like the classifier's own probabilities. Where the classifier's smoothed
        label is None, this one is a thumb, and the last thumb the rule saw on the hand,
        within the smoothing window, is that one, the hand gets the thumb label with source
        ``rule``. A label other than None is never replaced, and a thumb held while the
        classifier drops to None and back keeps one label (one command).
        """
        if self.thumb_rule is None:
            return label, score, CLASSIFIER
        probs = np.asarray(hand.probs, dtype=np.float64).copy()
        vote = self.thumb_rule(hand.landmarks)
        if vote != NONE:
            self.rule_votes[hand_id] = (vote, index)
            if int(np.argmax(probs)) == GESTURES.index(NONE):
                probs[GESTURES.index(vote)] += probs[GESTURES.index(NONE)]
                probs[GESTURES.index(NONE)] = 0.0
        fallback, fallback_score = self.fallback_smoother.update(hand_id, probs, index)
        # Only the thumb the rule itself saw last, and lately: not one the smoother merely
        # remembers from the classifier while a hand turns from one gesture to another.
        last, voted = self.rule_votes.get(hand_id, (NONE, index))
        recent = last == fallback and index - voted < self.fallback_smoother.window_frames
        if label == NONE and fallback in (THUMB_UP, THUMB_DOWN) and recent:
            return fallback, fallback_score, RULE
        return label, score, CLASSIFIER

    # ---------------------------------------------------------------- results

    def side(self, hand: int) -> str:
        """The hand's side by majority over all its frames so far."""
        votes = self.sides.get(hand, [])
        return max(set(votes), key=votes.count) if votes else ""

    def reported_hands(self) -> list[int]:
        """Hands seen long enough to count (or that fired a command)."""
        commanded = {e.hand for e in self.commands.events}
        return sorted(h for h, n in self.frames_seen.items()
                      if n >= self.min_hand_frames or h in commanded)

    def segment_rows(self) -> list[dict]:
        hands = set(self.reported_hands())
        return [s.row(self.fps) for s in sorted(self.timeline.segments,
                                                key=lambda s: (s.start, s.hand))
                if s.hand in hands]

    def command_rows(self) -> list[dict]:
        return [e.row() for e in self.commands.events]

    def gesture_table(self) -> list[dict]:
        """One row per gesture: how many hands held it, for how long in all, commands fired."""
        hands = set(self.reported_hands())
        rows = []
        for gesture in GESTURES:
            segments = [s for s in self.timeline.segments
                        if s.gesture == gesture and s.hand in hands]
            if not segments:
                continue
            frames = sum(len(s.scores) for s in segments)
            rule_frames = sum(len(s.scores) for s in segments if s.source == RULE)
            rows.append({
                "gesture": gesture,
                "hands": len({s.hand for s in segments}),
                "hand_seconds": round(frames / self.fps, 1),
                "by_rule_s": round(rule_frames / self.fps, 1),
                "commands": sum(e.gesture == gesture for e in self.commands.events),
                "command": self.commands.mapping.get(gesture, ""),
            })
        return rows

    def hand_rows(self) -> list[dict]:
        rows = []
        for hand in self.reported_hands():
            segments = [s for s in self.timeline.segments if s.hand == hand]
            frames: dict[str, int] = {}
            for s in segments:
                frames[s.gesture] = frames.get(s.gesture, 0) + len(s.scores)
            main = max(frames, key=lambda g: (g != NONE, frames[g])) if frames else NONE
            rows.append({
                "hand": hand, "side": self.side(hand),
                "first_s": round(min(s.start for s in segments) / self.fps, 2),
                "last_s": round((max(s.end for s in segments) + 1) / self.fps, 2),
                "seen_s": round(self.frames_seen[hand] / self.fps, 2),
                "main_gesture": main,
                "gestures": " > ".join(_dedupe_run([s.gesture for s in segments])),
                "by_rule_s": round(sum(len(s.scores) for s in segments if s.source == RULE)
                                   / self.fps, 2),
                "commands": sum(e.hand == hand for e in self.commands.events),
            })
        return rows


def _dedupe_run(labels: Sequence[str]) -> list[str]:
    """``[a, a, b, a]`` -> ``[a, b, a]``."""
    return [label for i, label in enumerate(labels) if i == 0 or labels[i - 1] != label]
