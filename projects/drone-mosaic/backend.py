"""Ultralytics YOLO oriented-box detection as a ``core.models`` backend.

Copied from ``projects/aerial-counting/backend.py`` (and the rotated-box helpers it imports
from ``projects/aerial-counting/logic.py``: ``order_corners``, ``polygon_area``,
``rotated_iou``, ``drop_rotated_duplicates``), because a project never imports from another
project's folder. The behaviour is the same, so the two registrations of ``yolo-obb`` are
interchangeable when both projects are loaded in one process (the all-in-one app, the tests).

Checkpoints: ``yolo26n-obb.pt`` (default), ``yolo26s-obb.pt`` ... trained by Ultralytics on
DOTA v1 at 1024 px: 15 classes of objects photographed straight down from aircraft and
satellites (..., large vehicle, small vehicle, ...).
"""

from __future__ import annotations

import cv2
import numpy as np
import supervision as sv
from supervision.config import CLASS_NAME_DATA_FIELD, ORIENTED_BOX_COORDINATES

from core.models import register_backend
from core.models.yolo_seg import YoloSegmenter

CORNERS = ORIENTED_BOX_COORDINATES
"""Key of ``sv.Detections.data`` holding the ``(N, 4, 2)`` rotated-box corners."""


def order_corners(corners: np.ndarray) -> np.ndarray:
    """Corners ``(..., 4, 2)`` sorted counter-clockwise around their centre."""
    corners = np.asarray(corners, dtype=float)
    centre = corners.mean(axis=-2, keepdims=True)
    angles = np.arctan2(corners[..., 1] - centre[..., 1], corners[..., 0] - centre[..., 0])
    order = np.argsort(angles, axis=-1)
    return np.take_along_axis(corners, order[..., None], axis=-2)


def polygon_area(corners: np.ndarray) -> np.ndarray:
    """Area of each box ``(N, 4, 2)`` (shoelace formula on the ordered corners)."""
    boxes = order_corners(np.asarray(corners, dtype=float).reshape(-1, 4, 2))
    x, y = boxes[..., 0], boxes[..., 1]
    return 0.5 * np.abs(np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1))


def rotated_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two rotated boxes ``(4, 2)``."""
    a = order_corners(a).astype(np.float32)
    b = order_corners(b).astype(np.float32)
    area_a, area_b = float(polygon_area(a)[0]), float(polygon_area(b)[0])
    if area_a <= 0 or area_b <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(a, b)
    inter = max(0.0, float(inter))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def drop_rotated_duplicates(detections: sv.Detections, iou_threshold: float) -> sv.Detections:
    """Class-agnostic suppression on rotated boxes: keep the most confident of each group of
    boxes overlapping by more than ``iou_threshold``. Order of survivors is preserved.

    YOLO26 checkpoints are end-to-end (no NMS at inference), and now and then the same vehicle
    comes out twice, once per class.
    """
    if len(detections) < 2 or CORNERS not in detections.data:
        return detections
    corners = np.asarray(detections.data[CORNERS], dtype=float)
    confidence = detections.confidence
    order = np.arange(len(detections)) if confidence is None else np.argsort(-confidence)
    envelope_iou = sv.box_iou_batch(detections.xyxy, detections.xyxy)
    kept: list[int] = []
    for index in order:
        if all(envelope_iou[index, other] == 0
               or rotated_iou(corners[index], corners[other]) <= iou_threshold
               for other in kept):
            kept.append(int(index))
    if len(kept) == len(detections):
        return detections
    return detections[np.array(sorted(kept))]


@register_backend("yolo-obb")
class YoloObb(YoloSegmenter):
    """Wraps an Ultralytics ``*-obb`` checkpoint.

    Returns boxes without masks: ``xyxy`` is the upright envelope of each rotated box (what
    ``core.tracking.Tracker`` works on) and the four rotated corners are in
    ``detections.data["xyxyxyxy"]`` as an ``(N, 4, 2)`` float array.
    """

    task = "obb"
    weights_hint = "-obb.pt"

    def predict(self, frame: np.ndarray) -> sv.Detections:
        detections = sv.Detections.from_ultralytics(self._infer(frame))
        # The per-frame class names would go stale once the tracker votes on the class.
        detections.data.pop(CLASS_NAME_DATA_FIELD, None)
        if len(detections) == 0 or CORNERS not in detections.data:
            detections.data[CORNERS] = np.zeros((len(detections), 4, 2), dtype=np.float32)
        else:
            detections.data[CORNERS] = np.asarray(detections.data[CORNERS], dtype=np.float32)
        if self.config.duplicate_iou is not None:
            detections = drop_rotated_duplicates(detections, self.config.duplicate_iou)
        return detections
