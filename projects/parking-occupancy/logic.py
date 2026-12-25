"""Parking-slot occupancy: pure, model-free logic (unit-tested in tests/test_parking_occupancy.py).

Four steps per frame:

1. :func:`coverage_matrix` - for every (vehicle, slot) pair, the fraction of the slot's area
   covered by the vehicle's mask (or by its box, rotated or upright, when the model gives no
   masks);
2. :func:`anchor_matrix` - which slots each vehicle may occupy at all: those that contain its
   ground point (by default the bottom-centre of its box), within a small tolerance. Seen from
   an elevated, oblique camera a car's body hides part of the bays behind and beside it; the
   ground point is where it actually stands;
3. :func:`slot_scores` - one score per slot: the coverage by the vehicles allowed there, each
   vehicle counted for one slot only (the one it covers most);
4. :class:`OccupancyMonitor` - hysteresis on the score plus a leaky evidence counter, so a car
   driving across a bay or a detection missed for a few frames does not flip the state; it
   also keeps the statistics (occupied share, changes, events, free-count time series).

When the camera moves (``motion.py``), :func:`moved_regions` first carries the slots drawn on the
reference frame over to the current one; a slot that has left the picture keeps its state.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
import supervision as sv
from supervision.config import ORIENTED_BOX_COORDINATES

CORNERS = ORIENTED_BOX_COORDINATES
"""``detections.data`` key of rotated boxes: ``(N, 4, 2)`` pixel corners (``backend.py``)."""


@dataclass(frozen=True)
class SlotRegion:
    """One parking slot rasterised once per video: a boolean mask over its bounding box."""

    name: str
    polygon: np.ndarray
    """``(N, 2)`` int32 pixel coordinates."""
    x0: int
    y0: int
    x1: int
    y1: int
    mask: np.ndarray
    """Boolean mask of shape ``(y1 - y0, x1 - x0)``: True inside the polygon."""

    @property
    def area(self) -> int:
        return int(self.mask.sum())

    @classmethod
    def from_polygon(cls, name: str, polygon: np.ndarray,
                     resolution_wh: tuple[int, int]) -> SlotRegion:
        width, height = resolution_wh
        points = np.asarray(polygon, dtype=np.int32).reshape(-1, 2)
        x0, y0 = np.clip(points.min(axis=0), 0, [width - 1, height - 1])
        x1, y1 = np.clip(points.max(axis=0) + 1, 1, [width, height])
        mask = np.zeros((int(y1 - y0), int(x1 - x0)), dtype=np.uint8)
        cv2.fillPoly(mask, [(points - [x0, y0]).astype(np.int32)], 1)
        if not mask.any():
            raise ValueError(f"slot {name!r} has no area inside the frame")
        return cls(name, points, int(x0), int(y0), int(x1), int(y1), mask.astype(bool))


def visible_share(polygon: np.ndarray, resolution_wh: tuple[int, int]) -> float:
    """Share of a convex polygon's area that lies inside the frame (0-1)."""
    points = cv2.convexHull(np.asarray(polygon, dtype=np.float32).reshape(-1, 2))
    area = cv2.contourArea(points)
    if area <= 0:
        return 0.0
    width, height = resolution_wh
    frame = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
    inside, _ = cv2.intersectConvexConvex(points, frame)
    return min(1.0, max(0.0, float(inside)) / area)


def moved_regions(
    names: Sequence[str],
    polygons: Sequence[np.ndarray],
    to_frame: np.ndarray,
    resolution_wh: tuple[int, int],
    min_visible: float = 0.6,
) -> tuple[list[SlotRegion], np.ndarray]:
    """Slots drawn on the reference frame, where they are in the current one.

    ``to_frame`` is the 3x3 homography from reference to current pixels. Returns the regions of
    the slots that are still in the picture and a boolean per slot saying which those are: a
    slot with less than ``min_visible`` of its area inside the frame is left out.
    """
    regions: list[SlotRegion] = []
    seen = np.zeros(len(names), dtype=bool)
    for s, (name, polygon) in enumerate(zip(names, polygons, strict=True)):
        points = np.asarray(polygon, dtype=np.float64).reshape(-1, 1, 2)
        moved = cv2.perspectiveTransform(points, to_frame).reshape(-1, 2)
        if visible_share(moved, resolution_wh) < min_visible:
            continue
        regions.append(SlotRegion.from_polygon(name, np.rint(moved), resolution_wh))
        seen[s] = True
    return regions, seen


def coverage_matrix(detections: sv.Detections, slots: Sequence[SlotRegion]) -> np.ndarray:
    """``(V, S)`` array: share of slot ``s``'s area covered by vehicle ``v`` (0-1).

    Uses the instance masks when present, otherwise the rotated boxes (``CORNERS``), otherwise
    the upright ones.
    """
    coverage = np.zeros((len(detections), len(slots)), dtype=float)
    if len(detections) == 0 or not slots:
        return coverage
    masks = detections.mask
    corners = detections.data.get(CORNERS)
    boxes = np.asarray(detections.xyxy, dtype=float)
    for s, slot in enumerate(slots):
        area = slot.area
        # Only vehicles whose box reaches the slot's bounding box can cover it.
        near = np.flatnonzero(
            (boxes[:, 0] < slot.x1) & (boxes[:, 2] > slot.x0)
            & (boxes[:, 1] < slot.y1) & (boxes[:, 3] > slot.y0)
        )
        for v in near:
            if masks is not None:
                crop = masks[v, slot.y0:slot.y1, slot.x0:slot.x1]
            elif corners is not None:
                crop = _corner_crop(corners[v], slot)
            else:
                crop = _box_crop(boxes[v], slot)
            coverage[v, s] = np.count_nonzero(crop & slot.mask) / area
    return coverage


def _box_crop(box: np.ndarray, slot: SlotRegion) -> np.ndarray:
    """The part of an axis-aligned box that falls inside the slot's bounding box, as a mask."""
    height, width = slot.mask.shape
    crop = np.zeros((height, width), dtype=bool)
    x0 = int(np.clip(np.floor(box[0]) - slot.x0, 0, width))
    x1 = int(np.clip(np.ceil(box[2]) - slot.x0, 0, width))
    y0 = int(np.clip(np.floor(box[1]) - slot.y0, 0, height))
    y1 = int(np.clip(np.ceil(box[3]) - slot.y0, 0, height))
    crop[y0:y1, x0:x1] = True
    return crop


def _corner_crop(corners: np.ndarray, slot: SlotRegion) -> np.ndarray:
    """The part of a rotated box ``(4, 2)`` inside the slot's bounding box, as a mask."""
    crop = np.zeros(slot.mask.shape, dtype=np.uint8)
    points = np.asarray(corners, dtype=float).reshape(-1, 2) - [slot.x0, slot.y0]
    cv2.fillPoly(crop, [np.rint(points).astype(np.int32)], 1)
    return crop.astype(bool)


def anchor_matrix(
    points: np.ndarray, slots: Sequence[SlotRegion], tolerance: float = 0.0
) -> np.ndarray:
    """``(V, S)`` booleans: vehicle ``v``'s anchor point lies in slot ``s``.

    ``points`` is ``(V, 2)`` pixel coordinates; a point up to ``tolerance`` pixels outside the
    outline still counts (a car parked with its bumper just over the line).
    """
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    inside = np.zeros((len(points), len(slots)), dtype=bool)
    for s, slot in enumerate(slots):
        contour = slot.polygon.reshape(-1, 1, 2).astype(np.float32)
        low = slot.polygon.min(axis=0) - tolerance
        high = slot.polygon.max(axis=0) + tolerance
        # Only points in the slot's (enlarged) bounding box can be close enough.
        for v in np.flatnonzero(((points >= low) & (points <= high)).all(axis=1)):
            x, y = points[v]
            distance = cv2.pointPolygonTest(contour, (float(x), float(y)), measureDist=True)
            inside[v, s] = distance >= -tolerance
    return inside


def slot_scores(
    coverage: np.ndarray, eligible: np.ndarray | None = None, exclusive: bool = True
) -> np.ndarray:
    """Occupancy score per slot (0-1) from a :func:`coverage_matrix`.

    ``eligible`` (same shape, booleans, e.g. from :func:`anchor_matrix`) restricts which slots
    each vehicle may count for; ``None`` allows all. With ``exclusive`` every vehicle then
    contributes only to the allowed slot it covers the largest share of. Contributions of
    several vehicles add up (two half-detections of one car), capped at 1.
    """
    vehicles, slots = coverage.shape
    if vehicles == 0 or slots == 0:
        return np.zeros(slots, dtype=float)
    if eligible is not None:
        coverage = np.where(eligible, coverage, 0.0)
    if exclusive:
        best = coverage.argmax(axis=1)
        kept = np.zeros_like(coverage)
        rows = np.arange(vehicles)
        kept[rows, best] = coverage[rows, best]
        coverage = kept
    return np.minimum(coverage.sum(axis=0), 1.0)


# --- rotated boxes (copied from projects/near-miss/logic.py; projects do not import each
# --- other) ---------------------------------------------------------------------------------


def order_corners(corners: np.ndarray) -> np.ndarray:
    """Corners ``(..., 4, 2)`` sorted counter-clockwise around their centre, so consecutive
    points share a side whatever order they came in."""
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
    comes out twice, once per class ("small vehicle" and "large vehicle").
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


# --- state over time ------------------------------------------------------------------------


class OccupancyMonitor:
    """Turns noisy per-frame scores into stable slot states, and keeps the statistics.

    Hysteresis: a free slot needs a score of at least ``occupied_threshold`` to count as
    occupied in a frame; an occupied one stays occupied until its score drops below
    ``free_threshold``.

    Debounce: each slot keeps an evidence counter that grows by one in every frame whose raw
    decision disagrees with the current state and shrinks by one in every frame that agrees.
    The state flips only when the counter reaches ``occupy_frames`` (free -> occupied) or
    ``release_frames`` (occupied -> free). Because the counter leaks instead of resetting, a
    parked car the model misses every few frames still accumulates evidence, while a car that
    only drives across a bay for less than ``occupy_frames`` never occupies it.

    The very first frame sets the initial states directly, without debounce.

    Counts are in frames of the video clock: when ``frame_index`` jumps (a live source that
    skipped frames while the model was busy), a frame counts for the frames it stands for.
    """

    def __init__(
        self,
        names: Sequence[str],
        *,
        fps: float,
        occupied_threshold: float = 0.4,
        free_threshold: float = 0.25,
        occupy_frames: int = 30,
        release_frames: int = 30,
        timeline_every: int = 30,
    ) -> None:
        if not 0.0 <= free_threshold <= occupied_threshold <= 1.0:
            raise ValueError("need 0 <= free_threshold <= occupied_threshold <= 1")
        if len(set(names)) != len(names):
            raise ValueError("slot names must be unique")
        self.names = list(names)
        self.fps = float(fps)
        self.occupied_threshold = occupied_threshold
        self.free_threshold = free_threshold
        self.occupy_frames = max(1, int(occupy_frames))
        self.release_frames = max(1, int(release_frames))
        self.timeline_every = max(1, int(timeline_every))

        count = len(self.names)
        self.state = np.zeros(count, dtype=bool)
        self.initial = np.zeros(count, dtype=bool)
        self.evidence = np.zeros(count, dtype=int)
        self.frames_occupied = np.zeros(count, dtype=int)
        self.changes = np.zeros(count, dtype=int)
        self.frames = 0
        """Frames processed."""
        self.span = 0
        """Frames of the video clock covered so far (more than ``frames`` on a live source)."""
        self._last_index = -1
        self._next_timeline = 0
        self.events: list[dict] = []
        self.timeline: list[dict] = []

    @property
    def occupied_count(self) -> int:
        return int(self.state.sum())

    @property
    def free_count(self) -> int:
        return len(self.names) - self.occupied_count

    def raw_states(self, scores: np.ndarray) -> np.ndarray:
        """This frame's undebounced decision, with hysteresis around the current state."""
        scores = np.asarray(scores, dtype=float)
        threshold = np.where(self.state, self.free_threshold, self.occupied_threshold)
        return scores >= threshold

    def update(self, scores: np.ndarray, frame_index: int | None = None,
               seen: np.ndarray | None = None) -> np.ndarray:
        """Feed one frame of slot scores; return the (smoothed) occupied state per slot.

        ``seen`` (booleans per slot, ``None`` = all) marks the slots this frame says anything
        about; the others, out of the picture, keep their state and their evidence.
        """
        scores = np.asarray(scores, dtype=float)
        if scores.shape != self.state.shape:
            raise ValueError(f"expected {len(self.names)} scores, got {scores.shape}")
        index = self._last_index + 1 if frame_index is None else int(frame_index)
        step = 1 if self.frames == 0 else max(1, index - self._last_index)
        self._last_index = index

        if self.frames == 0:
            self.state = scores >= self.occupied_threshold
            self.initial = self.state.copy()
        else:
            raw = self.raw_states(scores)
            disagree = raw != self.state
            evidence = np.where(disagree, self.evidence + step,
                                np.maximum(self.evidence - step, 0))
            if seen is not None:
                disagree &= seen
                evidence = np.where(seen, evidence, self.evidence)
            self.evidence = evidence
            needed = np.where(self.state, self.release_frames, self.occupy_frames)
            flip = disagree & (self.evidence >= needed)
            for s in np.flatnonzero(flip):
                self.state[s] = not self.state[s]
                self.evidence[s] = 0
                self.changes[s] += 1
                self.events.append({
                    "frame": index,
                    "time_s": round(index / self.fps, 2),
                    "slot": self.names[s],
                    "state": "occupied" if self.state[s] else "free",
                })

        self.frames_occupied += self.state * step
        self.span += step
        if index >= self._next_timeline:
            self._next_timeline = index + self.timeline_every
            self.timeline.append({
                "time_s": round(index / self.fps, 2),
                "free": self.free_count,
                "occupied": self.occupied_count,
            })
        self.frames += 1
        return self.state.copy()

    def occupied_ratio(self) -> np.ndarray:
        """Share of the time (frames of the video clock) each slot was occupied (0-1)."""
        return self.frames_occupied / max(1, self.span)

    def table(self) -> list[dict]:
        """One row per slot plus a TOTAL row."""
        ratio = self.occupied_ratio()
        rows = [
            {
                "slot": name,
                "initial": _word(self.initial[s]),
                "final": _word(self.state[s]),
                "changes": int(self.changes[s]),
                "occupied_ratio": round(float(ratio[s]), 3),
            }
            for s, name in enumerate(self.names)
        ]
        rows.append({
            "slot": "TOTAL",
            "initial": f"{int(self.initial.sum())}/{len(self.names)} occupied",
            "final": f"{self.occupied_count}/{len(self.names)} occupied",
            "changes": int(self.changes.sum()),
            "occupied_ratio": round(float(ratio.mean()) if len(ratio) else 0.0, 3),
        })
        return rows

    def summary(self) -> dict:
        ratio = self.occupied_ratio()
        return {
            "slots_total": len(self.names),
            "final": {"free": self.free_count, "occupied": self.occupied_count},
            "mean_occupancy": round(float(ratio.mean()) if len(ratio) else 0.0, 3),
            "per_slot": {
                name: {
                    "occupied_ratio": round(float(ratio[s]), 3),
                    "initial_state": _word(self.initial[s]),
                    "final_state": _word(self.state[s]),
                    "state_changes": int(self.changes[s]),
                }
                for s, name in enumerate(self.names)
            },
            "events": self.events,
            "free_timeline": self.timeline,
        }


def _word(occupied: bool) -> str:
    return "occupied" if occupied else "free"
