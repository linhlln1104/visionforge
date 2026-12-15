"""Traffic violations: the decisions, without a model.

* :func:`read_head` - which lamp of a signal head is lit, from the pixels of a box the user
  drew around the head (no model: the brightest *coloured* third of the housing).
* :class:`SignalTracker` - turns those per-frame readings into a confirmed signal state with
  the time it started, and says when a head has been unreadable for too long.
* :func:`red_light_verdict` - what a stop-line crossing means for the state of its head.
* :class:`WrongWayMonitor` - a tracked vehicle moving against a lane's allowed direction.
* :class:`NoStoppingZone` - a vehicle standing in a zone, decided per *zone* (any stationary
  vehicle box in it), not per track id, with hysteresis.
* :class:`Schedule` - the days and hours a rule applies.

Everything here works on plain numbers and arrays, and on frame indices (``frame / fps`` is
the video time, also on a live source that skips frames), so it is unit-tested with
synthetic data in ``tests/test_traffic_violations.py``.
"""

from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np

LAMPS: tuple[str, str, str] = ("red", "amber", "green")
"""Lamps of a three-lamp head, from the top (vertical) or from the left (horizontal)."""
STATES: tuple[str, ...] = ("unknown", "green", "amber", "red")
LEVEL = {state: index for index, state in enumerate(STATES)}
"""A number per state for charts: unknown 0, green 1, amber 2, red 3."""


# --------------------------------------------------------------------------- reading a head


@dataclass(frozen=True)
class Reading:
    """One look at a signal head."""

    state: str
    """``red``, ``amber``, ``green`` or ``unknown`` (too small, or no lamp clearly lit)."""
    scores: tuple[float, float, float]
    """Brightness of colour in each third (0-255): mean of the brightest quarter of
    ``V * S / 255`` in HSV, so a lit lamp scores high and a sunlit grey housing does not."""
    margin: float
    """Best score minus the second best."""


def lamp_scores(crop: np.ndarray, layout: str = "vertical") -> tuple[float, float, float]:
    """Coloured brightness of the three thirds of a head crop (BGR), red lamp first."""
    if crop.ndim != 3 or crop.shape[0] < 3 or crop.shape[1] < 1:
        return (0.0, 0.0, 0.0)
    if layout == "horizontal":
        crop = np.ascontiguousarray(np.rot90(crop, k=-1))  # left lamp to the top
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lit = hsv[..., 2].astype(np.float32) * (hsv[..., 1].astype(np.float32) / 255.0)
    scores = []
    for rows in np.array_split(np.arange(lit.shape[0]), 3):
        values = lit[rows[0]:rows[-1] + 1].ravel()
        keep = max(1, len(values) // 4)
        scores.append(float(np.partition(values, len(values) - keep)[-keep:].mean()))
    return scores[0], scores[1], scores[2]


def read_head(crop: np.ndarray, *, layout: str = "vertical", min_margin: float = 25.0,
              min_width: int = 11) -> Reading:
    """Which lamp of one head is lit.

    The crop is the head's housing as drawn in the config. It is split in three along its
    long side; the third with the most coloured brightness is the lit lamp when it beats the
    second by ``min_margin``. The colour is taken from the lamp's **position**, not its hue:
    on a 12 px head the hue of a red lamp is often blue or purple after video compression,
    while its position is unambiguous. A head narrower than ``min_width`` pixels (its short
    side) reads ``unknown``: at 9-10 px the lamps blur into each other.
    """
    scores = lamp_scores(crop, layout)
    short_side = min(crop.shape[:2]) if crop.ndim == 3 else 0
    ordered = sorted(scores, reverse=True)
    margin = ordered[0] - ordered[1]
    if short_side < min_width or margin < min_margin:
        return Reading("unknown", scores, margin)
    return Reading(LAMPS[int(np.argmax(scores))], scores, margin)


def crop_box(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """``frame[y0:y1, x0:x1]`` with the box clipped to the frame (empty if outside)."""
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = box
    x0, x1 = max(0, min(x0, width)), max(0, min(x1, width))
    y0, y1 = max(0, min(y0, height)), max(0, min(y1, height))
    return frame[y0:y1, x0:x1]


# --------------------------------------------------------------------------- signal state


@dataclass
class SignalTracker:
    """The confirmed state of one head over time.

    A new colour is accepted once it has been read for ``confirm_s`` (counted in video time
    from the first reading, so it also works when frames are skipped); a single odd frame
    never changes the state. ``unknown`` readings keep the last state for up to
    ``unknown_after_s`` (a truck passing in front, a compression smear), then the state is
    ``unknown`` too. A decision should use :meth:`state_at`, which also says ``unknown``
    when the last reading that agreed is older than ``max_age_s``: a red light is never
    assumed from a stale reading.
    """

    fps: float
    confirm_s: float = 0.1
    unknown_after_s: float = 1.0
    state: str = "unknown"
    since: int = 0
    """Frame at which the current state started (its first reading)."""
    changes: list[tuple[int, str]] = field(default_factory=list)
    _candidate: str | None = None
    _candidate_from: int = 0
    _last_known: int | None = None
    _last_agree: int | None = None

    def update(self, reading: str, frame: int) -> str | None:
        """Feed this frame's reading; return the new state when it changes, else None."""
        if reading == "unknown":
            self._candidate = None
            if self.state != "unknown" and self._last_known is not None \
                    and (frame - self._last_known) / self.fps > self.unknown_after_s:
                return self._change("unknown", self._last_known + 1)
            return None
        self._last_known = frame
        if reading == self.state:
            self._candidate = None
            self._last_agree = frame
            return None
        if reading != self._candidate:
            self._candidate, self._candidate_from = reading, frame
        if (frame - self._candidate_from) / self.fps >= self.confirm_s - 1e-9:
            self._last_agree = frame
            return self._change(reading, self._candidate_from)
        return None

    def _change(self, state: str, since: int) -> str:
        self.state, self.since = state, since
        self._candidate = None
        self.changes.append((since, state))
        return state

    def seconds_in_state(self, frame: int) -> float:
        return max(0.0, (frame - self.since) / self.fps)

    def state_at(self, frame: int, max_age_s: float = 0.2) -> str:
        """The state for a decision on ``frame``: ``unknown`` unless a reading of the
        current state is at most ``max_age_s`` old and no other colour is being read (a
        change waiting for confirmation)."""
        if self.state == "unknown" or self._last_agree is None or self._candidate is not None \
                or (frame - self._last_agree) / self.fps > max_age_s:
            return "unknown"
        return self.state


def red_light_verdict(state: str, seconds_red: float, grace_s: float) -> str:
    """What a stop-line crossing means for its head's state.

    ``violation``: red for longer than ``grace_s`` (a vehicle already at the line when the
    light turned red is not judged); ``grace``: red, but only just; ``unknown``: the head
    could not be read, so nothing is decided; ``ok``: green or amber.
    """
    if state == "red":
        return "violation" if seconds_red > grace_s else "grace"
    if state == "unknown":
        return "unknown"
    return "ok"


# --------------------------------------------------------------------------- geometry


def inside(polygon: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Which ``(N, 2)`` points lie inside (or on) ``polygon`` (``(M, 2)`` pixels)."""
    shape = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
    return np.array([cv2.pointPolygonTest(shape, (float(x), float(y)), False) >= 0
                     for x, y in np.asarray(points, dtype=float).reshape(-1, 2)], dtype=bool)


def bottom_centres(boxes: np.ndarray) -> np.ndarray:
    """Where each ``x0, y0, x1, y1`` box touches the road."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], axis=1)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix ``(len(a), len(b))`` of two sets of ``x0, y0, x1, y1`` boxes."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    overlap = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return overlap / np.maximum(area_a[:, None] + area_b[None, :] - overlap, 1e-9)


# --------------------------------------------------------------------------- wrong way


@dataclass(frozen=True)
class WrongWayAlert:
    track_id: int
    frame: int
    against_s: float
    speed_px_s: float
    cosine: float
    """Cosine between the vehicle's motion and the allowed direction (-1 = straight against)."""


class WrongWayMonitor:
    """Tracked vehicles moving against a lane's allowed direction.

    Each track's anchor (bottom centre) is followed; its motion is measured over the last
    ``window_s``. A vehicle is "against" on a frame when it is inside the lane, moves at
    least ``min_speed`` px/s and the cosine between its motion and ``allowed`` is at most
    ``max_cosine``. After ``min_seconds`` against (gaps up to ``gap_s`` are bridged) it is
    reported, once per track.
    """

    def __init__(self, lane: np.ndarray, allowed: tuple[float, float], fps: float, *,
                 min_seconds: float = 1.0, window_s: float = 0.5, min_speed: float = 20.0,
                 max_cosine: float = -0.5, gap_s: float = 0.3) -> None:
        direction = np.asarray(allowed, dtype=float)
        if np.linalg.norm(direction) == 0:
            raise ValueError("the allowed direction must not be (0, 0)")
        self.lane = np.asarray(lane, dtype=float)
        self.allowed = direction / np.linalg.norm(direction)
        self.fps = fps
        self.min_seconds, self.window_s, self.min_speed = min_seconds, window_s, min_speed
        self.max_cosine, self.gap_s = max_cosine, gap_s
        self._paths: dict[int, deque[tuple[int, float, float]]] = {}
        self._against: dict[int, tuple[int, int]] = {}   # id -> (first frame, last frame)
        self._last_seen: dict[int, int] = {}
        self.reported: set[int] = set()
        self.against_now: set[int] = set()

    def update(self, track_ids, anchors: np.ndarray, frame: int) -> list[WrongWayAlert]:
        alerts = []
        anchors = np.asarray(anchors, dtype=float).reshape(-1, 2)
        in_lane = inside(self.lane, anchors) if len(anchors) else np.zeros(0, bool)
        window = self.window_s * self.fps
        self.against_now = set()
        for track_id, (x, y), lane_hit in zip(track_ids, anchors, in_lane, strict=True):
            track_id = int(track_id)
            path = self._paths.setdefault(track_id, deque())
            path.append((frame, float(x), float(y)))
            while len(path) > 1 and frame - path[1][0] >= window:
                path.popleft()
            self._last_seen[track_id] = frame
            first_frame, fx, fy = path[0]
            elapsed = (frame - first_frame) / self.fps
            if elapsed < self.window_s * 0.5:
                continue
            motion = np.array([x - fx, y - fy])
            speed = float(np.linalg.norm(motion)) / elapsed
            cosine = float(motion @ self.allowed / (np.linalg.norm(motion) + 1e-9))
            against = bool(lane_hit) and speed >= self.min_speed and cosine <= self.max_cosine
            if not against:
                span = self._against.get(track_id)
                if span is not None and (frame - span[1]) / self.fps > self.gap_s:
                    del self._against[track_id]
                continue
            self.against_now.add(track_id)
            start, last = self._against.get(track_id, (frame, frame))
            if (frame - last) / self.fps > self.gap_s:  # lost for longer than a gap
                start = frame
            self._against[track_id] = (start, frame)
            against_s = (frame - start) / self.fps
            if against_s >= self.min_seconds and track_id not in self.reported:
                self.reported.add(track_id)
                alerts.append(WrongWayAlert(track_id, frame, round(against_s, 2),
                                            round(speed, 1), round(cosine, 3)))
        for track_id in [t for t, last in self._last_seen.items() if frame - last > 2 * self.fps]:
            self._paths.pop(track_id, None)        # bounded memory on a live stream
            self._against.pop(track_id, None)
            del self._last_seen[track_id]
        return alerts


# --------------------------------------------------------------------------- no stopping


@dataclass(frozen=True)
class ZoneChange:
    kind: str
    """``start`` (stopped long enough: a violation) or ``end`` (the zone is clear again)."""
    frame: int
    stopped_s: float
    vehicles: int
    box: tuple[float, float, float, float] | None
    reason: str = ""


class NoStoppingZone:
    """A no-stopping zone, decided per zone rather than per vehicle.

    Tracker ids are no use here: a car standing in a zone while traffic passes in front of
    it is hidden again and again, and comes back with a new id each time. So the zone looks
    at boxes only: a box (anchor inside the zone) is **stationary** when a box from
    ``still_window_s`` earlier overlaps it by ``still_iou`` (a car moving at walking pace
    already fails that). The zone is **stopped** while it holds a stationary box; short gaps
    (up to ``clear_seconds``) do not end it. After ``stop_seconds`` stopped, a ``start``
    change is reported; once the zone has been free for ``clear_seconds`` (or the rule's
    schedule ends), an ``end``.
    """

    def __init__(self, polygon: np.ndarray, fps: float, *, stop_seconds: float = 5.0,
                 clear_seconds: float = 2.0, still_window_s: float = 1.0,
                 still_iou: float = 0.6) -> None:
        self.polygon = np.asarray(polygon, dtype=float)
        self.fps = fps
        self.stop_seconds, self.clear_seconds = stop_seconds, clear_seconds
        self.still_window_s, self.still_iou = still_window_s, still_iou
        self._history: deque[tuple[int, np.ndarray]] = deque()
        self.stopped_from: int | None = None
        self.last_stopped: int | None = None
        self.alarm = False
        self.stationary = np.zeros((0, 4))

    def seconds_stopped(self, frame: int) -> float:
        return 0.0 if self.stopped_from is None else (frame - self.stopped_from) / self.fps

    def update(self, boxes: np.ndarray, frame: int, active: bool = True) -> list[ZoneChange]:
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        if len(boxes):
            boxes = boxes[inside(self.polygon, bottom_centres(boxes))]
        window = self.still_window_s * self.fps
        reference = None
        for past_frame, past in self._history:  # the newest entry at least a window old
            if frame - past_frame >= window:
                reference = past
            else:
                break
        self._history.append((frame, boxes))
        while len(self._history) > 1 and frame - self._history[1][0] >= window:
            self._history.popleft()
        if reference is not None and len(boxes) and len(reference):
            self.stationary = boxes[box_iou(boxes, reference).max(axis=1) >= self.still_iou]
        else:
            self.stationary = np.zeros((0, 4))

        changes: list[ZoneChange] = []
        if not active:
            if self.alarm:
                changes.append(self._end(frame, "schedule"))
            self.stopped_from = self.last_stopped = None
            return changes
        if len(self.stationary):
            if self.stopped_from is None:
                self.stopped_from = max(0, frame - round(window))
            self.last_stopped = frame
            stopped = self.seconds_stopped(frame)
            if not self.alarm and stopped >= self.stop_seconds:
                self.alarm = True
                x0, y0 = self.stationary[:, :2].min(axis=0)
                x1, y1 = self.stationary[:, 2:].max(axis=0)
                changes.append(ZoneChange("start", frame, round(stopped, 2),
                                          len(self.stationary),
                                          (float(x0), float(y0), float(x1), float(y1))))
        elif self.last_stopped is not None \
                and (frame - self.last_stopped) / self.fps >= self.clear_seconds:
            if self.alarm:
                changes.append(self._end(frame, "clear"))
            self.stopped_from = self.last_stopped = None
        return changes

    def _end(self, frame: int, reason: str) -> ZoneChange:
        last = self.last_stopped if self.last_stopped is not None else frame
        stopped = 0.0 if self.stopped_from is None else (last - self.stopped_from) / self.fps
        self.alarm = False
        return ZoneChange("end", frame, round(stopped, 2), 0, None, reason)


# --------------------------------------------------------------------------- schedule

DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_HOURS = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})\s*$")


def parse_hours(text: str) -> tuple[int, int]:
    """``"07:00-19:00"`` -> minutes ``(420, 1140)``; ``"22:00-06:00"`` runs over midnight,
    ``"00:00-24:00"`` is the whole day."""
    match = _HOURS.match(text)
    if not match:
        raise ValueError(f"hours {text!r}: write them as HH:MM-HH:MM, e.g. 07:00-19:00")
    h0, m0, h1, m1 = (int(v) for v in match.groups())
    start, end = h0 * 60 + m0, h1 * 60 + m1
    if not (0 <= start < 1440 and 0 < end <= 1440 and m0 < 60 and m1 < 60) or start == end:
        raise ValueError(f"hours {text!r}: times run from 00:00 to 24:00 and must differ")
    return start, end


@dataclass(frozen=True)
class Schedule:
    """When a rule applies: some days of the week, some hours of those days (local time).

    Hours that run over midnight (``22:00-06:00``) belong to the day they start on.
    """

    days: tuple[str, ...] = DAYS
    hours: tuple[str, ...] = ("00:00-24:00",)

    def __post_init__(self) -> None:
        unknown = [day for day in self.days if day not in DAYS]
        if unknown:
            raise ValueError(f"days {unknown}: use {list(DAYS)}")
        for text in self.hours:
            parse_hours(text)

    def active(self, moment: datetime) -> bool:
        minute = moment.hour * 60 + moment.minute
        today = DAYS[moment.weekday()]
        yesterday = DAYS[(moment.weekday() - 1) % 7]
        for text in self.hours:
            start, end = parse_hours(text)
            if start < end:
                if today in self.days and start <= minute < end:
                    return True
            elif (today in self.days and minute >= start) \
                    or (yesterday in self.days and minute < end):
                return True
        return False


def seconds_text(seconds: float) -> str:
    """``3.24`` -> ``"3.2 s"``; for labels."""
    return f"{seconds:.1f} s" if math.isfinite(seconds) else "-"
