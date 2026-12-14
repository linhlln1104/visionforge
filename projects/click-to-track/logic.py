"""Model-free logic of click-to-track: prompts (parsing, units, clicks in the app), the per-frame
measurements of a mask, the per-object log with its lost intervals, and the rules that flag
suspect frames.

Everything here works on numpy arrays and plain numbers and is unit-tested without a model.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from core.config import Units, scale_points

Box = tuple[float, float, float, float]
Point = tuple[float, float]

INCLUDE, EXCLUDE = 1, 0
"""SAM point labels: a point on the object, a point that is not part of it."""


# --- prompts --------------------------------------------------------------------------------


@dataclass(frozen=True)
class PixelPrompt:
    """One object's prompt in pixels of the frame: a box and/or include / exclude points."""

    box: Box | None = None
    points: tuple[Point, ...] = ()
    labels: tuple[int, ...] = ()
    """One per point: 1 = inside the object (include), 0 = not part of it (exclude)."""

    def __post_init__(self) -> None:
        if len(self.points) != len(self.labels):
            raise ValueError("Give one label per point")
        if self.box is None and INCLUDE not in self.labels:
            raise ValueError("An object needs a box or at least one include point")


def order_box(box: Sequence[float]) -> Box:
    """Return the box as (left, top, right, bottom), whichever corners it was given by."""
    if len(box) != 4:
        raise ValueError(f"A box is four numbers x1,y1,x2,y2; got {list(box)}")
    x1, y1, x2, y2 = (float(value) for value in box)
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


def check_box(box: Sequence[float], units: Units) -> Box:
    """Order a box; reject one without area or, in relative units, outside 0-1."""
    ordered = order_box(box)
    if ordered[2] <= ordered[0] or ordered[3] <= ordered[1]:
        raise ValueError(f"Box {ordered} has no area")
    if units == "relative" and not all(0.0 <= value <= 1.0 for value in ordered):
        raise ValueError(f"Relative box {ordered} must lie within 0-1 (set units: pixel to "
                         "give pixels)")
    return ordered


def check_point(point: Sequence[float], units: Units) -> Point:
    if len(point) != 2:
        raise ValueError(f"A point is two numbers x,y; got {list(point)}")
    x, y = (float(value) for value in point)
    if units == "relative" and not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ValueError(f"Relative point {(x, y)} must lie within 0-1")
    return x, y


def _numbers(text: str, count: int, what: str) -> list[float]:
    parts = [part for part in text.replace(";", ",").split(",") if part.strip()]
    try:
        values = [float(part) for part in parts]
    except ValueError:
        values = []
    if len(values) != count:
        raise ValueError(f"{what}; got {text!r}")
    return values


def parse_box(text: str) -> Box:
    """``"x1,y1,x2,y2"`` (the ``--box`` flag) -> a box with its corners in order."""
    return order_box(_numbers(text, 4, "A box is four numbers x1,y1,x2,y2"))


def _split_number(text: str, what: str) -> tuple[int, str]:
    head, separator, rest = text.partition(":")
    try:
        number = int(head)
    except ValueError:
        number = -1
    if not separator or number < 0:
        raise ValueError(f"{what}; got {text!r}")
    return number, rest


def parse_point(text: str) -> tuple[int, Point]:
    """``"N:x,y"`` (the ``--include`` / ``--exclude`` flags) -> (object number, point)."""
    what = "A point is OBJECT:x,y, e.g. 1:0.42,0.55"
    number, rest = _split_number(text, what)
    if number < 1:
        raise ValueError(f"Objects are numbered from 1; got {text!r}")
    x, y = _numbers(rest, 2, what)
    return number, (x, y)


def parse_correction(text: str) -> tuple[int, int, Box]:
    """``"FRAME:OBJECT:x1,y1,x2,y2"`` (the ``--correct`` flag) -> (frame, object, box)."""
    what = "A correction is FRAME:OBJECT:x1,y1,x2,y2, e.g. 150:2:0.4,0.3,0.6,0.5"
    frame, rest = _split_number(text, what)
    number, rest = _split_number(rest, what)
    if number < 1:
        raise ValueError(f"Objects are numbered from 1; got {text!r}")
    return frame, number, parse_box(rest)


def box_to_pixels(box: Sequence[float], units: Units, width: int, height: int) -> Box:
    """A config box in pixels of a ``width`` x ``height`` frame (relative 0-1 maps to
    0..size-1, as ``core.config`` lines and zones do)."""
    corners = scale_points([(box[0], box[1]), (box[2], box[3])], units, width, height)
    return tuple(float(value) for value in corners.reshape(-1))  # type: ignore[return-value]


def points_to_pixels(points: Sequence[Point], units: Units, width: int,
                     height: int) -> tuple[Point, ...]:
    if not points:
        return ()
    pixels = scale_points([tuple(point) for point in points], units, width, height)
    return tuple((float(x), float(y)) for x, y in pixels)


def pixels_to_relative(values: Sequence[float], width: int, height: int) -> tuple[float, ...]:
    """Pixel x, y (any number of pairs) -> fractions of the frame, rounded to 4 places."""
    sx, sy = max(1, width - 1), max(1, height - 1)
    return tuple(round(min(max(value / (sx if i % 2 == 0 else sy), 0.0), 1.0), 4)
                 for i, value in enumerate(values))


@dataclass
class ObjectSpec:
    """One object as the config gives it (config units): a box and/or points."""

    box: Box | None = None
    include: list[Point] = field(default_factory=list)
    exclude: list[Point] = field(default_factory=list)

    def to_pixels(self, units: Units, width: int, height: int) -> PixelPrompt:
        box = None if self.box is None else box_to_pixels(self.box, units, width, height)
        points = points_to_pixels([*self.include, *self.exclude], units, width, height)
        labels = (INCLUDE,) * len(self.include) + (EXCLUDE,) * len(self.exclude)
        return PixelPrompt(box=box, points=points, labels=labels)


def build_objects(boxes: Sequence[Box], clicks: Sequence[tuple[int, Sequence[Point],
                                                                 Sequence[Point]]]
                  ) -> list[ObjectSpec]:
    """The objects of the config: one per box (numbered 1, 2 ... in order), then the clicks.

    ``clicks`` are ``(object number, include points, exclude points)``: a number that has a box
    adds points to it, the next free numbers make new objects. Numbers must leave no gap, and
    every object needs a box or an include point.
    """
    objects = [ObjectSpec(box=tuple(box)) for box in boxes]  # type: ignore[arg-type]
    for number, include, exclude in clicks:
        if number < 1:
            raise ValueError(f"Objects are numbered from 1, got {number}")
        while len(objects) < number:
            objects.append(ObjectSpec())
        objects[number - 1].include.extend(tuple(point) for point in include)
        objects[number - 1].exclude.extend(tuple(point) for point in exclude)
    for number, spec in enumerate(objects, start=1):
        if spec.box is None and not spec.include:
            raise ValueError(f"Object {number} has no box and no include point (objects are "
                             "numbered without gaps: boxes first, then clicked objects)")
    if not objects:
        raise ValueError("Pick at least one object: a box or an include point")
    return objects


# --- what a mask says -----------------------------------------------------------------------


@dataclass(frozen=True)
class MaskStats:
    """Area (pixels), centroid and tight box of one object's mask on one frame."""

    area: int
    cx: float
    cy: float
    box: tuple[int, int, int, int]

    @property
    def diagonal(self) -> float:
        x1, y1, x2, y2 = self.box
        return math.hypot(x2 - x1 + 1, y2 - y1 + 1)


def mask_stats(mask: np.ndarray) -> MaskStats | None:
    """Measure a boolean mask; ``None`` when it is empty (the object is not visible)."""
    mask = np.asarray(mask, dtype=bool)
    area = int(np.count_nonzero(mask))
    if area == 0:
        return None
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    ys, xs = np.nonzero(mask)
    return MaskStats(area=area, cx=float(xs.mean()), cy=float(ys.mean()),
                     box=(int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])))


# --- suspect frames and lost intervals ------------------------------------------------------


@dataclass(frozen=True)
class SuspectRules:
    """When a frame of an object deserves a look (all distances relative to the object's
    typical size: the median box diagonal over its last ``size_window`` visible frames)."""

    jump: float = 0.25
    """Centroid moves more than this many diagonals from one frame to the next."""
    area: float = 2.0
    """Mask area grows or shrinks by more than this factor from one frame to the next."""
    reappear: float = 0.5
    """After being lost, comes back more than this many diagonals from where it was last
    seen: possibly another, similar object."""
    min_area: int = 100
    """Masks smaller than this (pixels) are too noisy for the jump and area rules."""
    size_window: int = 15


@dataclass(frozen=True)
class Suspect:
    frame: int
    object: int
    reason: str
    """``jump``, ``area`` or ``reappear``."""
    value: float
    """Distance in diagonals (jump, reappear) or the area factor (area, >= 1)."""
    detail: str


@dataclass
class LostInterval:
    object: int
    start: int
    end: int
    """Last frame on which the object was missing (inclusive)."""
    until_end: bool = False
    """Still lost when the video ended."""

    @property
    def frames(self) -> int:
        return self.end - self.start + 1


class ObjectLog:
    """What happened to one object: frames seen, lost intervals, suspect frames, its trail."""

    def __init__(self, number: int, rules: SuspectRules | None = None) -> None:
        self.number = number
        self.rules = rules or SuspectRules()
        self.frames = 0
        self.visible_frames = 0
        self.lost: list[LostInterval] = []
        self.suspects: list[Suspect] = []
        self.path_px = 0.0
        self.areas: list[int] = []
        self._diagonals: deque[float] = deque(maxlen=self.rules.size_window)
        self._previous: tuple[int, MaskStats] | None = None  # last processed frame, if visible
        self._last_seen: tuple[int, MaskStats] | None = None
        self._lost_since: int | None = None
        self._last_index: int | None = None
        self.trail: deque[tuple[int, float, float] | None] = deque()

    @property
    def is_lost(self) -> bool:
        return self._lost_since is not None

    @property
    def lost_since(self) -> int | None:
        return self._lost_since

    def typical_diagonal(self) -> float | None:
        return float(np.median(self._diagonals)) if self._diagonals else None

    def update(self, index: int, stats: MaskStats | None) -> list[Suspect]:
        """Record frame ``index`` (frames come in increasing order, perhaps with gaps on a live
        source); return the suspect flags it raised."""
        rules = self.rules
        flags: list[Suspect] = []
        previous = self._previous
        self.frames += 1
        if stats is None:
            if self._lost_since is None:
                self._lost_since = index
            self._previous = None
            self.trail.append(None)
        else:
            self.visible_frames += 1
            self.areas.append(stats.area)
            size = self.typical_diagonal() or stats.diagonal
            if previous is not None:
                _, before = previous
                distance = math.hypot(stats.cx - before.cx, stats.cy - before.cy)
                self.path_px += distance
                big_enough = min(stats.area, before.area) >= rules.min_area
                if big_enough and distance > rules.jump * size:
                    flags.append(Suspect(index, self.number, "jump", round(distance / size, 2),
                                         f"centroid moved {distance:.0f} px in one frame"))
                factor = max(stats.area / before.area, before.area / stats.area)
                if big_enough and factor > rules.area:
                    change = "grew" if stats.area > before.area else "shrank"
                    flags.append(Suspect(index, self.number, "area", round(factor, 2),
                                         f"mask {change} {factor:.1f}x in one frame"))
            elif self._last_seen is not None:
                seen_index, seen = self._last_seen
                distance = math.hypot(stats.cx - seen.cx, stats.cy - seen.cy)
                if distance > rules.reappear * size:
                    flags.append(Suspect(index, self.number, "reappear", round(distance / size, 2),
                                         f"back {distance:.0f} px from where it was last seen "
                                         f"(frame {seen_index})"))
            if self._lost_since is not None:
                self.lost.append(LostInterval(self.number, self._lost_since,
                                              self._last_index if self._last_index is not None
                                              else index - 1))
                self._lost_since = None
            self._diagonals.append(stats.diagonal)
            self._previous = (index, stats)
            self._last_seen = (index, stats)
            self.trail.append((index, stats.cx, stats.cy))
        self._last_index = index
        self.suspects.extend(flags)
        return flags

    def close(self) -> None:
        """End of the video: an object still lost gets an open interval."""
        if self._lost_since is not None and self._last_index is not None:
            self.lost.append(LostInterval(self.number, self._lost_since, self._last_index,
                                          until_end=True))
            self._lost_since = None

    def trail_segments(self, now: int, max_age: int) -> list[list[tuple[float, float]]]:
        """Centroid positions of the last ``max_age`` frames, split where the object was
        lost (a lost stretch is not drawn as a jump)."""
        while self.trail and (self.trail[0] is None or self.trail[0][0] < now - max_age):
            self.trail.popleft()
        segments: list[list[tuple[float, float]]] = [[]]
        for entry in self.trail:
            if entry is None:
                if segments[-1]:
                    segments.append([])
            else:
                segments[-1].append((entry[1], entry[2]))
        return [segment for segment in segments if segment]


# --- clicks in the app ----------------------------------------------------------------------


@dataclass
class ClickedObject:
    """One object being picked in the app, in pixels of the shown frame."""

    box: Box | None = None
    include: list[Point] = field(default_factory=list)
    exclude: list[Point] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return self.box is None and not self.include and not self.exclude

    @property
    def usable(self) -> bool:
        return self.box is not None or bool(self.include)


@dataclass
class ClickPrompts:
    """Objects picked by clicking on a frame (the Gradio app).

    ``mode`` ``box``: two clicks are opposite corners of the current object's box (a new box
    replaces the old one); ``include`` / ``exclude``: each click is a point on / off the current
    object. :meth:`new_object` starts the next object.
    """

    objects: list[ClickedObject] = field(default_factory=list)
    pending: tuple[int, int] | None = None
    min_size: int = 4
    _history: list[tuple[str, Box | None]] = field(default_factory=list)

    @property
    def current(self) -> ClickedObject:
        if not self.objects:
            self.objects.append(ClickedObject())
        return self.objects[-1]

    def click(self, x: float, y: float, mode: str) -> None:
        current = self.current
        if mode == "box":
            if self.pending is None:
                self.pending = (int(x), int(y))
                return
            px, py = self.pending
            if abs(x - px) < self.min_size or abs(y - py) < self.min_size:
                self.pending = (int(x), int(y))
                return
            self._history.append(("box", current.box))
            current.box = order_box((px, py, x, y))
            self.pending = None
        elif mode in ("include", "exclude"):
            self.pending = None
            getattr(current, mode).append((float(x), float(y)))
            self._history.append((mode, None))
        else:
            raise ValueError(f"Unknown click mode {mode!r}")

    def new_object(self) -> None:
        """Start the next object (no-op while the current one is still empty)."""
        self.pending = None
        if self.objects and self.objects[-1].empty:
            return
        self.objects.append(ClickedObject())
        self._history.append(("new", None))

    def undo(self) -> None:
        """Drop the corner being drawn, or else the last box, point or new object."""
        if self.pending is not None:
            self.pending = None
            return
        if not self._history:
            return
        kind, previous_box = self._history.pop()
        if kind == "new":
            self.objects.pop()
        elif kind == "box":
            self.current.box = previous_box
        else:
            getattr(self.current, kind).pop()

    def clear(self) -> None:
        self.objects.clear()
        self._history.clear()
        self.pending = None

    def numbered(self) -> list[tuple[int, ClickedObject]]:
        """The non-empty objects with the numbers they get in the run: objects with a box
        first, then those given by points only - the order of the command line and the config
        (``--box`` flags make objects 1, 2 ..., clicked objects follow)."""
        items = [item for item in self.objects if not item.empty]
        ordered = ([item for item in items if item.box is not None]
                   + [item for item in items if item.box is None])
        return list(enumerate(ordered, start=1))

    def prompts(self) -> list[PixelPrompt]:
        """The objects as prompts, numbered as :meth:`numbered`; an object with only exclude
        points is an error."""
        result = []
        for number, item in self.numbered():
            if not item.usable:
                raise ValueError(f"Object {number} has only exclude points: add a box or an "
                                 "include point")
            points = (*item.include, *item.exclude)
            labels = (INCLUDE,) * len(item.include) + (EXCLUDE,) * len(item.exclude)
            result.append(PixelPrompt(box=item.box, points=tuple(points), labels=labels))
        return result


@dataclass(frozen=True)
class ClickedCorrection:
    frame: int
    object: int
    """Object number, from 1."""
    box: Box
    """Pixels of the frame."""


def command_flags(prompts: Sequence[PixelPrompt], corrections: Sequence[ClickedCorrection],
                  width: int, height: int) -> str:
    """The ``run.py`` flags that repeat the objects and corrections, in relative units.

    ``prompts`` must have the objects with a box first (as :meth:`ClickPrompts.prompts` gives
    them): on the command line every ``--box`` makes the next object.
    """
    flags: list[str] = []
    seen_point_only = False
    for prompt in prompts:
        if prompt.box is None:
            seen_point_only = True
        elif seen_point_only:
            raise ValueError("Objects with a box must come before objects given by points only")
    for prompt in prompts:
        if prompt.box is not None:
            values = pixels_to_relative(prompt.box, width, height)
            flags.append("--box " + ",".join(f"{v:g}" for v in values))
    for number, prompt in enumerate(prompts, start=1):
        for (x, y), label in zip(prompt.points, prompt.labels, strict=True):
            flag = "--include" if label == INCLUDE else "--exclude"
            rx, ry = pixels_to_relative((x, y), width, height)
            flags.append(f"{flag} {number}:{rx:g},{ry:g}")
    for item in corrections:
        values = pixels_to_relative(item.box, width, height)
        flags.append(f"--correct {item.frame}:{item.object}:" + ",".join(f"{v:g}" for v in values))
    return " ".join(flags)
