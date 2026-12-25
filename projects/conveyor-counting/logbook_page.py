"""The belt log: one record per counted item with its picture on the line and the gap to the item
before, one per stop that waits for its reason, and the time since the last item as a curve, in
the shared logbook (``core/logbook.py``).

While the video runs, :class:`Watch` notes how each item was seen on its way to the line and
keeps the pictures; :func:`write_page` puts them with the crossings and stops of ``logic.py`` on
the page. Nothing is counted or decided here.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from logic import Stoppage

from core.counting import Crossing, in_direction
from core.finder import Clip
from core.logbook import (
    Curve,
    Entry,
    LogbookPage,
    Result,
    Span,
    Total,
    Value,
    closeup,
    photo,
    write_logbook,
)

ITEM, STOP, WAIT = "item", "stop", "normal wait"
RESULTS = [Result(ITEM, counts=False), Result(STOP, open=True), Result("belt stood still"),
           Result("belt ran empty"), Result("break or changeover"), Result(WAIT, counts=False)]
"""A stop waits until a person gives its reason. Items only count where a total asks for items,
so the other totals are about the stops."""

NEAR_SECONDS = 0.5
"""How far back from the line the page looks at how well an item was seen."""
UNSEEN_SECONDS = 0.2
"""An item that was not seen for this long as it met the line is one to look at."""
HARDLY_OVER = 0.1
"""A stop that is over the limit by less than this share of it may be a normal wait."""
ACCENT, OUTLINE = (249, 142, 165), (20, 10, 14)

Points = list[tuple[float, float | None]]


# -- while the video runs ----------------------------------------------------------------------


@dataclass(frozen=True)
class Sighting:
    """How an item was seen on its way to the line, in frames."""

    first: int
    before: int
    """The last frame with the item before the one on which it was counted."""
    best: float
    """The highest confidence in the last half second before the line."""


class Pictures:
    """JPEGs by number. Beyond ``most`` only every second (fourth, ...) number keeps its own."""

    def __init__(self, most: int) -> None:
        self.most, self.every = most, 1
        self.kept: dict[int, bytes] = {}

    def add(self, number: int, image: np.ndarray) -> None:
        if number % self.every:
            return
        self.kept[number] = photo(image)
        while len(self.kept) > self.most:
            self.every *= 2
            self.kept = {k: v for k, v in self.kept.items() if k % self.every == 0}


class Watch:
    """Call :meth:`add` once per frame, after the crossings of that frame were counted."""

    def __init__(self, line: tuple[Sequence[float], Sequence[float]], fps: float,
                 most: int = 200) -> None:
        self.line = [tuple(round(v) for v in point) for point in line]
        self.near = max(1, round(NEAR_SECONDS * fps))
        self.sightings: list[Sighting] = []
        """One per counted item, in the order they were counted."""
        self.items, self.stops = Pictures(most), Pictures(most)
        """By number from 0: items as counted, stops by the number of items before them."""
        self._first: dict[int, int] = {}
        self._recent: dict[int, deque[tuple[int, float]]] = {}
        self._flagged = -1

    def add(self, index: int, frame: np.ndarray, tracked: sv.Detections,
            crossings: Sequence[Crossing], stopped: bool) -> None:
        boxes = {}
        if len(tracked):
            for track, box, confidence in zip(tracked.tracker_id, tracked.xyxy,
                                              tracked.confidence, strict=True):
                track = int(track)
                boxes[track] = box
                self._first.setdefault(track, index)
                self._recent.setdefault(track, deque(maxlen=self.near)).append(
                    (index, float(confidence)))
        for crossing in crossings:
            seen = self._recent[crossing.tracker_id]
            first = self._first[crossing.tracker_id]
            before = seen[-2][0] if len(seen) > 1 else first
            self.sightings.append(Sighting(first, before, max(
                confidence for at, confidence in seen if index - at <= self.near)))
            self.items.add(len(self.sightings) - 1, self._on_the_line(
                frame, boxes[crossing.tracker_id]))
        if stopped and self._flagged != len(self.sightings):
            self._flagged = len(self.sightings)
            self.stops.add(self._flagged, self._with_line(frame))

    def _with_line(self, frame: np.ndarray) -> np.ndarray:
        view = frame.copy()
        size = max(2, round(min(frame.shape[:2]) / 240))
        for ink, thick in ((OUTLINE, size + 3), (ACCENT, size)):
            cv2.line(view, *self.line, ink, thick, cv2.LINE_AA)
        return view

    def _on_the_line(self, frame: np.ndarray, box: np.ndarray) -> np.ndarray:
        view = self._with_line(frame)
        x0, y0, x1, y1 = (round(float(v)) for v in box)
        for ink, thick in ((OUTLINE, 4), (ACCENT, 2)):
            cv2.rectangle(view, (x0, y0), (x1, y1), ink, thick, cv2.LINE_AA)
        return closeup(view, box, zoom=1.35)


# -- what the page says ------------------------------------------------------------------------


def moved(crossing: Crossing, line: tuple[Sequence[float], Sequence[float]]) -> str:
    """The way an item crossed, in words instead of the counter's "in" and "out"."""
    x, y = in_direction(*line) * (1 if crossing.direction == "in" else -1)
    if abs(y) >= abs(x):
        return "down the picture" if y > 0 else "up the picture"
    return "to the right" if x > 0 else "to the left"


def item_doubt(crossing: Crossing, seen: Sighting, against: bool, fps: float,
               sure: float) -> str:
    """Why a person should look at a counted item. ``against``: the others went the other way;
    ``sure``: the confidence the tracker asks for to start a track."""
    reasons = []
    hidden = (crossing.frame_index - seen.before) / fps
    if hidden >= UNSEEN_SECONDS:
        reasons.append(f"not seen for {hidden:.1f} s as it met the line, so its time can be that "
                       "much late")
    if (crossing.frame_index - seen.first) / fps < NEAR_SECONDS:
        reasons.append("first seen just before the line: it can be the item before, counted twice")
    if seen.best < sure:
        reasons.append(f"the model was not sure of it near the line, {seen.best:.2f} at best")
    if against:
        reasons.append("it crossed against the direction of the others")
    return "; ".join(reasons)


def stop_doubt(stop: Stoppage, limit: float) -> str:
    text = f"no item for {stop.duration_s:.1f} s, say why"
    if stop.duration_s - limit < HARDLY_OVER * limit:
        text += f"; it is hardly over the limit of {limit:g} s and may be a normal wait"
    return text


def next_item(stop: Stoppage, times: Sequence[float], sightings: Sequence[Sighting],
              fps: float) -> str:
    """How long the item that ended the stop was already in view: it tells a belt that stood
    still from one that was not fed."""
    number = next((n for n, t in enumerate(times) if t >= stop.end_s - 1e-6), None)
    if stop.ongoing or number is None:
        return "none came"
    waited = stop.end_s - max(stop.start_s, sightings[number].first / fps)
    if waited >= 0.95 * stop.duration_s:
        return "in view the whole time"
    return f"in view for the last {waited:.1f} s of it"


def dense(points: Points, step: float) -> Points:
    """The same line with more points on it, so that the page can read it at any moment."""
    found: Points = []
    for (t0, v0), (t1, v1) in pairwise(points):
        parts = max(1, int((t1 - t0) / step))
        found += [(t0 + (t1 - t0) * k / parts, v0 + (v1 - v0) * k / parts) for k in range(parts)]
    return found + points[-1:]


def since_last(times: Sequence[float], seconds: float) -> Points:
    """The time since the last item: it climbs until the next one and falls to nothing."""
    points: Points = [(0.0, 0.0)]
    last = 0.0
    for t in times:
        points += [(t, t - last), (t, 0.0)]
        last = t
    return [*points, (seconds, seconds - last)]


def rate(times: Sequence[float], seconds: float, window: float) -> Points:
    """Items a minute over the last ``window`` seconds (``logic.rolling_rate``), from the first
    moment with a whole window behind it."""
    if seconds <= window:
        return []
    changes = sorted([(t, 1) for t in times] + [(t + window, -1) for t in times])
    now = sum(change for t, change in changes if t <= window)
    points: Points = [(window, now * 60 / window)]
    for t, change in changes:
        if window < t <= seconds:
            points.append((t, now * 60 / window))
            now += change
            points.append((t, now * 60 / window))
    return [*points, (seconds, now * 60 / window)]


def write_page(out: Path, page: LogbookPage, watch: Watch, crossings: Sequence[Crossing],
               stops: Sequence[Stoppage], names: dict[int, str], fps: float, seconds: float,
               limit: float, window: float, sure: float, video: Path) -> Path:
    """``limit``: seconds without an item that make a stop; ``window``: of the rolling rate;
    ``sure``: see :func:`item_doubt`; ``video``: the annotated one."""
    clips = [Clip("The belt", video, seconds)] if video.is_file() else []
    clip = 0 if clips else None
    times = [crossing.frame_index / fps for crossing in crossings]
    ways = Counter(crossing.direction for crossing in crossings)
    several = len({crossing.class_id for crossing in crossings}) > 1

    entries = []
    for number, (crossing, seen) in enumerate(zip(crossings, watch.sightings, strict=True)):
        name = names.get(crossing.class_id, str(crossing.class_id))
        against = 2 * ways[crossing.direction] < len(crossings)
        picture = watch.items.kept.get(number)
        entries.append(Entry(
            f"i{number + 1}", f"Item {number + 1}{f', {name}' if several else ''}",
            start=times[number], value=times[number] - times[number - 1] if number else None,
            result=ITEM, doubt=item_doubt(crossing, seen, against, fps, sure), clip=clip,
            pictures=[("On the line", picture)] if picture else [],
            facts={"Crossed the line": f"at {times[number]:.2f} s",
                   "Class": name,
                   "Moved": moved(crossing, watch.line),
                   "In view before": f"{(crossing.frame_index - seen.first) / fps:.1f} s",
                   "Confidence": f"{seen.best:.2f} at best near the line",
                   "In the video": f"#{crossing.tracker_id}"}))
    for number, stop in enumerate(stops, start=1):
        picture = watch.stops.kept.get(sum(t <= stop.start_s for t in times))
        entries.append(Entry(
            f"s{number}", f"Stop {number}", start=stop.start_s, end=stop.end_s,
            at=stop.flagged_at_s, value=stop.duration_s, result=STOP,
            doubt=stop_doubt(stop, limit), clip=clip,
            pictures=[(f"After {limit:g} s without an item", picture)] if picture else [],
            facts={"Over the limit": f"from {stop.flagged_at_s:.2f} s, for "
                                     f"{stop.end_s - stop.flagged_at_s:.1f} s",
                   "Next item": next_item(stop, times, watch.sightings, fps),
                   "Ended": "still going on at the end of the recording" if stop.ongoing else
                            f"with the item at {stop.end_s:.2f} s"}))
    entries.sort(key=lambda entry: entry.start)  # an item stays before the stop it begins

    step = seconds / 400
    curves = [Curve("Time since the last item", "s", dense(since_last(times, seconds), step),
                    marks=[(limit, f"Stop after {limit:g} s")])]
    points = rate(times, seconds, window)
    if points:
        curves.append(Curve(f"Items a minute, over the last {window:g} s", "", dense(points, step),
                            digits=0))
    over = sum(stop.end_s - stop.flagged_at_s for stop in stops)
    totals = [Total("Items", result=ITEM), Total("Mean gap", "mean_gap", ITEM),
              Total("Longest gap", "longest_gap", ITEM), Total("Stops"),
              Total("Time in stops", "time"),
              Total(f"Over the limit of {limit:g} s", fixed=f"{over:.1f} s")]
    return write_logbook(
        out, page, seconds, entries, clips=clips, curves=curves, totals=totals, results=RESULTS,
        result_label="Kind", lanes="result", value=Value("Gap", "s", fixable=True),
        noun=("event", "events"), addable=True,
        spans=[Span(stop.flagged_at_s, stop.end_s, "stopped") for stop in stops])
