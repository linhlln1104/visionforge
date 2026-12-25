"""The edge log: one record per stay beyond the safety line, with its picture, its part of the video
and what the train was doing, violations apart from boarding, in the shared logbook
(``core/logbook.py``).

``logic.py`` decides what is an event and whether it is a violation. While the video runs,
:class:`EdgeLog` only keeps where the people beyond the line were, for the pictures and the curve.
A person at the screen says whether the program was right.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from logic import BEYOND, Event, TrainStateMachine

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
from core.video import read_frame

VIOLATION, BOARDING, ALLOWED = "violation", "boarding", "no violation"
CAVEAT = ("A demonstration, not a safety system: it misses people it cannot see, so do not use it "
          "to protect anyone. The train state written on the video comes about a second late; the "
          "records use the corrected one.")
BLIND = "The train was not watched in this recording, so boarding is listed as a violation too."
CLOSE_SECONDS = 0.3
"""The moment the train stops or moves off is found to about this (README, "Train state"). A
boarding that begins or ends closer to it could as well be a violation."""
LONG_SECONDS = 10.0
"""One person boards in a few seconds. A longer stay may be several people under one number."""
UNSEEN_SECONDS = 1.0
"""An event during which the feet were not seen beyond the line for this long is worth a look."""

STATES = {"none": "no train", "arriving": "train arriving", "standing": "train standing",
          "departing": "train leaving"}
WHILE = {"none": "with no train at the platform", "arriving": "while the train was arriving",
         "departing": "while the train was leaving"}
BEFORE = {"none": "no train for", "arriving": "had been arriving for", "standing": "had stood for",
          "departing": "had been leaving for"}


@dataclass(frozen=True)
class Look:
    """Somebody whose feet were seen beyond the line on one frame."""

    frame: int
    box: tuple[float, ...]
    depth: float


class EdgeLog:
    """Where the people beyond the line were, by track number."""

    def __init__(self) -> None:
        self.looks: dict[int, list[Look]] = {}

    def add(self, index: int, ids: Sequence[int], boxes: np.ndarray, statuses: Sequence[str],
            depths: Sequence[float]) -> None:
        for number, box, status, depth in zip(ids, boxes, statuses, depths, strict=True):
            if status == BEYOND:
                self.looks.setdefault(int(number), []).append(
                    Look(index, tuple(float(v) for v in box), float(depth)))

    def of(self, event: Event) -> list[Look]:
        """The frames of ``event`` on which the feet were seen beyond the line, in time order."""
        found = [look for number in event.track_ids for look in self.looks.get(number, [])
                 if event.start_frame <= look.frame <= event.last_frame]
        return sorted(found, key=lambda look: look.frame)


def seconds(value: float) -> str:
    return f"{value:.1f} s" if value >= 0.1 else "less than 0.1 s"


def train_words(train: str) -> str:
    """``arriving>standing`` in words."""
    first, *rest = train.split(">")
    return ", then ".join([STATES[first], *(STATES[state].removeprefix("train ")
                                            for state in rest)])


def last_change(event: Event, train: TrainStateMachine) -> tuple[str, int]:
    """The state of the train when the event began, and since which frame."""
    return next((state, first) for state, first, end in reversed(train.segments())
                if first <= event.start_frame)


def doubt(event: Event, record: dict, train: TrainStateMachine, unseen: float,
          fps: float) -> str:
    """Why a person should look at this event, from what the program itself measured."""
    if record["kind"] == VIOLATION:
        parts = [f"{seconds(record[f's_{state}'])} {words}" for state, words in WHILE.items()
                 if state in record["train"].split(">")]
        rest = (f"; the train stood for the other {seconds(record['s_standing'])}"
                if record["s_standing"] else "")
        return f"beyond the line for {' and '.join(parts)}{rest}"
    since = (event.start_frame - last_change(event, train)[1]) / fps
    if since < CLOSE_SECONDS:
        return (f"stepped over the line {seconds(since)} after the train stopped: a little earlier "
                "and it is a violation")
    left = [(first - event.last_frame - 1) / fps for state, first, _ in train.segments()
            if state != "standing" and first > event.last_frame]
    if left and left[0] < CLOSE_SECONDS:
        return (f"stepped back {seconds(left[0])} before the train moved off: a little later and "
                "it is a violation")
    if record["in_progress_at_end"]:
        return "still beyond the line when the recording ended"
    if record["seconds"] >= LONG_SECONDS:
        return (f"{record['seconds']:.0f} s is long for one person to board: it may be several "
                "people under one number")
    if len(event.track_ids) > 1:
        return "lost and found again under another number: it may be two people"
    if unseen >= UNSEEN_SECONDS:
        return f"the feet were not seen beyond the line for {unseen:.1f} s of it"
    return ""


def facts(event: Event, record: dict, train: TrainStateMachine, seen: float,
          fps: float) -> dict[str, str]:
    state, first = last_change(event, train)
    out = {"Train before it": f"{BEFORE[state]} {seconds((event.start_frame - first) / fps)}"}
    if ">" in record["train"]:
        out["Train during it"] = ", ".join(
            f"{STATES[state].removeprefix('train ')} {seconds(record[f's_{state}'])}"
            for state in record["train"].split(">"))
    if "closest_edge_m" in record:
        out["Closest to the edge"] = f"{record['closest_edge_m']:.2f} m"
    out["Feet seen there"] = f"{100 * seen:.0f} % of the time"
    out["Number on the video"] = ", then ".join(f"#{number}" for number in event.track_ids)
    return out


def most_at_once(events: Sequence[Event]) -> int:
    """People beyond the line at the same moment, by the events (each starts and ends on the frame
    the person was really seen there)."""
    return max((sum(other.start_frame <= event.start_frame <= other.last_frame
                    for other in events) for event in events), default=0)


def write_page(out: Path, page: LogbookPage, events: Sequence[Event], records: Sequence[dict],
               train: TrainStateMachine, log: EdgeLog, fps: float, frames: int, video: Path,
               *, blind: bool = False) -> Path:
    """``records``: the rows of the event table, one per event. ``video``: the annotated one, where
    the pictures come from. ``blind``: no train could be seen (no track zone, or no masks)."""
    clips = [Clip("Platform", video, frames / fps)] if video.is_file() else []
    entries, points = [], {}
    for event, record in zip(events, records, strict=True):
        looks = log.of(event)
        watched = bisect_right(train.frames, event.last_frame) - bisect_left(
            train.frames, event.start_frame)
        seen = len({look.frame for look in looks}) / max(1, watched)
        for look in looks:
            points[look.frame] = max(points.get(look.frame, 0.0), 100 * look.depth)
        closest = max(looks, key=lambda look: look.depth)
        shots = [("Closest to the edge", closest), ("Stepping over the line", looks[0])]
        pictures = [(caption, photo(closeup(read_frame(video, look.frame), look.box, 1.5), 640))
                    for caption, look in shots] if clips else []
        reason = doubt(event, record, train, (1 - seen) * event.frames / fps, fps)
        group, details = train_words(record["train"]), facts(event, record, train, seen, fps)
        if blind:  # "no train" would be a guess
            reason = f"beyond the line for {seconds(record['seconds'])}; the train was not watched"
            group = "train not watched"
            del details["Train before it"]
        entries.append(Entry(
            f"e{event.event_id}", f"Event {event.event_id}", start=event.start_frame / fps,
            end=(event.last_frame + 1) / fps, at=(closest.frame + 0.5) / fps,
            value=record["closest_pct"], result=record["kind"],
            doubt=reason, group=group, pictures=pictures, facts=details,
            clip=0 if clips else None))
    entries.sort(key=lambda entry: entry.start)

    curve = Curve("How far past the line", "% of the way to the platform edge",
                  [(index / fps, points.get(index)) for index in train.frames],
                  marks=[(100, "edge"), (0, "safety line")], digits=0)
    spans = [Span(first / fps, end / fps, STATES[state])
             for state, first, end in train.segments() if state != "none"]
    totals = [
        Total("Violations", "count", VIOLATION),
        Total("Longest violation", "longest", VIOLATION),
        Total("Boarding", "count", BOARDING),
        Total("Boarding, in all", "time", BOARDING),
        Total("Longest boarding", "longest", BOARDING),
        Total("Most beyond the line at once", fixed=str(most_at_once(events)))]
    note = " ".join(part for part in (CAVEAT, BLIND if blind else "", page.note) if part)
    return write_logbook(
        out, page.model_copy(update={"note": note}), frames / fps, entries, clips=clips,
        curves=[curve], spans=spans, totals=totals,
        results=[Result(VIOLATION), Result(BOARDING, counts=False),
                 Result(ALLOWED, counts=False)],
        value=Value("Past the line", "%", digits=0), result_label="Kind", lanes="result",
        group="Train state", noun=("event", "events"), addable=True)
