"""The logbook of the dish: the count over the hours and one record per seed, with the hour it was
first counted as sprouted, the photos around that hour and why a person should look again.

The count reads every photo on its own and does not follow seeds. Camera and dish stand still
though, so a seed keeps its place: :func:`follow` puts the boxes of all photos on the places of the
first photo with seeds. It changes no count; it only says which seed a change belongs to.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np
from logic import Reading, Seed

from core.logbook import (
    Curve,
    Entry,
    LogbookPage,
    Result,
    Span,
    Total,
    Value,
    photo,
    write_logbook,
)
from core.video import read_frames

SAME_PLACE = 0.2
"""Boxes that overlap a place at least this much (intersection over union) are its seed."""
UNSURE = 0.95
"""The review cue of ``logic.review_context``: "not sprouted" with a score up to this."""
STRIP = 12
OUTLINE = (20, 10, 14)
WHITE = (251, 238, 241)
COUNTED = (249, 142, 165)
LOOK = (141, 96, 248)
QUIET = (118, 100, 104)
RESULTS = [Result("sprouted", True), Result("not sprouted", False), Result("cannot tell")]


@dataclass
class Place:
    """One seed: its place, and its box in every photo (None where nothing was found there)."""

    number: int
    box: Seed
    seen: list[Seed | None] = field(default_factory=list)
    tips: list[bool] = field(default_factory=list)
    look: list[int] = field(default_factory=list)
    """Photos the program wants reviewed because of this seed."""

    @property
    def first(self) -> int | None:
        """The first photo in which it was counted as sprouted."""
        return next((i for i, box in enumerate(self.seen) if box and box.label == 2), None)

    @property
    def sprouted(self) -> bool:
        """As counted in the last photo in which it was found."""
        last = next((box for box in reversed(self.seen) if box), None)
        return last is not None and last.label == 2

    def signs(self) -> list[int]:
        """Photos before the first count (or all) with a possible root tip or an unsure box."""
        return [i for i, box in enumerate(self.seen[:self.first])
                if box and (self.tips[i] or box.score <= UNSURE)]

    def lost(self) -> list[int]:
        """Later photos in which it was found but not counted as sprouted."""
        if self.first is None:
            return []
        return [i for i, box in enumerate(self.seen) if i > self.first and box and box.label == 1]


def follow(detections: Sequence[Sequence[Seed]], tips: Sequence[Sequence[Seed]],
           readings: Sequence[Reading]) -> list[Place]:
    """The places of the first photo with seeds, numbered from the top left, row by row."""
    start = next((boxes for boxes in detections if boxes), [])
    if not start:
        return []
    row = float(np.median([box.bottom - box.top for box in start]))
    top = min(box.top + box.bottom for box in start) / 2
    order = sorted(start, key=lambda b: (int(((b.top + b.bottom) / 2 - top) / row), b.left))
    places = [Place(number, box) for number, box in enumerate(order, 1)]
    for boxes, marked in zip(detections, tips, strict=True):
        pairs = sorted(((place.box.iou(box), k, j) for k, place in enumerate(places)
                        for j, box in enumerate(boxes)), reverse=True)
        found: dict[int, int] = {}
        for overlap, k, j in pairs:
            if overlap >= SAME_PLACE and k not in found and j not in found.values():
                found[k] = j
        for k, place in enumerate(places):
            box = boxes[found[k]] if k in found else None
            place.seen.append(box)
            place.tips.append(box is not None and any(box is tip for tip in marked))
    for place in places:
        place.look = [i for i, reading in enumerate(readings)
                      if reading.review and concerns(place, i, readings)]
    return places


def concerns(place: Place, i: int, readings: Sequence[Reading]) -> bool:
    """Whether the review cue of photo ``i`` comes from this seed."""
    box = place.seen[i]
    if box is None:
        return False
    before = place.seen[i - 1] if i else None
    if place.tips[i] or box.label == 1 and box.score <= UNSURE \
            or before is not None and before.label != box.label:
        return True
    # The look ahead of ``logic.review_context``: at most four photos and two hours.
    ahead = readings[i + 1:i + 5]
    rise = next((r for r in ahead if r.sprouted != readings[i].sprouted), None)
    if rise is None or rise.hours - readings[i].hours > 2 or box.label == 2:
        return False
    after = place.seen[rise.index]
    return after is not None and after.label == 2


def stretches(indices: Iterable[int]) -> list[tuple[int, int]]:
    """Runs of consecutive photos: ``[3, 4, 5, 9]`` becomes ``[(3, 5), (9, 9)]``."""
    runs = []
    for _, run in groupby(enumerate(indices), lambda pair: pair[1] - pair[0]):
        members = [index for _, index in run]
        runs.append((members[0], members[-1]))
    return runs


def spoken(indices: Sequence[int], readings: Sequence[Reading], most: int = 3) -> str:
    """The hours of some photos: ``28.0 to 30.0, 31.0 h``."""
    runs = stretches(indices)
    text = ", ".join(f"{readings[a].hours:.1f}" + (f" to {readings[b].hours:.1f}" if b > a else "")
                     for a, b in runs[:most])
    return f"{text} h" + (f" and {len(runs) - most} more" if len(runs) > most else "")


def doubt(place: Place, readings: Sequence[Reading]) -> str:
    """Why a person should look at this seed, from the program's own cues."""
    reasons, signs, lost = [], place.signs(), place.lost()
    if place.first is not None and not place.sprouted:
        reasons.append(f"counted as sprouted at {readings[place.first].hours:.1f} h, "
                       "but not at the end")
    if signs:
        tip = place.tips[signs[0]]
        what = "possible root tip" if tip else "the program was unsure"
        when = f"at {readings[signs[0]].hours:.1f} h"
        reasons.append(f"may have sprouted earlier: {what} {when}" if place.sprouted else
                       f"{what} {when}, not counted")
    if lost and place.sprouted:
        reasons.append(f"then not counted at {spoken(lost, readings)}")
    if place.sprouted and not signs and place.look and place.look[0] < place.first:
        reasons.append("a small root is easily missed: look at the photos from "
                       f"{readings[place.look[0]].hours:.1f} h on")
    missing = place.seen.count(None)
    if missing:
        reasons.append(f"not found in {missing} of {len(place.seen)} photos")
    return "; ".join(reasons)


def strip_photos(place: Place, count: int) -> list[int]:
    """Up to twelve photos that show the change, or the whole time when there is none."""
    signs = place.signs()
    if place.first is not None:
        begin = max(0, min([place.first - 8, *(i - 1 for i in signs)]))
        end = min(count - 1, max(place.first + 3, begin + STRIP - 1))
    elif signs:
        begin = max(0, signs[0] - 5)
        end = min(count - 1, begin + STRIP - 1)
    else:
        begin, end = 0, count - 1
    return sorted({round(i) for i in np.linspace(begin, end, min(STRIP, end - begin + 1))})


def write(image: np.ndarray, text: str, x: int, y: int, size: float = 0.5) -> None:
    for colour, thickness in ((OUTLINE, 4), (WHITE, 1)):
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, thickness,
                    cv2.LINE_AA)


class Pictures:
    """Cuts the places out of the photos in one pass over the video."""

    def __init__(self, source: Path, places: Sequence[Place], count: int) -> None:
        wanted: dict[int, set[int]] = {}
        for k, place in enumerate(places):
            pair = (0, count - 1) if place.first is None else (max(0, place.first - 1), place.first)
            for index in (*strip_photos(place, count), *pair, count - 1):
                wanted.setdefault(index, set()).add(k)
        self.patches: dict[tuple[int, int], np.ndarray] = {}
        self.last = None
        for index, frame in enumerate(read_frames(source, count) if places else ()):
            height, width = frame.shape[:2]
            for k in wanted.get(index, ()):
                box = places[k].box
                side = max((box.right - box.left) * width, (box.bottom - box.top) * height)
                side = max(16, round(2 * side))
                centre = ((box.left + box.right) * width / 2, (box.top + box.bottom) * height / 2)
                self.patches[k, index] = cv2.getRectSubPix(frame, (side, side), centre)
            self.last = frame if index == count - 1 else None

    def tile(self, k: int, place: Place, index: int, reading: Reading, size: int) -> np.ndarray:
        """One place in one photo. The border says what the program made of it."""
        out = cv2.resize(self.patches[k, index], (size, size), interpolation=cv2.INTER_CUBIC)
        box = place.seen[index]
        colour = COUNTED if box and box.label == 2 else LOOK if index in place.look else QUIET
        cv2.rectangle(out, (2, 2), (size - 3, size - 3), colour, 5)
        write(out, f"{reading.hours:.1f} h", 13, 27 if size < 300 else 36, size / 340 + 0.05)
        return out

    def pair(self, k: int, place: Place, indices: Sequence[int],
             readings: Sequence[Reading]) -> bytes:
        return photo(np.hstack([self.tile(k, place, i, readings[i], 360) for i in indices]))

    def strip(self, k: int, place: Place, readings: Sequence[Reading]) -> bytes:
        tiles = [self.tile(k, place, i, readings[i], 180)
                 for i in strip_photos(place, len(readings))]
        tiles += [np.full_like(tiles[0], 12)] * (-len(tiles) % 4)
        return photo(np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))

    def dish(self, place: Place, places: Sequence[Place]) -> bytes:
        """The last photo with the numbers of all seeds, this one marked."""
        scale = 720 / self.last.shape[1]
        out = cv2.resize(self.last, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        height, width = out.shape[:2]
        for other in places:
            box, mine = other.box, other is place
            a = round(box.left * width) - 6, round(box.top * height) - 6
            b = round(box.right * width) + 6, round(box.bottom * height) + 6
            for shade, extra in ((OUTLINE, 3), (LOOK if mine else WHITE, 0)):
                cv2.rectangle(out, a, b, shade, (4 if mine else 1) + extra, cv2.LINE_AA)
            write(out, str(other.number), a[0] + 5, a[1] + 26, 0.9)
        return photo(out)


def record(k: int, place: Place, places: Sequence[Place], pictures: Pictures,
           readings: Sequence[Reading]) -> Entry:
    last, first = len(readings) - 1, place.first
    if first:
        shots = [("The photo before, and the first one counted",
                  pictures.pair(k, place, (first - 1, first), readings))]
    else:
        shots = [("First and last photo", pictures.pair(k, place, (0, last), readings))]
    around = "around that hour" if first is not None else \
        "around the doubtful one" if place.signs() else "over the whole time"
    shots += [(f"Photos {around} (violet: counted, pink: to look at)",
               pictures.strip(k, place, readings)),
              ("Its place on the dish", pictures.dish(place, places))]
    facts = {}
    if first is not None:
        after = [box for box in place.seen[first:] if box]
        facts["Counted as sprouted in"] = (f"{sum(box.label == 2 for box in after)} of "
                                           f"{len(place.seen) - first} photos from then on")
    if place.look:
        facts["Photos to look at"] = spoken(place.look, readings)
    moment = readings[first if place.sprouted else last].hours * 3600
    return Entry(str(place.number), f"Seed {place.number}", start=moment,
                 value=readings[first].hours if place.sprouted else None,
                 result="sprouted" if place.sprouted else "not sprouted",
                 doubt=doubt(place, readings), pictures=shots, facts=facts)


def write_page(out: Path, page: LogbookPage, source: Path, readings: Sequence[Reading],
               detections: Sequence[Sequence[Seed]], tips: Sequence[Sequence[Seed]]) -> Path:
    """``readings``: with the review cues, one per photo, like ``detections`` and ``tips``."""
    places = follow(detections, tips, readings)
    pictures = Pictures(source, places, len(readings))
    entries = sorted((record(k, place, places, pictures, readings)
                      for k, place in enumerate(places)), key=lambda entry: entry.start)

    seconds = [reading.hours * 3600 for reading in readings]
    half = (seconds[1] - seconds[0]) / 2 if len(seconds) > 1 else 0.0
    spans = []
    for kind, label in ((False, "photos to look at"), (True, "no count")):
        chosen = [r.index for r in readings if (r.percent is None) == kind and (kind or r.review)]
        spans += [Span(max(0.0, seconds[a] - half), min(seconds[-1], seconds[b] + half), label)
                  for a, b in stretches(chosen)]

    total = len(places)
    reached = next((r.hours for r in readings if r.percent is not None and r.percent >= 50), None)
    look = sum(bool(reading.review) for reading in readings)
    curve = Curve("Sprouted seeds", f"of {total}", [
        (second, None if reading.percent is None else reading.sprouted)
        for second, reading in zip(seconds, readings, strict=True)],
        marks=[(total / 2, "Half of the seeds"), (total, f"All {total} seeds")] if total else [],
        digits=0)
    return write_logbook(
        out, page, seconds[-1], entries, curves=[curve], results=RESULTS,
        value=Value("First seen sprouted", "h", fixable=True), noun=("seed", "seeds"),
        hours=True, spans=sorted(spans, key=lambda span: span.start), totals=[
            Total(f"Sprouted, of {total} seeds", "count", result="sprouted"),
            Total("Share", "share"),
            Total("First sprout", "min", result="sprouted"),
            Total("Latest sprout", "max", result="sprouted"),
            Total("Half of the seeds, as counted",
                  fixed="not yet" if reached is None else f"{reached:.1f} h"),
            Total("Photos to look at", fixed=f"{look} of {len(readings)}")])
