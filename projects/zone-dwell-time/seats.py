"""Who sat where, and for how long, when other people keep walking through the picture.

``logic.py`` measures a visit as long as the tracker keeps its number. That is right for people
who cross a zone, and wrong for people who sit at a table for twenty minutes: whenever somebody
stands in front of them the tracker loses them and starts a new number, and one stay becomes ten.
This file joins the pieces again. It uses what sitting people have and walking people do not:
they stay where they are. It works on the finished recording, so it may look ahead.

1. :func:`still_pieces` - the stretches in which a track's head keeps its place. The head, because
   a passer-by hides the legs first: the lower edge of the box jumps, the upper edge does not.
2. :func:`join_pieces` - a piece that starts where another one stopped is the same stay, when the
   time between them is short, or when somebody else covered the seat meanwhile.
3. :func:`find_stays` - a stay belongs to the zone its feet were in. Short ones are people who
   stopped for a moment.

Distances are in box widths, so they do not depend on the size of the picture. A gap in which the
seat was covered cannot be told apart from somebody leaving and somebody else sitting down behind
the same back; such stays say how long they were covered, for a person to check.

Unit-tested on synthetic tracks (``tests/test_zone_dwell_seats.py``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class SeatRules:
    """Thresholds; see the module text."""

    __pydantic_config__ = {"extra": "forbid"}  # a misspelt key in config.yaml is an error

    still_distance: float = 0.35
    """Still: the head stays within this many box widths of where it was."""
    still_seconds: float = 3.0
    join_distance: float = 0.45
    """Join two pieces whose heads are at most this far apart (box widths)."""
    feet_distance: float = 1.2
    """... and whose lower edges are at most this far apart. Somebody in front of a table can have
    the head in the same spot of the picture, but the feet are much nearer to the camera."""
    empty_seconds: float = 20.0
    """A seat that could be seen and showed nobody for this long in all has been left."""
    covered_share: float = 0.3
    """The seat cannot be seen while somebody's box covers this much of its upper half."""
    hidden_seconds: float = 180.0
    """Longest gap that is joined, however well the seat was covered. It is never longer than the
    person had been seen before: a glimpse does not reserve a seat."""
    min_stay_seconds: float = 30.0
    min_seen: float = 0.3
    """A stay of which less than this share was seen is dropped."""


@dataclass
class Piece:
    """A stretch in which one track kept its place."""

    t: np.ndarray
    box: np.ndarray
    track: int = 0
    """Number of the track it was cut from, for the caller."""

    @property
    def head(self) -> np.ndarray:
        """``(n, 2)`` middle of the upper edge of the box."""
        return np.column_stack([(self.box[:, 0] + self.box[:, 2]) / 2, self.box[:, 1]])

    @property
    def width(self) -> float:
        return max(float(np.median(self.box[:, 2] - self.box[:, 0])), 1.0)


@dataclass
class Stay:
    """One person in one place."""

    pieces: list[Piece]
    zone: str = ""
    cut_start: bool = False
    """Already there when the recording began."""
    cut_end: bool = False
    """Still there when it stopped."""

    @property
    def start(self) -> float:
        return float(self.pieces[0].t[0])

    @property
    def end(self) -> float:
        return max(float(piece.t[-1]) for piece in self.pieces)

    @property
    def seconds(self) -> float:
        return self.end - self.start

    def gaps(self, step: float) -> list[tuple[float, float]]:
        """``(from, to)``: when the person was not found."""
        times = np.unique(np.concatenate([piece.t for piece in self.pieces]))
        return [(float(times[k]), float(times[k + 1]))
                for k in np.flatnonzero(np.diff(times) > 1.5 * step)]

    def seen(self, step: float) -> float:
        """Seconds in which the person was found."""
        return len(np.unique(np.concatenate([piece.t for piece in self.pieces]))) * step


def still_pieces(t: np.ndarray, box: np.ndarray, rules: SeatRules, step: float,
                 track: int = 0, memory: float = 10.0) -> list[Piece]:
    """Cut a track into the stretches in which the head keeps its place.

    The place is the median of the last ``memory`` seconds, so somebody who slowly leans over
    stays one piece. A single jump, there and back, is a wrong box and does not end a piece.
    """
    head = np.column_stack([(box[:, 0] + box[:, 2]) / 2, box[:, 1]])
    width = np.maximum(box[:, 2] - box[:, 0], 1.0)
    back = max(2, round(memory / step))
    pieces: list[Piece] = []
    first = 0
    while first < len(t):
        stop = first + 1
        while stop < len(t):
            recent = slice(max(first, stop - back), stop)
            place = np.median(head[recent], axis=0)
            reach = rules.still_distance * float(np.median(width[recent]))
            ahead = np.linalg.norm(head[stop:stop + 3] - place, axis=1)
            if t[stop] - t[stop - 1] > rules.empty_seconds or ahead.min() > reach:
                break
            stop += 1
        if t[stop - 1] - t[first] >= rules.still_seconds:
            pieces.append(Piece(t[first:stop], box[first:stop], track))
            first = stop
        else:
            first += 1
    return pieces


def covered(seat: np.ndarray, boxes: np.ndarray, share: float) -> bool:
    """Is at least ``share`` of the seat's upper half behind one of these boxes?"""
    if len(boxes) == 0:
        return False
    x0, y0, x1, y1 = seat
    y1 = y0 + (y1 - y0) / 2
    across = np.minimum(boxes[:, 2], x1) - np.maximum(boxes[:, 0], x0)
    down = np.minimum(boxes[:, 3], y1) - np.maximum(boxes[:, 1], y0)
    shared = np.clip(across, 0, None) * np.clip(down, 0, None)
    return bool(shared.max() >= share * max((x1 - x0) * (y1 - y0), 1.0))


def join_pieces(pieces: Sequence[Piece], frames: Mapping[int, np.ndarray], rules: SeatRules,
                step: float) -> list[Stay]:
    """Chain pieces that follow each other in one place.

    ``frames``: every box of the picture by frame number (``round(t / step)``), to see whether a
    seat was covered. The nearest place wins, and each piece belongs to one stay.
    """
    done: list[Stay] = []
    waiting: list[tuple[Stay, float, Seat]] = []
    """Stays that may go on, with their end and their seat."""
    nobody = np.zeros((0, 4))
    for piece in sorted(pieces, key=lambda p: float(p.t[0])):
        begins, ends = float(piece.t[0]), float(piece.t[-1])
        done += [stay for stay, end, _ in waiting if begins - end > rules.hidden_seconds]
        waiting = [entry for entry in waiting if begins - entry[1] <= rules.hidden_seconds]
        begin = np.median(piece.head[:round(10 / step)], axis=0)
        feet = lowest(piece.box)
        best: tuple[float, int] | None = None
        for index, (stay, end, seat) in enumerate(waiting):
            gap = begins - end
            if gap < -rules.still_seconds or ends <= end:
                continue
            away = float(np.linalg.norm(begin - seat.head)) / seat.width
            if away > rules.join_distance \
                    or abs(feet - seat.box[3]) > rules.feet_distance * seat.width:
                continue
            if gap > rules.empty_seconds:
                empty = step * sum(
                    not covered(seat.box, frames.get(number, nobody), rules.covered_share)
                    for number in range(round(end / step) + 1, round(begins / step)))
                if empty > rules.empty_seconds or gap > stay.seen(step):
                    continue
            if best is None or away < best[0]:
                best = away, index
        if best is None:
            stay = Stay([piece])
        else:
            stay = waiting.pop(best[1])[0]
            stay.pieces.append(piece)
        waiting.append((stay, stay.end, seat_of(stay, step)))
    return done + [stay for stay, _, _ in waiting]


def merge_doubles(stays: Sequence[Stay], rules: SeatRules, step: float) -> list[Stay]:
    """Two stays at one time in one place are one person: a detector sometimes puts two boxes on
    somebody, or a track comes back before the passer-by who took its number has left."""
    result: list[tuple[Stay, Seat]] = []
    for stay in sorted(stays, key=lambda s: s.start):
        seat = seat_of(Stay(stay.pieces[:1]), step)  # where it began: that is when both were seen
        for number, (other, chair) in enumerate(result):
            size = max(seat.width, chair.width)
            away = float(np.linalg.norm(seat.head - chair.head))
            if stay.start <= other.end and away <= rules.join_distance * size \
                    and abs(seat.box[3] - chair.box[3]) <= rules.feet_distance * size:
                other.pieces = sorted([*other.pieces, *stay.pieces], key=lambda p: float(p.t[0]))
                result[number] = other, seat_of(other, step)
                break
        else:
            result.append((stay, seat_of(stay, step)))
    return [stay for stay, _ in result]


def lowest(box: np.ndarray) -> float:
    """The lower edge when the legs can be seen: something in front only ever raises it."""
    return float(np.quantile(box[:, 3], 0.8))


@dataclass(frozen=True)
class Seat:
    """Where somebody has been sitting lately."""

    head: np.ndarray
    width: float
    box: np.ndarray


def seat_of(stay: Stay, step: float, seconds: float = 60.0) -> Seat:
    """Medians over the last ``seconds`` in which the person was seen, so one short wrong piece
    does not move the seat."""
    box = np.concatenate([piece.box for piece in stay.pieces[-6:]])[-round(seconds / step):]
    middle = np.median(box, axis=0)
    middle[3] = lowest(box)
    return Seat(np.array([(middle[0] + middle[2]) / 2, middle[1]]),
                max(float(middle[2] - middle[0]), 1.0), middle)


def find_stays(tracks: Sequence[tuple[np.ndarray, np.ndarray]],
               zones: Sequence[tuple[str, np.ndarray]], rules: SeatRules, start: float,
               stop: float, step: float, height: float = float("inf")) -> list[Stay]:
    """All stays of one recording (from ``start`` to ``stop``), in the order they began.

    ``tracks``: ``(times, boxes)`` of every track; ``zones``: ``(name, polygon)`` in pixels;
    ``step``: seconds from one frame to the next; ``height``: of the picture.
    """
    frames: dict[int, list] = {}
    for times, boxes in tracks:
        for t, box in zip(times, boxes, strict=True):
            frames.setdefault(round(float(t) / step), []).append(box)
    stacked = {number: np.array(boxes) for number, boxes in frames.items()}
    pieces = [piece for number, (times, boxes) in enumerate(tracks)
              for piece in still_pieces(np.asarray(times), np.asarray(boxes, float), rules, step,
                                        number)]
    result = []
    for stay in merge_doubles(join_pieces(pieces, stacked, rules, step), rules, step):
        stay.zone = zone_of(stay, zones, height)
        if not stay.zone or stay.seconds < rules.min_stay_seconds \
                or stay.seen(step) < rules.min_seen * stay.seconds:
            continue
        stay.cut_start = stay.start - start <= rules.still_seconds
        stay.cut_end = stop - stay.end <= rules.empty_seconds
        result.append(stay)
    return sorted(result, key=lambda stay: stay.start)


def zone_of(stay: Stay, zones: Sequence[tuple[str, np.ndarray]], height: float) -> str:
    """The zone the feet were in most, if they were in one for at least a third of the time."""
    box = np.concatenate([piece.box for piece in stay.pieces])
    feet = np.column_stack([(box[:, 0] + box[:, 2]) / 2, np.minimum(box[:, 3], height - 1)])
    shares = [(share_inside(feet, polygon), -k, name) for k, (name, polygon) in enumerate(zones)]
    share, _, name = max(shares)
    return name if share >= 1 / 3 else ""


def share_inside(points: np.ndarray, polygon: np.ndarray) -> float:
    """Which share of the points lies in (or on the edge of) the polygon."""
    contour = np.asarray(polygon, np.float32).reshape(-1, 1, 2)
    return float(np.mean([cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0
                          for x, y in points]))
