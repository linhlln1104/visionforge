"""The count sheet: a number that a person can check. One small picture of every single thing that
was counted, in order, next to the video, with the doubtful ones first, corrections that change the
total at once, and a spot check that says how far the number can be trusted.

A project whose product is a number of things (vehicles over a line, pieces on a belt, animals,
fruit) feeds a :class:`TallyRecorder` while the video runs, and it writes one HTML file
(``tally.html``) that opens with a double click and needs no server::

    recorder = TallyRecorder(info, page, class_names, counter)       # counter: LineCounter or None
    ...
    remember_class(detections)                                       # before the tracker
    tracked = tracker.update(detections)
    recorder.add(frame, index, tracked, counter.update(tracked, frame_index=index))
    ...
    recorder.write(out, noun=("vehicle", "vehicles"))

With a line, a thing is counted when it crosses, and the page also shows **the line over time**:
the pixels under the line, side by side for every frame. Whatever crossed left its picture there,
so one without a number was missed. Without a line, a thing is counted from the moment the project
believes its track, and ``still=True`` says that the things keep their places and the camera moves:
one added by hand then moves along with its neighbours.

Nothing on the page is decided here: which tracks count comes from the project. The recorder only
notes what the program itself was unsure about (:meth:`TallyRecorder.reasons`). A project adds what
it knows itself through ``explain``, and may skip the recorder and hand over its own
:class:`Thing` records to :func:`write_tally`. ``projects/*/sheet_page.py`` are the users.
"""

from __future__ import annotations

import base64
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import supervision as sv
from pydantic import Field, field_validator

from core.config import StrictModel
from core.counting import Crossing, LineCounter, in_direction
from core.logbook import photo
from core.recording import Clock, ClockPoint, PageClip, check_clock, write_page
from core.video import VideoInfo

TEMPLATE = Path(__file__).with_name("tally.html")
SEEN_CLASS = "tally_class"
"""Key in ``sv.Detections.data``: the class the model gave on this frame, before the tracker's
vote."""

SAMPLES_PER_SECOND = 10
"""How often the page keeps the box of a thing; it moves in a straight line in between."""
SCAN_HEIGHT = 108
SCAN_TILE = 3000
"""Columns of the line over time in one picture."""
PICTURE = (4, 3)

LOW_SCORE = 0.6
"""A score below this share of the median score of all counted things is low."""
SHORT_SECONDS = 0.5
LOST_SECONDS = 0.5
CLASS_SHARE = 0.75
"""A class that got less than this share of the model's votes is in doubt."""
OVERLAP = 0.3
"""Two boxes that share this much of the smaller one hide each other."""
OTHER_SIZE = 1.7
"""This many times larger or smaller than the others, where all are of one size."""
NEAR = 1.0
"""In sizes of the box: this close to the line, or to where another track ended."""

Box = tuple[float, float, float, float]
Explain = Callable[["Track"], tuple[Sequence[str], Mapping[str, str]]]


class TallyPage(StrictModel):
    """What the page says and how it carries the video (``page:`` in a project's config)."""

    title: str = "Count sheet"
    note: str = ""
    """Under the title: where the video is from, its licence, what the number is not. Web
    addresses become links."""
    kinds: list[str] = Field(default_factory=list)
    """More classes a person can choose, such as ``[van, pickup]``. The model does not know
    them."""
    ways: dict[Literal["in", "out"], str] = Field(default_factory=dict)
    """What the two directions are called here."""
    expected: int | None = Field(None, ge=0)
    """How many there should be, or how many make a batch. It can be typed on the page too."""
    clock: list[ClockPoint] = Field(default_factory=lambda: [ClockPoint()], min_length=1)
    """Time of day at the start, and again after every break in the recording. Without it the page
    counts from 0:00."""
    width: int = Field(960, ge=160)
    fps: float = Field(30.0, gt=0)
    crf: int = Field(27, ge=0, le=51)
    embed_mb: float = Field(40.0, ge=0)
    """A larger video is written next to the page instead of into it."""

    @field_validator("clock")
    @classmethod
    def _forward(cls, points: list[ClockPoint]) -> list[ClockPoint]:
        check_clock(points)
        return points

    def elsewhere(self, video: bool, line: bool, keep: Collection[str] = ()) -> TallyPage:
        """The page for one's own ``video`` or ``line``: without what is only true of the sample,
        its note and the names of its two directions. ``keep``: settings (``page.note``) that were
        given by hand and stay."""
        change: dict[str, object] = {}
        if video and "page.note" not in keep:
            change["note"] = ""
        if (video or line) and not any(key.startswith("page.ways") for key in keep):
            change["ways"] = {}
        return self.model_copy(update=change)


@dataclass
class Thing:
    """One thing that was counted, or that was seen and not counted."""

    id: str
    kind: str
    at: float
    """The second it was counted; for one that was not, the second that shows it best."""
    boxes: Sequence[tuple[float, float, float, float] | None]
    """Its box (pixels of the source) every ``step`` seconds from ``start``; ``None`` where it was
    not seen."""
    start: float = 0.0
    way: str = ""
    """``in``, ``out`` or nothing."""
    counted: bool = True
    picture: bytes = b""
    """JPEG, 4:3."""
    spot: Box | None = None
    """Where it is in the picture (x0, y0, x1, y1), as fractions."""
    doubt: Sequence[str] = ()
    """Why a person should look at it, in plain words. Such things wait in "To check". ``{id}`` of
    another thing in braces becomes its number on the page."""
    twin: str = ""
    """The id of another thing that may be the same one: the page asks."""
    score: float | None = None
    facts: Mapping[str, str] = field(default_factory=dict)


@dataclass
class Track:
    """What the recorder knows of one track."""

    id: int
    first: int
    """Frame it was seen first."""
    last: int
    first_box: Box
    last_box: Box
    frames: int = 0
    scores: float = 0.0
    votes: Counter[int] = field(default_factory=Counter)
    """Class id -> sum of the scores with which the model gave that class."""
    kind: int = -1
    boxes: dict[int, Box] = field(default_factory=dict)
    """Sample number -> box, ``SAMPLES_PER_SECOND`` times a second."""
    lost: int = 0
    """Longest run of frames it was not seen on its way."""
    whole: bool = False
    """It was at least once completely in the picture."""
    reached: int = 0
    """Frame from which the project believes it (``min_frames``)."""
    crossing: Crossing | None = None
    count_box: Box | None = None
    """Its box when it crossed."""
    count_score: float = 0.0
    jumped: float = 0.0
    """Seconds it had not been seen when it crossed, or -1 for a leap longer than itself."""
    beside: tuple[int, float] | None = None
    """The track on the line at the same moment that shared most of its box, and how much."""
    picture: np.ndarray | None = None
    picture_value: float = -1.0
    spot: Box | None = None

    @property
    def score(self) -> float:
        """The model's score when it crossed; without a line, the mean of all frames."""
        return self.count_score if self.crossing else self.scores / max(1, self.frames)


def remember_class(detections: sv.Detections) -> None:
    """Keep the model's own class of this frame, so that the recorder can say how sure the class
    is. Call it before the tracker, which replaces the class by a vote."""
    detections.data[SEEN_CLASS] = (np.empty(0, dtype=int) if detections.class_id is None
                                   else np.array(detections.class_id, dtype=int))


def size(box: Sequence[float]) -> float:
    """Side of the square with the area of the box."""
    return float(max(1e-6, (box[2] - box[0]) * (box[3] - box[1])) ** 0.5)


def middle(box: Sequence[float]) -> np.ndarray:
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def overlap(a: Sequence[float], b: Sequence[float]) -> float:
    """Shared area as a part of the smaller box."""
    wide = min(a[2], b[2]) - max(a[0], b[0])
    high = min(a[3], b[3]) - max(a[1], b[1])
    if wide <= 0 or high <= 0:
        return 0.0
    return float(wide * high / max(1e-6, min(size(a), size(b)) ** 2))


def cutout(frame: np.ndarray, box: Sequence[float], zoom: float = 1.35
           ) -> tuple[np.ndarray, Box]:
    """The thing with a little of what is around it, 4:3, as a copy, and where the box is in it,
    as fractions."""
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = (float(v) for v in box)
    ratio = PICTURE[0] / PICTURE[1]
    h = min(height, width / ratio, max(24.0, (y1 - y0) * zoom, (x1 - x0) * zoom / ratio))
    w = h * ratio
    left = float(np.clip((x0 + x1 - w) / 2, 0, width - w))
    top = float(np.clip((y0 + y1 - h) / 2, 0, height - h))
    spot = tuple(round(float(np.clip(v, 0, 1)), 3) for v in (
        (x0 - left) / w, (y0 - top) / h, (x1 - left) / w, (y1 - top) / h))
    return frame[int(top):round(top + h), int(left):round(left + w)].copy(), spot


class LineScan:
    """The line over time: what lay under the line, one column per frame. The end of the line that
    is higher in the picture (or further left, for a level line) is at the top."""

    def __init__(self, start: tuple[int, int], end: tuple[int, int], info: VideoInfo) -> None:
        level = abs(end[0] - start[0]) > abs(end[1] - start[1])
        self.top, self.bottom = sorted((start, end), key=lambda p: p[0] if level else p[1])
        self.every = max(1, round(info.fps / 30))
        self.rate = info.fps / self.every
        across = np.linspace(self.top, self.bottom, SCAN_HEIGHT, dtype=np.float32)
        self._x = np.clip(across[:, :1], 0, info.width - 1)
        self._y = np.clip(across[:, 1:], 0, info.height - 1)
        self.columns: list[np.ndarray] = []

    def add(self, frame: np.ndarray, index: int) -> None:
        due = index // self.every + 1
        if due <= len(self.columns):
            return
        column = cv2.remap(frame, self._x, self._y, cv2.INTER_LINEAR)
        while len(self.columns) < due:  # a live source skips frames; the picture keeps time
            self.columns.append(column)

    def pictures(self) -> list[bytes]:
        return [photo(np.hstack(self.columns[k:k + SCAN_TILE]), SCAN_TILE, 82)
                for k in range(0, len(self.columns), SCAN_TILE)]


class TallyRecorder:
    """Keeps what the page needs while the video runs: a small copy of the video, the box of every
    track over time, one picture of each, the line over time."""

    def __init__(self, info: VideoInfo, page: TallyPage, names: Mapping[int, str],
                 counter: LineCounter | None = None, *, min_frames: int = 1, still: bool = False,
                 same_size: bool = False, score_label: str = "Score") -> None:
        """``min_frames``: without a line, a track counts from this many frames on.
        ``same_size``: all things are of one size, so that a much larger one may be two.
        ``score_label``: what the model's score means here ("Likeness")."""
        self.info, self.page, self.names = info, page, dict(names)
        self.counter = counter
        self.min_frames, self.still, self.same_size = min_frames, still, same_size
        self.score_label = score_label
        self.clip = PageClip(info, page.width, page.fps, page.crf)
        self.scan = None if counter is None else LineScan(counter.start, counter.end, info)
        self.every = max(1, round(info.fps / SAMPLES_PER_SECOND))
        self.tracks: dict[int, Track] = {}
        self.level: list[tuple[float, int]] = []
        self.frames = 0

    # -- while the video runs ----------------------------------------------------------------

    def add(self, frame: np.ndarray, index: int, tracked: sv.Detections,
            crossings: Iterable[Crossing] = (), in_view: int | None = None) -> None:
        """One frame (without drawings), its tracks, and the crossings counted on it.
        ``in_view``: how many are in the picture now, as the project reports it."""
        self.frames = index + 1
        self.clip.add(frame, index)
        if self.scan is not None:
            self.scan.add(frame, index)
        if in_view is not None and (not self.level or self.level[-1][1] != in_view):
            self.level.append((index / self.info.fps, int(in_view)))
        if len(tracked) == 0:
            return
        boxes = [tuple(float(v) for v in box) for box in tracked.xyxy]
        ids = [int(number) for number in tracked.tracker_id]
        seen = tracked.data.get(SEEN_CLASS, tracked.class_id)
        scores = np.ones(len(ids)) if tracked.confidence is None else tracked.confidence
        crossed = {crossing.tracker_id: crossing for crossing in crossings}
        for n, (number, box) in enumerate(zip(ids, boxes, strict=True)):
            track = self.tracks.get(number)
            if track is None:
                track = self.tracks[number] = Track(number, index, index, box, box)
            before, last = track.last, track.last_box
            track.lost = max(track.lost, index - before - 1)
            track.last, track.last_box = index, box
            track.frames += 1
            track.scores += float(scores[n])
            track.votes[int(seen[n])] += float(scores[n])
            track.kind = int(tracked.class_id[n])
            if track.frames <= self.min_frames:
                track.reached = index
            track.boxes.setdefault(index // self.every, box)
            inside = not self.cut_off(box)
            track.whole |= inside
            if number in crossed:
                track.crossing, track.count_box = crossed[number], box
                track.count_score = float(scores[n])
                away = float(np.linalg.norm(middle(box) - middle(last)))
                track.jumped = (index - before) / self.info.fps if index - before > 1 else (
                    -1.0 if away > size(box) else 0.0)
                track.beside = max(((other, overlap(box, b)) for other, b in
                                    zip(ids, boxes, strict=True)
                                    if other != number and self.on_line(b)),
                                   key=lambda pair: pair[1], default=None)
                track.picture, track.spot = cutout(frame, box)
                track.picture_value = float("inf")
            else:
                value = float(scores[n]) * size(box) * (1.0 if inside else 0.4)
                if value > track.picture_value * 1.1:  # not a new copy for every pixel it grows
                    track.picture, track.spot = cutout(frame, box)
                    track.picture_value = value

    def cut_off(self, box: Sequence[float], margin: float = 2.0) -> bool:
        return (box[0] <= margin or box[1] <= margin or box[2] >= self.info.width - 1 - margin
                or box[3] >= self.info.height - 1 - margin)

    def on_line(self, box: Sequence[float]) -> bool:
        """The line runs through the box."""
        if self.counter is None:
            return False
        x0, y0, x1, y1 = (round(v) for v in box)
        return cv2.clipLine((x0, y0, max(1, x1 - x0), max(1, y1 - y0)), self.counter.start,
                            self.counter.end)[0]

    # -- afterwards --------------------------------------------------------------------------

    def side(self, box: Sequence[float]) -> tuple[float, float]:
        """Where the middle of a box is, seen from the line: ``(distance, place)``. The distance is
        in pixels, positive on the side "in" leads to; the place is 0 to 1 between the ends."""
        assert self.counter is not None
        start = np.array(self.counter.start, dtype=float)
        along = np.array(self.counter.end, dtype=float) - start
        point = middle(box) - start
        ahead = in_direction(self.counter.start, self.counter.end)
        return float(point @ ahead), float(point @ along / max(1e-6, along @ along))

    def ended(self, track: Track) -> bool:
        """Its track broke off in the middle of the picture, before the video was over."""
        return (self.frames - 1 - track.last > 0.2 * self.info.fps
                and not self.cut_off(track.last_box, 6))

    def began(self, track: Track) -> bool:
        return track.first > 0.2 * self.info.fps and not self.cut_off(track.first_box, 6)

    def follows(self, later: Track, earlier: Track) -> bool:
        """``later`` appears where and when ``earlier`` was lost."""
        wait = (later.first - earlier.last) / self.info.fps
        if later.id == earlier.id or not -0.1 <= wait <= 1.0 or not self.ended(earlier):
            return False
        a, b = size(earlier.last_box), size(later.first_box)
        apart = float(np.linalg.norm(middle(earlier.last_box) - middle(later.first_box)))
        return 0.5 <= a / b <= 2 and apart <= NEAR * max(a, b)

    def missed(self, track: Track) -> str:
        """Why a track that was not counted may have crossed the line all the same."""
        if self.counter is None:
            return ""
        near = NEAR * size(track.last_box)
        begin, place0 = self.side(track.first_box)
        end, place1 = self.side(track.last_box)
        if self.ended(track) and 0 <= place1 <= 1 and abs(end) < near \
                and abs(end) < abs(begin) and begin * end > 0:
            return "lost just before the line"
        if self.began(track) and 0 <= place0 <= 1 and abs(begin) < near \
                and abs(end) > abs(begin) and begin * end > 0:
            return "first seen just behind the line, so it may have crossed unseen"
        return ""

    def left_out(self, track: Track) -> str:
        """Why a track was not counted, in plain words."""
        if self.counter is None:
            return f"seen for only {track.frames / self.info.fps:.1f} s"
        begin, end = (abs(self.side(box)[0]) for box in (track.first_box, track.last_box))
        if end >= begin and not self.began(track):
            return "already past the line when it was first seen"
        if end < begin and self.frames - 1 - track.last <= 0.2 * self.info.fps:
            return "not at the line yet when the recording ends"
        return "did not cross the line"

    def reasons(self, track: Track, kind: int, usual: tuple[float, float]) -> list[str]:
        """What the program itself was unsure about in a counted thing. ``usual``: median score and
        median size of all counted things."""
        fps, found = self.info.fps, []
        score, typical = usual
        if track.score < LOW_SCORE * score:
            found.append(f"low {self.score_label.lower()}: {track.score:.2f}, the others have "
                         f"{score:.2f}")
        if track.frames < SHORT_SECONDS * fps and self.began(track) and self.ended(track):
            found.append(f"seen for only {track.frames / fps:.1f} s")
        if track.crossing is not None:
            if track.jumped < 0:
                found.append("it leapt over the line from one frame to the next")
            elif track.jumped >= LOST_SECONDS / 2:
                found.append(f"not seen for {track.jumped:.1f} s when it crossed: another one may "
                             "have taken its number")
            if track.beside is not None and track.beside[1] >= OVERLAP:
                other = self.tracks[track.beside[0]]
                again = other.beside is not None and other.beside[0] == track.id \
                    and other.beside[1] >= OVERLAP
                if not again or (other.crossing.frame_index, other.id) < (
                        track.crossing.frame_index, track.id):  # say it once per pair
                    found.append(f"crossed close to {{{other.id}}}, one partly hides the other")
            if self.cut_off(track.count_box):
                found.append("cut off by the edge of the picture when it crossed")
        else:
            if track.lost >= LOST_SECONDS * fps:
                found.append(f"lost for {track.lost / fps:.1f} s on the way, so it may be two")
            if not track.whole:
                found.append("never completely in the picture")
        share = track.votes[kind] / max(1e-6, sum(track.votes.values()))
        if share < CLASS_SHARE:
            other = max((k for k in track.votes if k != kind), key=track.votes.get)
            found.append(f"seen as {self.names.get(kind, kind)} {share:.0%} of the time, as "
                         f"{self.names.get(other, other)} "
                         f"{track.votes[other] / sum(track.votes.values()):.0%}")
        if self.same_size:
            ratio = (size(track.count_box or track.last_box) / typical) ** 2
            if ratio > OTHER_SIZE:
                found.append(f"{ratio:.1f} times the size of the others: perhaps two together")
            elif ratio < 1 / OTHER_SIZE:
                found.append(f"{ratio:.1f} times the size of the others: perhaps only a part")
        return found

    def things(self, counted: Mapping[int, int] | None = None, explain: Explain | None = None
               ) -> list[Thing]:
        """One record per track. ``counted``: track -> class of those that count (default: those
        that crossed the line). ``explain(track)`` returns more doubts and facts."""
        fps = self.info.fps
        if counted is None:
            counted = {t.id: t.crossing.class_id for t in self.tracks.values() if t.crossing}
        chosen = [self.tracks[number] for number in counted if number in self.tracks]
        usual = (float(np.median([t.score for t in chosen])),
                 float(np.median([size(t.count_box or t.last_box) for t in chosen]))) \
            if chosen else (0.0, 1.0)
        found = []
        for track in self.tracks.values():
            on = track.id in counted
            if not on and track.frames < max(3, 0.1 * fps):
                continue  # a flicker
            kind = counted.get(track.id, track.kind)
            more, facts = explain(track) if explain else ((), {})
            twin = next((t.id for t in chosen if on and self.follows(track, t)), None) \
                if self.counter is None or track.crossing is not None else None
            if on:
                doubt = [*self.reasons(track, kind, usual), *more]
                if twin is not None:
                    doubt.insert(0, f"it appears where {{{twin}}} was lost: maybe the same one")
                at = track.crossing.frame_index if track.crossing else track.reached
            else:
                missed = self.missed(track)
                doubt = [missed] if missed else []
                at, facts = self.closest(track), {"Not counted": self.left_out(track), **facts}
            first = min(track.boxes)
            found.append(Thing(
                str(track.id), self.names.get(kind, str(kind)), at / fps,
                [track.boxes.get(k) for k in range(first, max(track.boxes) + 1)],
                first * self.every / fps, self.way(track), on, photo(track.picture, 200, 82),
                track.spot, doubt, "" if twin is None else str(twin), round(track.score, 3),
                {**facts, "Seen for": f"{track.frames / fps:.1f} s",
                 "In the video": f"#{track.id}"}))
        return sorted(found, key=lambda thing: thing.at)

    def closest(self, track: Track) -> int:
        """The frame at which a track that did not count is nearest to the line, or largest."""
        def value(k: int) -> float:
            box = track.boxes[k]
            return size(box) if self.counter is None else -abs(self.side(box)[0])
        return max(track.first, max(track.boxes, key=value) * self.every)

    def way(self, track: Track) -> str:
        if track.crossing is not None:
            return track.crossing.direction
        if self.counter is None:
            return ""
        return "in" if self.side(track.last_box)[0] >= self.side(track.first_box)[0] else "out"

    def write(self, out: str | Path, *, counted: Mapping[int, int] | None = None,
              explain: Explain | None = None, **words) -> dict[str, Path]:
        """Write the page to ``out``; ``words`` are those of :func:`tally_data`. Returns
        ``{"page": out}``, with ``"video"`` when the video was too large to go into it."""
        data = tally_data(
            self.page, self.info, self.frames / self.info.fps, self.things(counted, explain),
            step=self.every / self.info.fps, scale=(self.clip.width / self.info.width,
                                                    self.clip.height / self.info.height),
            counter=self.counter, scan=self.scan, level=self.level, still=self.still,
            score_label=self.score_label, **words)
        data |= {"width": self.clip.width, "height": self.clip.height, "fps": self.clip.fps}
        return write_page(TEMPLATE, Path(out), data, self.clip.take(), self.page.embed_mb)


def tally_data(page: TallyPage, info: VideoInfo, length: float, things: Sequence[Thing], *,
               step: float, noun: tuple[str, str] = ("thing", "things"),
               scale: tuple[float, float] = (1.0, 1.0), counter: LineCounter | None = None,
               scan: LineScan | None = None, level: Sequence[tuple[float, int]] = (),
               still: bool = False, expect: str = "", batch: str = "",
               fields: Sequence[str] = (), shown: Sequence[tuple[str, bytes]] = (),
               kind_label: str = "Class", score_label: str = "Score", where: str = "") -> dict:
    """Everything the page shows, without the video.

    ``level``: how many are in the picture, ``(second, number)`` at every change. ``expect``
    ("Cows expected"): the page asks how many there should be and says how many are missing.
    ``batch`` ("Bars per batch"): the same number cuts the count into batches. ``fields`` ("Gate",
    "Tree"): what a person writes into the record. ``shown``: pictures the program was asked to
    look for. ``where``: said after the number instead of "crossed the line" or "different ones
    seen"."""
    ids = [thing.id for thing in things]
    if len(set(ids)) != len(ids):
        raise ValueError("every thing needs its own id")
    clock = Clock(page.clock)
    sx, sy = scale
    order = {thing.id: n for n, thing in enumerate((t for t in things if t.counted), start=1)}

    def said(text: str) -> str:
        for number in ids:
            text = text.replace(f"{{{number}}}",
                                f"No. {order[number]}" if number in order else f"#{number}")
        return text

    def small(box: Sequence[float] | None) -> list[int] | int:
        if box is None:
            return 0
        return [round(box[0] * sx), round(box[1] * sy), round(box[2] * sx), round(box[3] * sy)]

    line = None
    if counter is not None:
        top, bottom = (scan.top, scan.bottom) if scan else (counter.start, counter.end)
        ahead = in_direction(counter.start, counter.end)
        line = {"from": [top[0] * sx, top[1] * sy], "to": [bottom[0] * sx, bottom[1] * sy],
                "ahead": [round(float(v), 4) for v in ahead]}
    return {
        "title": page.title, "note": page.note, "noun": list(noun), "pace": 1,
        "width": round(info.width * sx), "height": round(info.height * sy), "fps": info.fps,
        "parts": clock.parts(length), "start": clock.points[0].seconds,
        "clock": page.clock != [ClockPoint()], "step": step, "still": still,
        "kinds": list(dict.fromkeys([*(t.kind for t in things if t.counted), *page.kinds,
                                     *(t.kind for t in things)])),
        "ways": {way: page.ways.get(way, way) for way in ("in", "out")} if counter else {},
        "where": where or ("crossed the line" if counter else "different ones seen"),
        "line": line, "level": [[round(t, 3), n] for t, n in level],
        "scan": None if scan is None or not scan.columns else {
            "rate": scan.rate, "tile": SCAN_TILE, "columns": len(scan.columns),
            "height": SCAN_HEIGHT,
            "pictures": [base64.b64encode(tile).decode() for tile in scan.pictures()]},
        "expect": expect, "batch": batch, "expected": page.expected, "fields": list(fields),
        "shown": [[caption, base64.b64encode(jpeg).decode()] for caption, jpeg in shown],
        "labels": {"kind": kind_label, "score": score_label},
        "things": [{
            "id": thing.id, "n": order.get(thing.id, 0), "kind": thing.kind, "way": thing.way,
            "at": round(thing.at, 3), "start": round(thing.start, 3),
            "boxes": [small(box) for box in thing.boxes], "counted": thing.counted,
            "picture": base64.b64encode(thing.picture).decode(), "spot": thing.spot,
            "doubt": [said(text) for text in thing.doubt], "twin": thing.twin,
            "score": thing.score, "facts": dict(thing.facts)} for thing in things],
    }


def write_tally(out: str | Path, page: TallyPage, info: VideoInfo, length: float,
                things: Sequence[Thing], clip: bytes, **words) -> dict[str, Path]:
    """The page without a recorder: ``clip`` is an H.264 video of ``length`` seconds with the size
    and frame rate of ``info``; ``words`` are those of :func:`tally_data`."""
    data = tally_data(page, info, length, things, **words)
    return write_page(TEMPLATE, Path(out), data, clip, page.embed_mb)
