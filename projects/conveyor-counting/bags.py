"""Which bags are on a belt: the decisions of the baggage register, without a model or a video.

A belt carries everything on it at the same speed. Take that motion out of the picture and every
bag has one fixed place on the belt, however often the camera loses it. That is what makes a bag
here (:func:`find_bags`): two tracks at the same place are one bag that was hidden for a while,
and something that does not keep its place is not on the belt, such as a case somebody carries.

* :func:`belt_travel` - how far the belt has moved, from the bags themselves;
* :func:`find_bags` - tracks to bags, with the moment each one passes the line;
* :func:`colour_words` - the colour of a bag in a word, or two when it lies between them;
* :class:`Unroller` - the whole belt as one long picture.

Distances are pixels of the video, along the picture's width: the belt has to run from side to
side. Unit-tested in ``tests/test_conveyor_counting_bags.py``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

BORDER = 3.0
"""An edge this close to the picture's border belongs to a bag that is cut off there."""

TOO_FAST = 1.6
"""A belt does not go faster than this many times its usual speed."""


@dataclass(frozen=True)
class Seen:
    """One bag in one picture of the video."""

    frame: int
    track: int
    box: tuple[float, float, float, float]
    confidence: float = 1.0
    hidden: float = 0.0
    """Share of the box that a person covers."""


@dataclass(frozen=True)
class BagRules:
    """What makes a bag. Shares are of the bag's own width."""

    same_place: float = 0.5
    """Two tracks that share this much of the narrower one's place on the belt are one bag."""
    may_slip: float = 0.35
    """Something whose place on the belt wanders by more than this is not lying on it."""
    least_s: float = 0.4
    """Seen for less than this in all: not a bag."""
    side_by_side: float = 0.7
    """Two tracks seen together at the same place are two bags when less than this share of the
    smaller box lies in the larger one. Otherwise it is a part of that bag, found twice."""


@dataclass
class Bag:
    """One bag. ``left`` and ``right`` are its place on the belt: the picture's x at frame 0."""

    left: float
    right: float
    top: float
    bottom: float
    seen: list[Seen] = field(default_factory=list)
    passes: float | None = None
    """The frame on which its middle passes the line; ``None`` when that is not in the video."""

    @property
    def middle(self) -> float:
        return (self.left + self.right) / 2

    @property
    def size(self) -> tuple[float, float]:
        return self.right - self.left, self.bottom - self.top

    def clear(self, s: Seen, width: float) -> bool:
        """Whether nothing was in front of it. What is seen beside a person is a narrower box;
        at the border of the picture it is narrower anyway."""
        cut = not all(free_edges(s.box, width))
        return s.hidden < 0.1 and (cut or s.box[2] - s.box[0] >= 0.8 * self.size[0])

    def hidden_at(self, frame: float, within: float, width: float) -> bool:
        """Whether it was not seen in the clear around a moment."""
        return not any(abs(s.frame - frame) <= within and self.clear(s, width)
                       for s in self.seen)


# -- the belt ----------------------------------------------------------------------------------


def free_edges(box: Sequence[float], width: float) -> tuple[bool, bool]:
    """Whether the left and the right end of a box are inside the picture."""
    return box[0] > BORDER, box[2] < width - BORDER


def belt_travel(seen: Iterable[Seen], frames: int, width: float, window: int) -> np.ndarray:
    """How far the belt has moved at every frame since the first, positive to the right.

    The speed at a frame is the median step of all bags within ``window`` frames to either side.
    Where no bag is in view the speed is taken from the moments before and after. The step of a
    bag comes from the ends of its box that are in the picture and that nobody covers. A belt
    stops, but it does not race: steps far above the usual one, or backwards, are mistakes.
    """
    tracks: dict[int, dict[int, Seen]] = defaultdict(dict)
    for s in seen:
        if s.hidden < 0.02:
            tracks[s.track][s.frame] = s
    steps: list[list[float]] = [[] for _ in range(frames)]
    for track in tracks.values():
        for frame, now in track.items():
            before = track.get(frame - 1)
            if before is None or frame >= frames:
                continue
            for end, one, two in zip((0, 2), free_edges(now.box, width),
                                     free_edges(before.box, width), strict=True):
                if one and two:
                    steps[frame].append(now.box[end] - before.box[end])
    moving = [v for part in steps for v in part if abs(v) > 0.5]
    usual = float(np.median(moving)) if moving else 0.0
    if usual:
        steps = [[v for v in part if abs(v) <= 0.5 or 0 < v / usual <= TOO_FAST]
                 for part in steps]
    speed = np.full(frames, np.nan)
    for frame in range(frames):
        near = [v for part in steps[max(0, frame - window):frame + window + 1] for v in part]
        if near:
            speed[frame] = np.median(near)
    known = np.flatnonzero(~np.isnan(speed))
    if not len(known):
        return np.zeros(frames)
    speed = np.interp(np.arange(frames), known, speed[known])
    speed[0] = 0.0
    return np.cumsum(speed)


def _place(track: Sequence[Seen], travel: np.ndarray, width: float
           ) -> tuple[float, float, float] | None:
    """Left and right end on the belt, and how far the middle wanders there."""
    clear = [s for s in track if s.hidden < 0.1] or list(track)
    left = [s.box[0] - travel[s.frame] for s in clear if free_edges(s.box, width)[0]]
    right = [s.box[2] - travel[s.frame] for s in clear if free_edges(s.box, width)[1]]
    if not left and not right:
        return None
    if not left:            # it never came in whole: as wide as it was seen
        left = [min(s.box[0] - travel[s.frame] for s in clear)]
    if not right:
        right = [max(s.box[2] - travel[s.frame] for s in clear)]
    ends = left if len(left) >= len(right) else right
    low, high = np.quantile(ends, (0.1, 0.9))
    return float(np.median(left)), float(np.median(right)), float(high - low)


def _inside(a: Sequence[float], b: Sequence[float]) -> float:
    """Share of the smaller box that lies in the other one."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / smaller if w > 0 and h > 0 and smaller > 0 else 0.0


def _apart(one: Sequence[Seen], two: Sequence[Seen], rules: BagRules) -> bool:
    """Seen at the same time as two different things."""
    other = {s.frame: s for s in two}
    pairs = [_inside(s.box, other[s.frame].box) for s in one if s.frame in other]
    return len(pairs) >= 5 and float(np.median(pairs)) < rules.side_by_side


def find_bags(seen: Iterable[Seen], travel: np.ndarray, width: float, fps: float, line: float,
              rules: BagRules | None = None) -> list[Bag]:
    """The bags of a recording, in the order in which they pass ``line`` (the picture's x)."""
    rules = rules or BagRules()
    tracks: dict[int, list[Seen]] = defaultdict(list)
    for s in sorted(seen, key=lambda s: s.frame):
        tracks[s.track].append(s)

    groups: list[tuple[float, float, list[Seen]]] = []
    for track in sorted(tracks.values(), key=len, reverse=True):
        place = _place(track, travel, width)
        if place is None or place[1] <= place[0]:
            continue
        left, right, wander = place
        if wander > rules.may_slip * (right - left):
            continue
        for g, (l0, r0, members) in enumerate(groups):
            shared = min(right, r0) - max(left, l0)
            if shared >= rules.same_place * min(right - left, r0 - l0) \
                    and not _apart(track, members, rules):
                both = sorted([*members, *track], key=lambda s: s.frame)
                whole = _place(both, travel, width)
                groups[g] = (*(whole[:2] if whole else (l0, r0)), both)
                break
        else:
            groups.append((left, right, track))

    bags = []
    for left, right, members in groups:
        if len({s.frame for s in members}) < rules.least_s * fps:
            continue
        clear = [s for s in members if s.hidden < 0.1] or members
        bags.append(Bag(left, right, float(np.median([s.box[1] for s in clear])),
                        float(np.median([s.box[3] for s in clear])), members))
    for bag in bags:
        bag.passes = passing(bag.middle, travel, line)
    way = 1 if len(travel) and travel[-1] >= 0 else -1
    return sorted(bags, key=lambda bag: -way * bag.middle)


def passing(place: float, travel: np.ndarray, line: float) -> float | None:
    """The frame on which a place on the belt is at ``line``."""
    if not len(travel):
        return None
    x = (place + travel - line) * (1 if travel[-1] >= 0 else -1)
    if x[0] > 0 or x[-1] < 0:
        return None
    after = int(np.argmax(x >= 0))
    if after == 0:
        return 0.0
    return after - 1 + float(-x[after - 1] / (x[after] - x[after - 1]))


def best_views(seen: Iterable[Seen], width: float, count: int) -> list[Seen]:
    """The pictures that show it best: whole, not covered, near the middle; best first. A box
    much narrower than the others is what shows of the bag beside somebody."""
    seen = list(seen)
    widest = max((s.box[2] - s.box[0] for s in seen), default=0.0)

    def cost(s: Seen) -> tuple:
        whole = all(free_edges(s.box, width))
        return (round(s.hidden, 1), not whole, s.box[2] - s.box[0] < 0.8 * widest,
                abs((s.box[0] + s.box[2]) / 2 - width / 2) / width - 0.3 * s.confidence)
    return sorted(seen, key=cost)[:count]


# -- what it looks like ------------------------------------------------------------------------


COLOURS = {"black": "#26242b", "grey": "#8d8f98", "white": "#eceaf2", "blue": "#2f62c9",
           "green": "#2f8f7a", "red": "#c2303a", "purple": "#8a3f86", "brown": "#ab9272",
           "yellow": "#e8a92c", "mixed": "#b9a7f5"}
"""The words for a colour, each with a swatch. "mixed" is only ever given by a person."""


@dataclass(frozen=True)
class ColourRules:
    """From pixels (CIELAB) to a word. The side of a bag that faces the camera is often in shade,
    where every colour is nearly black, so only the brighter half of a bag is asked."""

    lit: tuple[float, float] = (0.5, 0.97)
    """Quantiles of the lightness between which a pixel counts; the brightest are highlights."""
    chroma: float = 9.0
    """Less colourful than this is black, grey or white ..."""
    warm_chroma: float = 6.0
    """... but beige already from here: a grey belt under cold light leaves nothing that warm."""
    black_l: float = 45.0
    white_l: float = 86.0
    unsure: tuple[float, float, float] = (5.0, 1.5, 6.0)
    """A bag gets a second word when that much more or less lightness, chroma or hue (in degrees)
    would change the first one."""


HUES = (("red", 355.0, 47.0), ("yellow", 47.0, 95.0), ("green", 95.0, 225.0),
        ("blue", 225.0, 303.0), ("purple", 303.0, 355.0))
"""Hue angles in degrees, from and to."""
DULL = 25.0
"""Yellow and orange below this chroma are brown."""


def _word(lightness: float, chroma: float, hue: float, rules: ColourRules) -> str:
    hue %= 360
    warm = 30 <= hue < 95
    if chroma < (rules.warm_chroma if warm else rules.chroma):
        return ("black" if lightness < rules.black_l
                else "white" if lightness > rules.white_l else "grey")
    if warm and chroma < DULL:
        return "brown"
    return next(word for word, start, end in HUES
                if (start <= hue < end if start < end else hue >= start or hue < end))


def colour_words(lab: Sequence[float], rules: ColourRules | None = None) -> list[str]:
    """The word for a colour, then a second one when it lies close to the border between two."""
    rules = rules or ColourRules()
    lightness, a, b = lab
    here = (lightness, math.hypot(a, b), math.degrees(math.atan2(b, a)))
    words = [_word(*here, rules)]
    for k, step in enumerate(rules.unsure):
        for way in (-1, 1):
            moved = list(here)
            moved[k] += way * step
            word = _word(*moved, rules)
            if word not in words:
                words.append(word)
    return words[:2]


def lit_colour(lab: np.ndarray, rules: ColourRules | None = None) -> tuple[float, float, float]:
    """The middle colour of the lit part of a bag; ``lab``: its pixels."""
    rules = rules or ColourRules()
    lab = np.asarray(lab, dtype=float).reshape(-1, 3)
    if not len(lab):
        return 50.0, 0.0, 0.0
    low, high = np.quantile(lab[:, 0], rules.lit)
    part = lab[(lab[:, 0] >= low) & (lab[:, 0] <= high)]
    return tuple(round(float(v), 1) for v in np.median(part, axis=0))


def size_word(area: float, areas: Sequence[float]) -> str:
    """Next to the middle one of the recording: there is no scale in the picture."""
    share = area / float(np.median(areas))
    return "small" if share < 0.7 else "large" if share > 1.3 else "medium"


# -- the unrolled belt -------------------------------------------------------------------------


class Unroller:
    """The belt as one long picture, put together from what every picture shows at the line.

    The first picture gives the part of the belt that is past the line already, the last one the
    part that has not reached it. Rows ``top`` to ``bottom`` of the video are used. The long
    picture comes in pieces ``PIECE`` pixels wide, each handed to ``done(number, picture)`` when
    nothing more can be added to it, so an hour of belt does not have to fit in memory.
    """

    PIECE = 4096

    def __init__(self, travel: np.ndarray, line: int, width: int, top: int, bottom: int,
                 done: Callable[[int, np.ndarray], None]) -> None:
        self.travel, self.line, self.width = travel, line, width
        self.rows, self.done = slice(top, bottom), done
        self.right = not len(travel) or travel[-1] >= 0
        self.left = math.floor(min(0.0, -float(travel.max(initial=0.0))))
        """The place on the belt (the picture's x at frame 0) of the long picture's left end."""
        self.length = math.ceil(width - float(travel.min(initial=0.0))) - self.left
        self._open: dict[int, np.ndarray] = {}
        self._last: tuple[int, np.ndarray] | None = None

    def add(self, frame: np.ndarray, index: int) -> None:
        view = frame[self.rows]
        now = float(self.travel[index])
        if index == 0:
            self._paste(view[:, self.line:] if self.right else view[:, :self.line],
                        self.line if self.right else 0)
        else:
            step = now - float(self.travel[index - 1])
            wide = math.ceil(abs(step)) + 1
            x0 = self.line if step > 0 else self.line - wide
            x0 = min(max(0, x0), self.width - 1)
            if step:
                self._paste(view[:, x0:x0 + wide], x0 - now)
        self._last = (index, view.copy())
        edge = (self.line - now - self.left) / self.PIECE     # everything behind it is finished
        for number in [n for n in self._open if (n > edge + 1 if self.right else n < edge - 1)]:
            self.done(number, self._open.pop(number))

    def finish(self) -> None:
        if self._last is not None:
            index, view = self._last
            now = float(self.travel[index])
            self._paste(view[:, :self.line] if self.right else view[:, self.line:],
                        (0 if self.right else self.line) - now)
        for number in sorted(self._open):
            self.done(number, self._open.pop(number))

    def _paste(self, view: np.ndarray, at: float) -> None:
        x = round(at) - self.left
        for number in range(max(0, x) // self.PIECE, (x + view.shape[1] - 1) // self.PIECE + 1):
            start = number * self.PIECE
            wide = min(self.PIECE, self.length - start)
            a, b = max(x, start), min(x + view.shape[1], start + wide)
            if b <= a:
                continue
            piece = self._open.setdefault(number, np.zeros((view.shape[0], wide, 3), np.uint8))
            piece[:, a - start:b - start] = view[:, a - x:b - x]


def alike(one: Sequence[float], two: Sequence[float], size_one: Sequence[float],
          size_two: Sequence[float]) -> float:
    """How different two bags look: 0 for the same colour and size, 1 and more for not alike.
    How light a bag is depends on where it stands under the lamps, so that counts less."""
    colour = math.hypot((one[0] - two[0]) / 3, one[1] - two[1], one[2] - two[2]) / 12
    size = max(abs(math.log(a / b)) for a, b in zip(size_one, size_two, strict=True)) / 0.35
    return math.hypot(colour, size)
