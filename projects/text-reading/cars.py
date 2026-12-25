"""A train passing a fixed camera, as a list of cars. The part without a model.

The side of a train is flat and moves along a straight line, so one drawing holds all of it:

1. :class:`SideView` straightens the side of the train, seen at an angle, into metres along the
   track and metres above the rail. It needs two lines and one known length.
2. :func:`train_steps` turns the likeness of every two frames into metres moved per frame. With
   that, everything seen gets a fixed **place on the train**: metres along the track minus metres
   moved.
3. :class:`BogieFilter` finds the bogies (the frames with the wheels). Two bogies close together
   belong to two cars with a coupling between them, two far apart carry the same car
   (:func:`cars_from_bogies`) - the way axle counters beside a track tell cars apart.
4. :func:`gather` puts the readings of the same letters on several frames together, and
   :func:`find_marks` picks the reporting marks (``DOWX 73964``) out of everything written on a car.

Places grow to the right in the picture, whichever way the train runs.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
from logic import match_key, normalise, similarity, vote

# -- the side of the train -------------------------------------------------------------------


@dataclass(frozen=True)
class SideView:
    """The plane of the train's near side in a picture taken at an angle.

    Lines along the track meet at the vanishing point ``(vx, vy)``. A point ``along`` metres
    along the track and ``up`` metres above the rail is at::

        x = vx - stretch / along
        y = vy + (x - vx) * rise * (eye - up)

    ``along`` is counted from the spot where the plane passes the camera: negative when the
    vanishing point is on the left, positive when it is on the right.
    """

    vx: float
    vy: float
    stretch: float
    rise: float
    eye: float
    """Height of the camera above the rail, in metres."""

    @classmethod
    def from_marks(cls, top: Sequence[Sequence[float]], rail: Sequence[Sequence[float]],
                   top_m: float, span: Sequence[float], span_m: float) -> SideView:
        """From two lines in pixels, each two points: ``top`` runs ``top_m`` above the ``rail``;
        and from a thing ``span_m`` long that reaches from ``span[0]`` to ``span[1]``."""
        def line(points: Sequence[Sequence[float]]) -> tuple[float, float]:
            (x0, y0), (x1, y1) = points
            if x0 == x1:
                raise ValueError("a line along the track cannot be upright in the picture")
            slope = (y1 - y0) / (x1 - x0)
            return slope, y0 - slope * x0

        (up, up0), (low, low0) = line(top), line(rail)
        if abs(low - up) < 1e-6:
            raise ValueError("the two lines are parallel: the train is seen from straight ahead, "
                             "and this view needs an angle")
        vx = (up0 - low0) / (low - up)
        left, right = sorted(span)
        if left <= vx <= right:
            raise ValueError("the known length reaches across the point where the lines meet")
        rise = abs(low - up) / top_m
        stretch = span_m / (1 / (left - vx) - 1 / (right - vx))
        return cls(vx, up * vx + up0, stretch, rise if left > vx else -rise,
                   abs(low) / rise if low * (left - vx) > 0 else -abs(low) / rise)

    def along(self, x: float | np.ndarray) -> float | np.ndarray:
        return -self.stretch / (x - self.vx)

    def x(self, along: float | np.ndarray) -> float | np.ndarray:
        return self.vx - self.stretch / along

    def y(self, x: float | np.ndarray, up: float | np.ndarray) -> float | np.ndarray:
        return self.vy + (x - self.vx) * self.rise * (self.eye - up)

    def reach(self, x0: float, x1: float) -> tuple[float, float]:
        """The stretch of track between two columns of the picture, in metres."""
        if min(x0, x1) <= self.vx <= max(x0, x1):
            raise ValueError("the columns lie on both sides of the point where the lines meet")
        a, b = sorted((float(self.along(x0)), float(self.along(x1))))
        return a, b


class Window:
    """A straightened piece of the side view: ``left`` to ``right`` metres along the track,
    ``low`` to ``high`` metres above the rail, ``ppm`` pixels to the metre."""

    def __init__(self, view: SideView, left: float, right: float, low: float, high: float,
                 ppm: float) -> None:
        self.left, self.high, self.ppm = left, high, ppm
        width, height = round((right - left) * ppm), round((high - low) * ppm)
        x = view.x(left + (np.arange(width) + 0.5) / ppm)
        up = high - (np.arange(height) + 0.5) / ppm
        self.map_x = np.repeat(x[None], height, axis=0).astype(np.float32)
        self.map_y = view.y(x[None], up[:, None]).astype(np.float32)
        self.shape = height, width

    def take(self, frame: np.ndarray, how: int = cv2.INTER_LINEAR) -> np.ndarray:
        return cv2.remap(frame, self.map_x, self.map_y, how)


# -- how far the train moved -----------------------------------------------------------------


class StepMeter:
    """How alike two frames are, for every step the train may have taken between them."""

    PPM = 25.0

    def __init__(self, view: SideView, left: float, right: float, most: float) -> None:
        self.reach = round(most * self.PPM)
        self.window = Window(view, left, right, 0.2, 5.0, self.PPM)
        if self.window.shape[1] < 4 * self.reach:
            raise ValueError(f"{right - left:.1f} m of track in view is too little for steps of "
                             f"up to {most} m")
        self.before: np.ndarray | None = None

    def add(self, frame: np.ndarray) -> np.ndarray:
        """Likeness (-1 to 1) for steps of ``-most`` to ``most`` metres; the first is all 0."""
        grey = cv2.cvtColor(self.window.take(frame, cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        grey = grey.astype(np.float32)
        fine = grey - cv2.GaussianBlur(grey, (0, 0), 6)
        before, self.before = self.before, fine
        if before is None:
            return np.zeros(2 * self.reach + 1, np.float32)
        middle = before[:, self.reach:before.shape[1] - self.reach]
        return cv2.matchTemplate(fine, middle, cv2.TM_CCOEFF_NORMED)[0]


def train_steps(likeness: np.ndarray, window: int, ppm: float = StepMeter.PPM) -> np.ndarray:
    """Metres moved before each frame, from the likenesses of :class:`StepMeter`, one row each.

    What stands still behind the train matches best at a step of 0, and between two dark tank cars
    it is all there is to match. So the rows of ``window`` frames before and after are added up,
    and the best step away from 0 counts as soon as something hides the background.
    """
    count, wide = likeness.shape
    if not count:
        return np.zeros(0)
    total = np.cumsum(np.vstack([np.zeros(wide), likeness]), axis=0)
    at = np.arange(count)
    lo, hi = np.maximum(at - window, 0), np.minimum(at + window + 1, count)
    mean = (total[hi] - total[lo]) / (hi - lo)[:, None]
    still = wide // 2
    steps = np.zeros(count)
    for k in range(count):
        row = mean[k].copy()
        hidden = row[still] < 0.93
        row[still - 2:still + 3] = -1
        best = int(row.argmax())
        if not hidden or row[best] < 0.2 or not 0 < best < wide - 1:
            continue
        a, b, c = mean[k, best - 1:best + 2]
        if b < a or b < c:
            continue          # the slope of the peak at 0, not a peak of its own
        steps[k] = (best - still + 0.5 * (a - c) / (a - 2 * b + c - 1e-9)) / ppm
    return steps


# -- bogies ----------------------------------------------------------------------------------


class BogieFilter:
    """Finds bogies in the unrolled strip just above the rail.

    A bogie always has the same size and always stands on the rail, so nothing has to be searched
    but the place along the track: one linear filter over the directions of the edges. The weights
    (``bogies.npz``) were learnt from 407 bogies of one American freight train.
    """

    PPM = 60.0
    LOW, HIGH = -0.12, 1.3467
    CELL = 8
    ROWS = 11
    COLUMNS = 26

    def __init__(self, weights: np.ndarray, bias: float) -> None:
        self.weights = weights.reshape(9, self.ROWS, self.COLUMNS).astype(np.float32)
        self.bias = float(bias)

    @classmethod
    def load(cls, path) -> BogieFilter:
        with np.load(path) as data:
            return cls(data["w"], data["b"])

    @classmethod
    def edges(cls, strip: np.ndarray) -> np.ndarray:
        """The directions of the edges in cells of 8 by 8 pixels, evened out over the light."""
        rows, columns = strip.shape[0] // cls.CELL, strip.shape[1] // cls.CELL
        light = np.sqrt(np.sqrt(strip.astype(np.float32) / 255))
        dx = cv2.Sobel(light, cv2.CV_32F, 1, 0, ksize=1)
        dy = cv2.Sobel(light, cv2.CV_32F, 0, 1, ksize=1)
        size = np.hypot(dx, dy)
        angle = (np.arctan2(dy, dx) % np.pi) / np.pi * 9
        low = np.floor(angle).astype(int)
        part = angle - low
        out = np.empty((9, rows, columns), np.float32)
        for k in range(9):
            amount = size * ((low % 9 == k) * (1 - part) + ((low + 1) % 9 == k) * part)
            amount = amount[:rows * cls.CELL, :columns * cls.CELL].astype(np.float32)
            out[k] = cv2.resize(amount, (columns, rows), interpolation=cv2.INTER_AREA)
        out /= np.sqrt(cv2.blur((out ** 2).sum(axis=0), (5, 5)) + 2e-6)
        return np.minimum(out, 0.6)

    def score(self, strip: np.ndarray) -> np.ndarray:
        """How much each column of cells looks like the middle of a bogie; above 0 is one."""
        edges = self.edges(strip)
        middle = self.ROWS // 2
        total = sum(cv2.filter2D(edges[k], cv2.CV_32F, self.weights[k],
                                 anchor=(self.COLUMNS // 2, middle),
                                 borderType=cv2.BORDER_CONSTANT)[middle] for k in range(9))
        return total + self.bias

    def find(self, strip: np.ndarray, least: float = 0.0, apart_m: float = 1.9
             ) -> list[tuple[float, float]]:
        """``(metres from the strip's left end, score)`` of every bogie, from left to right.
        ``strip`` is grey, :attr:`PPM` pixels to the metre, :attr:`LOW` to :attr:`HIGH`."""
        if strip.shape[1] < self.COLUMNS * self.CELL:
            return []
        score = self.score(strip)
        apart = round(apart_m * self.PPM / self.CELL)
        found = []
        while (best := int(score.argmax())) >= 0 and score[best] > least:
            found.append(((best + 0.5) * self.CELL / self.PPM, float(score[best])))
            score[max(0, best - apart):best + apart + 1] = -np.inf
        return sorted(found)


# -- cars ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CarRules:
    """Lengths in metres. The defaults fit North American freight cars."""

    coupling: float = 6.5
    """Bogies closer than this belong to two cars, with the coupling between them."""
    longest_span: float = 22.5
    """The furthest apart two bogies of one car can be."""
    overhang: float = 2.0
    """From the middle of a bogie to the end of its car, where nothing else tells."""
    engine: float = 22.5
    """A stretch without bogies is taken to be engines of about this length: their bogies have
    three axles, and the filter does not know them."""


@dataclass
class Car:
    """One car: from ``left`` to ``right`` metres on the train."""

    left: float
    right: float
    bogies: list[float] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)

    @property
    def length(self) -> float:
        return self.right - self.left

    @property
    def units(self) -> int:
        """Bodies resting on shared bogies; an ordinary car is one."""
        return max(1, len(self.bogies) - 1)


def cars_from_bogies(bogies: Sequence[float], left: float, right: float,
                     rules: CarRules = CarRules(), cut_off: tuple[bool, bool] = (False, False)
                     ) -> list[Car]:
    """Cut the train into cars, from left to right. ``left`` and ``right`` are its two ends.

    ``cut_off`` tells at which of them the recording ends and the train goes on: what lies beyond
    the last coupling there is not a whole car, and is left out.
    """

    def engines(a: float, b: float) -> list[Car]:
        count = max(1, round((b - a) / rules.engine))
        ends = np.linspace(a, b, count + 1)
        return [Car(float(p), float(q), [], ["no bogies"])
                for p, q in zip(ends, ends[1:], strict=False)]

    if right <= left:
        return []
    inside = [b for b in sorted(bogies) if left <= b <= right]
    # Every car has a second bogie; one far from all others is something on an engine.
    inside = [b for n, b in enumerate(inside) if len(inside) == 1
              or min(abs(b - o) for o in inside[max(0, n - 1):n] + inside[n + 1:n + 2])
              <= rules.longest_span]
    if not inside:
        return engines(left, right)
    cars: list[Car] = []
    start = left
    if inside[0] - left > rules.engine / 2 + rules.overhang:
        start = inside[0] - rules.overhang
        cars += engines(left, start)
    now = [inside[0]]
    for before, after in zip(inside, inside[1:], strict=False):
        gap = after - before
        if gap <= rules.coupling:
            cut = (before + after) / 2
            cars.append(Car(start, cut, now))
            start, now = cut, [after]
        elif gap <= rules.longest_span:
            now.append(after)
        else:
            cars.append(Car(start, before + rules.overhang, now))
            start = after - rules.overhang
            cars += engines(before + rules.overhang, start)
            now = [after]
    end = right
    if right - inside[-1] > rules.engine / 2 + rules.overhang:
        end = inside[-1] + rules.overhang
    cars.append(Car(start, end, now))
    if end < right:
        cars += engines(end, right)
    for car in cars:
        if len(car.bogies) == 1:
            car.checks.append("one bogie")
        spans = np.diff(car.bogies)
        if len(spans) > 1 and spans.max() > 1.35 * spans.min():
            car.checks.append("uneven bogies")
    whole = [n for n, car in enumerate(cars) if car.bogies]
    return cars[whole[0] + 1 if cut_off[0] else 0:whole[-1] if cut_off[1] else None]


# -- what is written on the train ------------------------------------------------------------


@dataclass(frozen=True)
class Word:
    """One word read on one frame, with its place on the train in metres."""

    text: str
    confidence: float
    left: float
    right: float
    low: float
    high: float
    frame: int = 0
    travel: float = 0.0
    """How far the train had moved on that frame."""

    @property
    def height(self) -> float:
        return self.high - self.low


@dataclass
class Text:
    """The same word on several frames."""

    words: list[Word]

    def __post_init__(self) -> None:
        self.text, self.agreement = vote([w.text for w in self.words],
                                         [w.confidence for w in self.words])
        self.key = match_key(self.text)
        same = [w for w in self.words if match_key(w.text) == self.key] or self.words
        self.best = max(same, key=lambda w: w.confidence)
        self.confidence = self.best.confidence
        self.reads = len(same)
        self.left, self.right, self.low, self.high = (
            float(np.median([getattr(w, side) for w in same]))
            for side in ("left", "right", "low", "high"))

    @property
    def height(self) -> float:
        return self.high - self.low

    @property
    def middle(self) -> float:
        return (self.left + self.right) / 2


def shared(a: Word, b: Word) -> float:
    """Intersection over union of two words' places."""
    wide = min(a.right, b.right) - max(a.left, b.left)
    high = min(a.high, b.high) - max(a.low, b.low)
    if wide <= 0 or high <= 0:
        return 0.0
    both = wide * high
    return both / ((a.right - a.left) * a.height + (b.right - b.left) * b.height - both)


def steady(words: Sequence[Word], at: float = 0.0) -> tuple[list[Word], float]:
    """Words of one car, put where they are at the slit, and the car's depth factor.

    A tank's side is not in the plane that the view was marked for, so what is painted on it seems
    to move a little faster or slower than the train, and its place drifts from frame to frame.
    The same word on several frames shows by how much. The factor is that speed over the train's.
    """
    rates = []
    seen: dict[str, list[Word]] = {}
    for word in words:
        if word.confidence > 0.8 and len(key := match_key(word.text)) >= 2:
            seen.setdefault(key, []).append(word)
    for same in seen.values():
        for n, a in enumerate(same):
            for b in same[n + 1:]:
                moved = b.travel - a.travel
                if abs(moved) < 1 or abs(a.low - b.low) > 0.5 * a.height:
                    continue
                if abs(b.left - a.left) < 0.12 * abs(moved) + 0.03:
                    rates.append((b.left - a.left) / moved)
    if len(rates) < 2:
        return list(words), 1.0
    factor = 1 + float(np.clip(np.median(rates), -0.12, 0.12))

    def put(place: float, travel: float) -> float:
        return at + (place + travel - at) / factor - travel

    return [replace(w, left=put(w.left, w.travel), right=put(w.right, w.travel))
            for w in words], factor


def gather(words: Sequence[Word], least: float = 0.45) -> list[Text]:
    """Join the readings of the same word: they lie at the same place on the train."""
    groups: list[list[Word]] = []
    order = sorted(words, key=lambda w: (-w.confidence, w.left, w.frame))
    near: dict[int, list[int]] = {}       # metre of the train -> groups that start there
    for word in order:
        cell = int(np.floor(word.left))
        best, value = None, least
        for number in {n for c in (cell - 1, cell, cell + 1) for n in near.get(c, ())}:
            if (now := shared(word, groups[number][0])) >= value:
                best, value = number, now
        if best is None:
            near.setdefault(cell, []).append(len(groups))
            groups.append([word])
        else:
            groups[best].append(word)
    return sorted((Text(group) for group in groups), key=lambda t: t.left)


LETTERS = str.maketrans("0158", "OISB")
DIGITS = str.maketrans("OQDILZSB", "00011258")


def as_letters(key: str) -> str | None:
    """The owner's letters of a reporting mark, two to four; one digit may be a misread letter."""
    fixed = key.translate(LETTERS)
    if 1 <= len(key) <= 4 and fixed.isascii() and fixed.isalpha() \
            and sum(c.isdigit() for c in key) <= 1 and any(c.isalpha() for c in key):
        return fixed
    return None


def as_digits(key: str) -> str | None:
    """The number of a reporting mark; one letter may be a misread digit."""
    fixed = key.translate(DIGITS)
    if 1 <= len(key) <= 6 and fixed.isascii() and fixed.isdigit() \
            and sum(c.isalpha() for c in key) <= 1 and any(c.isdigit() for c in key):
        return fixed
    return None


@dataclass
class Mark:
    """A reporting mark: the owner's letters and the car's number."""

    letters: str
    number: str
    texts: list[Text]

    @property
    def name(self) -> str:
        return f"{self.letters} {self.number}".strip()

    @property
    def confidence(self) -> float:
        return min(t.confidence for t in self.texts)

    @property
    def reads(self) -> int:
        """Frames on which every part was read this way."""
        return min(t.reads for t in self.texts)

    @property
    def height(self) -> float:
        return float(np.median([t.height for t in self.texts]))

    @property
    def doubtful(self) -> bool:
        """Whether a part may be missing, hidden by a rib of the car or not found."""
        if len(self.letters) + len(self.number) < 7:
            return True
        digits = [t for t in self.texts if t.key[0].isdigit()]
        letters = [t for t in self.texts if not t.key[0].isdigit()]
        wide = any(b.left - a.right > 1.2 * a.height
                   for a, b in zip(digits, digits[1:], strict=False))
        below = letters and digits and digits[0].high < letters[0].low + 0.3 * letters[0].height
        return wide or bool(below and digits[0].left - letters[0].left > 0.8 * self.height)

    @property
    def left(self) -> float:
        return min(t.left for t in self.texts)

    @property
    def right(self) -> float:
        return max(t.right for t in self.texts)

    @property
    def low(self) -> float:
        return min(t.low for t in self.texts)

    @property
    def high(self) -> float:
        return max(t.high for t in self.texts)


WHOLE = re.compile(r"([A-Z]{2,4})(\d{2,6})")


def _alike(a: Text, b: Text, most: float = 1.45) -> bool:
    return max(a.height, b.height) <= most * min(a.height, b.height)


def _runs(texts: list[Text], limit: int) -> list[list[Text]]:
    """Each text alone and with what follows it on the same line: ``S P``, ``248 060``."""
    out = [[t] for t in texts]
    for first in texts:
        run, length = [first], len(first.key)
        while True:
            last = run[-1]
            after = [t for t in texts if _alike(first, t) and -0.05 < t.left - last.right
                     < 2.2 * first.height and abs(t.low - first.low) < 0.35 * first.height]
            if not after:
                break
            after = min(after, key=lambda t: t.left)
            length += len(after.key)
            if length > limit:
                break
            run = [*run, after]
            out.append(run)
    return out


def find_marks(texts: Sequence[Text], least_height: float = 0.12, least_conf: float = 0.8
               ) -> list[Mark]:
    """Every reporting mark among the texts of one car, the most certain first.

    Letters and number stand side by side (``GATX 203947``) or the number stands below
    (``ELTX`` over ``3147``), in the same size. Either may be painted with a wide gap.
    """
    usable = [t for t in texts if t.height >= least_height and t.confidence >= least_conf and t.key]
    marks = []
    for text in usable:
        if (whole := WHOLE.fullmatch(text.key)):
            marks.append(Mark(whole[1], whole[2], [text]))
    letters = [(name, run) for run in _runs([t for t in usable if as_letters(t.key)], 4)
               if (name := as_letters("".join(t.key for t in run))) and len(name) >= 2]
    numbers = [(name, run) for run in _runs([t for t in usable if as_digits(t.key)], 6)
               if (name := as_digits("".join(t.key for t in run))) and len(name) >= 2]
    for name, run in letters:
        size = run[0].height
        for number, digits in numbers:
            first = digits[0]
            level = min(first.high, run[0].high) - max(first.low, run[0].low)
            # Beside each other, the box of one may take in the line below as well.
            most = 2.2 if level > 0.8 * min(first.height, size) else 1.45
            if not _alike(run[0], first, most) or set(map(id, run)) & set(map(id, digits)):
                continue
            beside = -0.05 < first.left - run[-1].right < 3.5 * size \
                and (abs(first.low - run[0].low) < 0.4 * size or most > 2)
            below = -0.2 * size < run[0].low - first.high < 1.2 * size \
                and abs(first.left - run[0].left) < 1.6 * size
            if beside or below:
                marks.append(Mark(name, number, [*run, *digits]))
    # The same letters may serve a shorter and a longer run: the longer one is the mark.
    marks.sort(key=lambda m: (-len(m.letters) - len(m.number), -m.reads, -m.confidence))
    kept: list[Mark] = []
    used: set[int] = set()
    for mark in marks:
        parts = {id(t) for t in mark.texts}
        if not parts & used:
            kept.append(mark)
            used |= parts
    return sorted(kept, key=lambda m: (-min(m.reads, 3), -m.confidence, -m.height))


def choose_mark(marks: Sequence[Mark]) -> tuple[Mark | None, int, list[str]]:
    """The car's reporting mark, how many places on the car show it, and what else it may be.

    A car carries its mark on the side and on its ends. Two places that agree beat one.
    """
    if not marks:
        return None, 0, []
    votes: dict[str, list[Mark]] = {}
    for mark in marks:
        votes.setdefault(mark.name, []).append(mark)

    def weight(same: list[Mark]) -> tuple:
        return (len(same), max(min(m.reads, 3) * m.confidence * min(m.height, 0.3) for m in same))

    for name, same in votes.items():       # the same paint, joined twice, is one place
        apart: list[Mark] = []
        for mark in same:
            if all(abs(mark.left - other.left) > 1.5 or abs(mark.low - other.low) > 0.5
                   for other in apart):
                apart.append(mark)
        votes[name] = apart
    order = sorted(votes.values(), key=weight, reverse=True)
    best = max(order[0], key=lambda m: (m.reads, m.confidence))
    return best, len(order[0]), [same[0].name for same in order[1:]]


def one_letter_apart(name: str, others: Sequence[str]) -> bool:
    """Whether the same number was also read with one other letter or digit, as SHOX for SHQX."""
    return any(len(name) == len(other) and
               sum(a != b for a, b in zip(name, other, strict=True)) == 1 for other in others)


def engine_number(texts: Sequence[Text]) -> Mark | None:
    """An engine carries a number of three or four digits, without letters, at several places."""
    found: dict[str, list[Text]] = {}
    for text in texts:
        if text.key.isdigit() and 3 <= len(text.key) <= 4 and text.height >= 0.2 \
                and text.confidence >= 0.8:
            found.setdefault(text.key, []).append(text)
    if not found:
        return None
    number, same = max(found.items(), key=lambda f: sum(t.reads * t.height for t in f[1]))
    return Mark("", number, [max(same, key=lambda t: (t.reads, t.height))])


def container_codes(marks: Sequence[Mark]) -> list[str]:
    """Numbers of containers among the marks: the owner's four letters end in U."""
    return sorted({m.name for m in marks
                   if len(m.letters) == 4 and m.letters[-1] == "U" and len(m.number) == 6
                   and m.confidence >= 0.95})


def container_check(code: str) -> bool:
    """Whether the last digit of a container number (``MSCU 123456 7``) fits the rest: ISO 6346."""
    key = match_key(code)
    if not re.fullmatch(r"[A-Z]{3}[UJZ]\d{7}", key):
        return False
    values = {}
    value = 10
    for char in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        if value % 11 == 0:
            value += 1
        values[char] = value
        value += 1
    total = sum((values[c] if c in values else int(c)) * 2 ** i for i, c in enumerate(key[:10]))
    return total % 11 % 10 == int(key[10])


# -- the list the train should match ---------------------------------------------------------


def car_key(name: str) -> str:
    """``dowx 073964`` and ``DOWX 73964`` are the same car."""
    key = match_key(name)
    found = re.fullmatch(r"([A-Z]+)0*(\d+)", key)
    return found[1] + found[2] if found else key


def compare(expected: Sequence[str], seen: Sequence[str]) -> list[dict]:
    """Lay the list the yard expects beside the train that came, in order.

    Each row holds ``want`` and ``have`` (places in the two lists, or ``None``) and ``state``:
    ``same``; ``near`` (one or two characters apart, or not read: look at the picture); ``moved``
    (in the train, at another place); ``missing``; ``extra``.
    """
    want, have = [car_key(n) for n in expected], [car_key(n) for n in seen]

    def fits(a: str, b: str) -> float:
        if not b:
            return 0.35            # a car without a number may be the one
        if a == b:
            return 1.0
        return 0.6 if similarity(a, b) >= 0.75 else -1.0

    rows, columns = len(want), len(have)
    best = np.zeros((rows + 1, columns + 1))
    for i in range(1, rows + 1):
        for j in range(1, columns + 1):
            best[i, j] = max(best[i - 1, j], best[i, j - 1],
                             best[i - 1, j - 1] + fits(want[i - 1], have[j - 1]))
    out = []
    i, j = rows, columns
    while i or j:
        if i and j and fits(want[i - 1], have[j - 1]) > 0 and np.isclose(
                best[i, j], best[i - 1, j - 1] + fits(want[i - 1], have[j - 1])):
            i, j = i - 1, j - 1
            out.append({"want": i, "have": j, "state": "same" if want[i] == have[j] else "near"})
        elif j and np.isclose(best[i, j], best[i, j - 1]):
            j -= 1
            out.append({"want": None, "have": j, "state": "extra"})
        else:
            i -= 1
            out.append({"want": i, "have": None, "state": "missing"})
    out.reverse()
    spare = {have[r["have"]]: r for r in out if r["state"] == "extra" and have[r["have"]]}
    for row in out:
        if row["state"] == "missing" and (other := spare.pop(want[row["want"]], None)):
            row.update(have=other["have"], state="moved")
            other["state"] = "taken"
    return [row for row in out if row["state"] != "taken"]


def tidy(text: str) -> str:
    """A text as it is shown in lists."""
    return normalise(text).upper()
