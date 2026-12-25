"""A whole training of one person: which exercise, which set, how many repetitions - pure logic.

``logic.py`` counts one exercise, chosen beforehand, with fixed thresholds. In a long recording
that counts too much: people walk, talk, drink and pick things up between the sets, and their
elbows and knees bend while they do. Here a repetition counts only as part of a set:

1. :func:`features` turns the joints of every picture into angles and into places measured in
   lengths of the upper body, so that they do not depend on how far away somebody is.
2. :func:`swings` finds the turning points of the one feature an exercise moves (the knee of a
   squat). A movement has to be at least ``Rule.swing`` large; there are no fixed thresholds, so
   somebody who goes less deep is counted as well.
3. A movement belongs to an exercise when the body is in its position, at rest and at the far
   point (``Rule.rest`` and ``Rule.far``): in a push-up the hands are below the shoulders and the
   upper body lies.
4. :func:`runs` keeps rows of at least ``least`` such movements of about the same size that follow
   each other. That is a set; a single one between two sets is not.
5. Where two exercises explain the same movements, :func:`find_sets` keeps the better one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from logic import JOINTS

Range = tuple[float, float]
ANGLES = {"elbow": ("shoulder", "elbow", "wrist"), "shoulder": ("hip", "shoulder", "elbow"),
          "hip": ("shoulder", "hip", "knee"), "knee": ("hip", "knee", "ankle")}
#: What a rule can look at. The first six are measured left and right.
FEATURES = (*ANGLES, "hand", "lean", "feet", "hands")
SCALE_SECONDS = 20.0
GAP_SECONDS = 0.6
"""Joints hidden for no longer than this are filled in with a straight line."""
FEW = 6
"""A set of fewer repetitions than this has to be flawless, see :func:`even`."""


@dataclass(frozen=True)
class Rule:
    """How one exercise looks. Angles in degrees, places in lengths of the upper body."""

    signal: str
    """The feature that moves, one of ``FEATURES``."""
    towards: Literal["low", "high"]
    """Where it goes from the rest position: the knee of a squat goes low."""
    swing: float
    """The smallest movement."""
    sides: Literal["both", "one", "alternate"] = "both"
    """``both``: the mean of left and right. ``one``: the side that moves more. ``alternate``:
    each side has repetitions of its own."""
    rest: Mapping[str, Range] = field(default_factory=dict)
    far: Mapping[str, Range] = field(default_factory=dict)
    """Where the other features have to be at the rest position and at the far point."""
    most: Mapping[str, Range] = field(default_factory=dict)
    """Where the largest value of a feature during the movement has to be: the feet of a lunge get
    far apart at some moment, those of a squat never."""
    still: Mapping[str, float] = field(default_factory=dict)
    """Features that change by no more than this during a repetition."""


@dataclass
class Repetition:
    start: int
    peak: int
    end: int
    depth: float
    """The signal at the far point."""
    swing: float
    side: str = ""
    whole: bool = True
    """The movement went back to the rest position."""
    held: int = 0
    """Pictures spent beyond the middle of the way."""
    odd: str = ""
    """Why a person should look at it."""


@dataclass
class ExerciseSet:
    exercise: str
    reps: list[Repetition]
    side: str = ""
    maybe: list[Repetition] = field(default_factory=list)
    """Movements right before the first or after the last one that are like the others but were
    held at the far point: the last sit-up, after which somebody stays up, or just getting up.
    They are not counted; a person is asked."""

    @property
    def start(self) -> int:
        return self.reps[0].start

    @property
    def end(self) -> int:
        return self.reps[-1].end


# -- what is measured ----------------------------------------------------------------------------


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    first, second = a - b, c - b
    with np.errstate(invalid="ignore", divide="ignore"):
        cosine = (first * second).sum(-1) / (np.linalg.norm(first, axis=-1)
                                             * np.linalg.norm(second, axis=-1))
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def _rolling(values: np.ndarray, window: int, share: float) -> np.ndarray:
    """The ``share`` quantile of a window around every tenth value, stretched to all of them."""
    n = len(values)
    centres = np.arange(0, n, max(1, window // 10))
    out = np.full(len(centres), np.nan)
    for place, k in enumerate(centres):
        part = values[max(0, k - window // 2):k + window // 2 + 1]
        part = part[np.isfinite(part)]
        if len(part):
            out[place] = np.quantile(part, share)
    good = np.isfinite(out)
    return np.interp(np.arange(n), centres[good], out[good]) if good.any() else np.full(n, np.nan)


def fill(values: np.ndarray, longest: int) -> np.ndarray:
    """Straight lines over holes of at most ``longest`` pictures; longer ones stay."""
    good = np.flatnonzero(np.isfinite(values))
    if len(good) < 2:
        return values.copy()
    out = np.interp(np.arange(len(values)), good, values[good])
    out[:good[0]] = out[good[-1] + 1:] = np.nan
    for a, b in zip(good[:-1], good[1:], strict=True):
        if b - a - 1 > longest:
            out[a + 1:b] = np.nan
    return out


def calm(values: np.ndarray, fps: float) -> np.ndarray:
    """A median of three, then a mean over a fifth of a second (three pictures at least)."""
    padded = np.pad(values, 1, mode="edge")
    with np.errstate(invalid="ignore"):
        middle = np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]]), axis=0)
    half = max(1, round(fps * 0.1))
    padded = np.pad(middle, half, mode="edge")
    return np.convolve(padded, np.ones(2 * half + 1) / (2 * half + 1), "valid")


def features(joints: np.ndarray, fps: float, confidence: float = 0.4) -> dict[str, np.ndarray]:
    """``(N, 2)`` per feature with a left and a right side, ``(N,)`` for the others, from the
    ``(N, 17, 3)`` joints of one person; NaN where they were not seen.

    ``hand``: how high the wrist is over the shoulder. ``lean``: the upper body from upright (0)
    to lying (90). ``feet``, ``hands``: how far the ankles and the wrists are apart sideways.
    """
    joints = np.asarray(joints, dtype=float).reshape(-1, 17, 3)
    place = np.where(joints[..., 2:] >= confidence, joints[..., :2], np.nan)
    at = {name: place[:, list(pair)] for name, pair in JOINTS.items()}
    trunk = at["shoulder"].mean(axis=1) - at["hip"].mean(axis=1)
    length = np.linalg.norm(trunk, axis=1)
    # Somebody who bends towards the camera looks short: their size is that of the last seconds.
    size = np.fmax(length, _rolling(length, round(SCALE_SECONDS * fps), 0.8))
    found = {name: _angle(*(at[joint] for joint in three)) for name, three in ANGLES.items()}
    found["hand"] = (at["shoulder"][..., 1] - at["wrist"][..., 1]) / size[:, None]
    found["lean"] = np.degrees(np.arctan2(np.abs(trunk[:, 0]), -trunk[:, 1]))
    found["feet"] = np.abs(np.diff(at["ankle"][..., 0], axis=1))[:, 0] / size
    found["hands"] = np.abs(np.diff(at["wrist"][..., 0], axis=1))[:, 0] / size
    longest = round(GAP_SECONDS * fps)
    for name, values in found.items():
        columns = values if values.ndim == 2 else values[:, None]
        columns = np.stack([calm(fill(c, longest), fps) for c in columns.T], axis=1)
        found[name] = columns if values.ndim == 2 else columns[:, 0]
    return found


def one_side(values: np.ndarray, side: str) -> np.ndarray:
    """A feature as one row: of the left or right side, else the mean of the sides seen."""
    if values.ndim == 1:
        return values
    if side:
        return values[:, ("left", "right").index(side)]
    seen = np.isfinite(values)
    total = np.where(seen, values, 0).sum(axis=1)
    return np.where(seen.any(axis=1), total / np.maximum(seen.sum(axis=1), 1), np.nan)


def pick_person(boxes: np.ndarray, scores: np.ndarray, last: np.ndarray | None) -> int | None:
    """Who trains, out of everybody in the picture: the largest and surest box. Somebody who only
    walks through does not take over: the one from the picture before stays while their box is
    still there and at least half as good."""
    if not len(boxes):
        return None
    boxes = np.asarray(boxes, dtype=float)
    sizes = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    good = sizes * np.asarray(scores, dtype=float)
    best = int(good.argmax())
    if last is None:
        return best
    corner, other = np.maximum(boxes[:, :2], last[:2]), np.minimum(boxes[:, 2:], last[2:])
    inside = np.clip(other - corner, 0, None).prod(axis=1)
    overlap = inside / np.maximum(sizes + np.prod(last[2:] - last[:2]) - inside, 1e-9)
    same = int(overlap.argmax())
    return same if overlap[same] > 0.3 and good[same] >= 0.5 * good[best] else best


# -- movements -----------------------------------------------------------------------------------


def swings(signal: np.ndarray, least: float) -> list[tuple[int, int]]:
    """Turning points ``(index, +1 top / -1 bottom)`` in turn, each at least ``least`` away from
    the one before. The last one is where the signal had got to when it ended."""
    points: list[tuple[int, int]] = []
    low = high = -1
    way = 0
    for k, value in enumerate(signal):
        if not np.isfinite(value):
            continue
        if low < 0:
            low = high = k
        if value > signal[high]:
            high = k
        if value < signal[low]:
            low = k
        if way >= 0 and value <= signal[high] - least:
            points.append((high, 1))
            way, low = -1, k
            high = k
        elif way <= 0 and value >= signal[low] + least:
            points.append((low, -1))
            way, high = 1, k
            low = k
    if way:
        points.append((high, 1) if way > 0 else (low, -1))
    return points


def movements(signal: np.ndarray, rule: Rule, fps: float, side: str = "") -> list[Repetition]:
    """Every movement from the rest position to the far point, and back where it went back.

    It starts and ends where 85 % of the way is still to do or done again, counted on the side
    with the shorter way: the first press of a set comes up from the lap and goes back only to the
    shoulder, so it starts at the shoulder. Its size is the shorter way as well.
    """
    sign = 1.0 if rule.towards == "high" else -1.0
    values = sign * signal                       # the far point is the high one from here on
    points = swings(values, rule.swing)
    hole = round(2 * GAP_SECONDS * fps)
    found = []
    for n, (peak, kind) in enumerate(points):
        if kind < 0 or n == 0:
            continue
        whole = n + 1 < len(points)
        before, after = points[n - 1][0], points[n + 1][0] if whole else peak
        ways = [values[peak] - values[k] for k in ((before, after) if whole else (before,))]
        swing = min(ways)
        level = values[peak] - max(0.85 * swing, 0.5 * max(ways))
        start = next((k for k in range(peak, before, -1) if values[k] <= level), before)
        end = next((k for k in range(peak, after) if values[k] <= level), after)
        if np.isnan(values[start:end + 1]).sum() > hole:
            continue
        held = int((values[start:end + 1] > values[peak] - swing / 2).sum())
        found.append(Repetition(start, peak, end, float(signal[peak]), float(swing), side, whole,
                                held))
    return found


def in_position(rep: Repetition, rule: Rule, seen: Mapping[str, np.ndarray],
                fps: float) -> bool:
    """Whether the body is as the rule says: at the far point, and at rest before or after it
    (somebody lifts the weights from the lap first, and puts them down after the last one)."""
    around = max(1, round(0.15 * fps))

    def fits(wanted: Mapping[str, Range], k: int) -> bool:
        for name, (low, high) in wanted.items():
            values = one_side(seen[name], rep.side)[max(0, k - around):k + around + 1]
            values = values[np.isfinite(values)]
            if len(values) and not low <= np.median(values) <= high:
                return False
        return True

    def during(name: str) -> np.ndarray:
        values = one_side(seen[name], "")[rep.start:rep.end + 1]
        return values[np.isfinite(values)]

    for name, (low, high) in rule.most.items():
        values = during(name)
        if len(values) and not low <= values.max() <= high:
            return False
    for name, limit in rule.still.items():
        values = during(name)
        if len(values) and np.ptp(np.quantile(values, (0.1, 0.9))) > limit:
            return False
    return fits(rule.far, rep.peak) and (
        fits(rule.rest, rep.start) or (rep.whole and fits(rule.rest, rep.end)))


def beat(row: Sequence[Repetition]) -> np.ndarray:
    """The time from each far point to the next one, over what is usual in the row."""
    gaps = np.diff([rep.peak for rep in row]).astype(float)
    return gaps / np.median(gaps) if len(gaps) else gaps


def trim(row: list[Repetition]) -> list[Repetition]:
    """Without a first or last movement that stands apart, which is getting into the position or
    out of it: a long wait between it and the others, or a shorter one and another size."""
    def apart(gap: float, rep: Repetition) -> bool:
        size = rep.swing / float(np.median([other.swing for other in row]))
        return gap > 2.2 or (gap > 1.8 and not 0.6 < size < 1.6)

    while len(row) > 2 and apart(beat(row)[0], row[0]):
        row = row[1:]
    while len(row) > 2 and apart(beat(row)[-1], row[-1]):
        row = row[:-1]
    return row


def even(row: Sequence[Repetition]) -> bool:
    """Most waits are about as long as the one before. They may grow from the first to the last,
    as they do when somebody tires. Fewer than ``FEW`` movements prove less (somebody who talks
    with their hands makes four as well), so there every wait has to fit, and closer."""
    gaps = beat(row)
    if len(gaps) < 2:
        return len(gaps) > 0
    change = np.maximum(gaps[1:] / gaps[:-1], gaps[:-1] / gaps[1:])
    if len(row) < FEW:
        return bool((change < 1.6).all())
    return float(np.mean(change < 2.0)) >= 0.7


def between(row: list[Repetition], moves: Sequence[Repetition]) -> list[Repetition]:
    """The row with the movements inside it that are large enough but where the body did not look
    right: one wrong joint would lose a repetition. They are marked, so that a person looks."""
    usual = float(np.median([rep.swing for rep in row]))
    have = {(rep.side, rep.peak) for rep in row}
    sides = {rep.side for rep in row}
    extra = [replace(rep, odd="position") for rep in moves
             if rep.side in sides and (rep.side, rep.peak) not in have
             and row[0].peak < rep.peak < row[-1].peak and rep.swing >= 0.7 * usual]
    return sorted([*row, *extra], key=lambda rep: rep.peak)


def runs(reps: Sequence[Repetition], least: int, pause: float, fps: float,
         moves: Sequence[Repetition] = ()) -> list[list[Repetition]]:
    """Rows of at least ``least`` movements that are alike: no more than ``pause`` seconds between
    them, none smaller than 45 % of what is usual in the row or held at the far point for more
    than twice as long (somebody drinks, or holds a phone), and an even beat. ``moves`` are all
    movements, also those where the body did not look right, for :func:`between`."""
    def split(row: list[Repetition]) -> list[list[Repetition]]:
        rows: list[list[Repetition]] = []
        for rep in row:
            if not rows or (rep.start - rows[-1][-1].end) / fps > pause:
                rows.append([])
            rows[-1].append(rep)
        return rows

    found = []
    for row in split(sorted(reps, key=lambda rep: rep.peak)):
        usual = float(np.median([rep.swing for rep in row]))
        held = float(np.median([rep.held for rep in row]))
        for part in split([rep for rep in row if rep.swing >= 0.45 * usual
                           and rep.held <= max(2.2 * held, 0.5 * fps)]):
            part = trim(part)
            if len(part) < least:
                continue
            row = between(part, moves)
            if len(part) < (len(row) if len(row) < FEW else 0.6 * len(row)):
                continue
            if even(row):
                found.append(row)
    return found


def beside(row: list[Repetition], moves: Sequence[Repetition], values: np.ndarray, rule: Rule,
           fps: float) -> list[Repetition]:
    """Movements next to the row that were held for too long, see ``ExerciseSet.maybe``."""
    usual = float(np.median([rep.swing for rep in row]))
    wait = 1.5 * float(np.median(np.diff([rep.peak for rep in row])))
    depth = float(np.median([rep.depth for rep in row]))
    sign = 1.0 if rule.towards == "high" else -1.0
    way = round(float(np.median([rep.peak - rep.start for rep in row])))
    long = max(2.2 * float(np.median([rep.held for rep in row])), 0.5 * fps)
    found = []
    for rep in moves:
        if rep.held <= long or rep.swing < 0.7 * usual:
            continue
        if 0 <= rep.start - row[-1].end <= wait:
            # Its far point may be minutes later: take where it got as far as the others did.
            quick = range(rep.start, min(rep.peak, rep.start + 2 * way) + 1)
            peak = next((k for k in quick if sign * values[k] >= sign * depth - 0.15 * usual), None)
            if peak is not None:
                found.append(replace(rep, peak=peak, end=peak, depth=float(values[peak]),
                                     odd="stayed"))
        elif 0 <= row[0].start - rep.end <= wait and rep.held <= 7 * fps:
            found.append(replace(rep, odd="held"))
    return found


def shallow(row: list[Repetition], share: float = 0.7) -> list[Repetition]:
    """The row with those marked that went less far than ``share`` of what is usual in it."""
    usual = float(np.median([rep.swing for rep in row]))
    return [replace(rep, odd="shallow") if not rep.odd and rep.swing < share * usual else rep
            for rep in row]


def find_sets(seen: Mapping[str, np.ndarray], rules: Mapping[str, Rule], fps: float,
              least: int = 4, pause: float = 7.0) -> list[ExerciseSet]:
    """The sets of a training in order of time."""
    offers: list[tuple[float, ExerciseSet]] = []
    for name, rule in rules.items():
        sides = ("",) if rule.sides == "both" or seen[rule.signal].ndim == 1 else ("left", "right")
        rows = {side: one_side(seen[rule.signal], side) for side in sides}
        every = {side: movements(rows[side], rule, fps, side) for side in sides}
        # A movement that the recording cuts off is not a repetition.
        moves = {side: [rep for rep in reps if rep.whole] for side, reps in every.items()}
        good = {side: [rep for rep in reps if in_position(rep, rule, seen, fps)]
                for side, reps in moves.items()}
        groups = [sum(good.values(), [])] if rule.sides == "alternate" else list(good.values())
        for group in groups:
            for row in runs(group, least, pause, fps, sum(moves.values(), [])):
                sides_seen = {rep.side for rep in row}
                size = float(np.median([rep.swing for rep in row])) / rule.swing
                maybe = [rep for side in sides_seen
                         for rep in beside(row, every[side], rows[side], rule, fps)
                         if in_position(rep, rule, seen, fps)]
                offers.append((len(row) * min(size, 3.0), ExerciseSet(
                    name, shallow(row), sides_seen.pop() if len(sides_seen) == 1 else "", maybe)))
    chosen: list[ExerciseSet] = []
    for _, offer in sorted(offers, key=lambda pair: -pair[0]):
        if all(offer.end <= other.start or offer.start >= other.end for other in chosen):
            chosen.append(offer)
    return sorted(chosen, key=lambda found: found.start)
