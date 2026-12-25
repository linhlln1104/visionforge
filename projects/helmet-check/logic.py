"""Helmet-check decisions, without a model: which people ride which motorbike, the crop the
classifier sees, how its readings of one bike are voted into a verdict, when a bike is judged,
the compliance rate over time, where a rider's face is blurred, and the scene-cut detector.

The pipeline feeds these functions what the models found; everything here is plain numpy and
OpenCV on arrays, so ``tests/test_helmet_check.py`` checks every rule on synthetic input.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

Box = tuple[float, float, float, float]

ABSENT, HELMET, NO_HELMET = "absent", "helmet", "no_helmet"
POSITIONS = ("P0", "D", "P1", "P2", "P3")
"""The classifier's seats, front to back: P0 a child in front of the driver, D the driver,
P1-P3 the passengers behind (read from the model's metadata; these are its values)."""
CLASSES = (ABSENT, HELMET, NO_HELMET)
CHILD = "P0"

CHECKING, COMPLIANT, VIOLATION, NOT_READ, NOT_JUDGED = (
    "checking", "compliant", "violation", "not read", "not judged")
"""Status of a bike: collecting readings; judged, every rider in a helmet; judged, at least one
rider without; seen but never readable (too small, at the frame edge, nobody on it); left
with too few readings to judge."""


# --------------------------------------------------------------------------- riders


@dataclass(frozen=True)
class RiderRules:
    """When a person counts as riding a bike (all fractions of the boxes' sizes)."""

    min_overlap: float = 0.2
    """Share of the person's box that must overlap the bike's box."""
    centre_slack: float = 0.1
    """The person's centre may lie this far (share of the bike width) outside the bike box."""
    head_above: float = 0.1
    """The person's top must be above the bike's top plus this share of the bike height."""
    reach_into: float = 0.3
    """The person's bottom must reach this share of the bike height into the bike box."""


def assign_riders(persons: np.ndarray, bikes: np.ndarray,
                  rules: RiderRules | None = None) -> list[int]:
    """Row of the bike each person rides, or -1: the bike their box overlaps most, if they sit
    over it (centre over the bike, head above its top, lower body inside it)."""
    rules = rules or RiderRules()
    out = []
    for px0, py0, px1, py1 in np.asarray(persons, dtype=float).reshape(-1, 4):
        area = max(1e-6, (px1 - px0) * (py1 - py0))
        centre = (px0 + px1) / 2
        best, best_share = -1, 0.0
        for row, (bx0, by0, bx1, by1) in enumerate(np.asarray(bikes, float).reshape(-1, 4)):
            bw, bh = bx1 - bx0, by1 - by0
            inter = max(0.0, min(px1, bx1) - max(px0, bx0)) * max(0.0, min(py1, by1)
                                                                   - max(py0, by0))
            if inter <= 0:
                continue
            if not bx0 - rules.centre_slack * bw <= centre <= bx1 + rules.centre_slack * bw:
                continue
            if py0 > by0 + rules.head_above * bh or py1 < by0 + rules.reach_into * bh:
                continue
            share = inter / area
            if share > best_share:
                best, best_share = row, share
        out.append(best if best_share >= rules.min_overlap else -1)
    return out


def union_box(boxes: Sequence[Sequence[float]]) -> Box:
    """The smallest box holding all ``boxes``."""
    array = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return (float(array[:, 0].min()), float(array[:, 1].min()),
            float(array[:, 2].max()), float(array[:, 3].max()))


def crop_box(box: Box, margin: float, width: int, height: int) -> tuple[int, int, int, int]:
    """``box`` widened by ``margin`` of its size on every side, inside the frame (integers)."""
    x0, y0, x1, y1 = box
    mx, my = margin * (x1 - x0), margin * (y1 - y0)
    return (int(max(0, math.floor(x0 - mx))), int(max(0, math.floor(y0 - my))),
            int(min(width, math.ceil(x1 + mx))), int(min(height, math.ceil(y1 + my))))


def at_edge(box: Box, width: int, height: int, edge_px: float) -> bool:
    """True when ``box`` comes within ``edge_px`` of the frame border (it may be cut off)."""
    x0, y0, x1, y1 = box
    return x0 <= edge_px or y0 <= edge_px or x1 >= width - edge_px or y1 >= height - edge_px


# --------------------------------------------------------------------------- readings


def decode(probabilities: np.ndarray, classes: Sequence[str] = CLASSES) -> tuple[str, ...]:
    """The most likely class of every seat: ``(positions, classes)`` -> one name per seat."""
    array = np.asarray(probabilities, dtype=float)
    return tuple(classes[int(k)] for k in array.argmax(axis=1))


@dataclass(frozen=True)
class Reading:
    """One classifier reading of a bike: the state of every seat, and how tall the crop was."""

    t: float
    states: tuple[str, ...]
    height_px: float
    riders_seen: int = 0
    """People the detector put on the bike in that frame (for comparison only)."""


def riders_in(states: Sequence[str], positions: Sequence[str] = POSITIONS) -> list[str]:
    """States of the occupied seats behind the child seat, front to back."""
    return [s for p, s in zip(positions, states, strict=True) if p != CHILD and s != ABSENT]


# --------------------------------------------------------------------------- the verdict


@dataclass(frozen=True)
class JudgeRules:
    """When a bike is read, and how its readings become a verdict (README "How it works")."""

    every_s: float = 0.12
    """Time between two readings of one bike (about 8 a second)."""
    min_box_px: float = 100.0
    """A bike is read only while the box of bike + riders is at least this tall (pixels)."""
    min_readings: int = 4
    """Readings needed before a bike can be judged."""
    max_readings: int = 10
    """A bike is judged at once when it has this many readings."""
    no_helmet_share: float = 0.5
    """A rider is "no helmet" when at least this share of the bike's readings say so ..."""
    min_no_votes: int = 2
    """... and at least this many."""
    judge_after_s: float = 0.2
    """A bike with enough readings that has not been readable for this long is judged now
    (it is leaving, too small or hidden): the snapshot still shows it."""
    lost_s: float = 1.5
    """A bike unseen this long is forgotten; with too few readings it stays "not judged"."""
    count_child: bool = True
    """Report the classifier's child seat in front of the driver (P0) as a rider."""

    def threshold(self, readings: int) -> int:
        """"No helmet" votes a seat needs out of ``readings``."""
        return max(self.min_no_votes, math.ceil(self.no_helmet_share * readings - 1e-9))


@dataclass(frozen=True)
class Verdict:
    riders: int
    seats: tuple[str, ...]
    """Seat name of every rider, front to back (``P0`` a child in front, ``D``, ``P1`` ...)."""
    states: tuple[str, ...]
    """``helmet`` or ``no_helmet`` per rider."""
    no_votes: tuple[int, ...]
    """Readings that called each rider "no helmet"."""
    readings: int
    threshold: int

    @property
    def helmets(self) -> int:
        return self.states.count(HELMET)

    @property
    def no_helmet(self) -> int:
        return self.states.count(NO_HELMET)

    @property
    def violation(self) -> bool:
        return self.no_helmet > 0


def vote(readings: Sequence[Reading], rules: JudgeRules,
         positions: Sequence[str] = POSITIONS) -> Verdict:
    """The verdict of one bike from all its readings.

    The number of riders is the most common count over the readings (a tie goes to the larger
    count: a rider hidden in some views is still there). Rider ``k`` is the ``k``-th occupied
    seat of a reading, front to back; it is "no helmet" when ``rules.threshold`` readings say
    so, otherwise "helmet". The child seat is a rider when most readings see one there.
    """
    n = len(readings)
    threshold = rules.threshold(n)
    sequences = [riders_in(r.states, positions) for r in readings]
    counts = Counter(len(s) for s in sequences)
    riders = max(counts, key=lambda c: (counts[c], c)) if counts else 0
    seats = [p for p in positions if p != CHILD][:riders]
    states, votes = [], []
    for k in range(riders):
        no = sum(1 for s in sequences if len(s) > k and s[k] == NO_HELMET)
        states.append(NO_HELMET if no >= threshold else HELMET)
        votes.append(no)
    if rules.count_child and CHILD in positions:
        seat = list(positions).index(CHILD)
        child = [r.states[seat] for r in readings if r.states[seat] != ABSENT]
        if 2 * len(child) > n:
            no = child.count(NO_HELMET)
            seats.insert(0, CHILD)
            states.insert(0, NO_HELMET if no >= threshold else HELMET)
            votes.insert(0, no)
    return Verdict(len(states), tuple(seats), tuple(states), tuple(votes), n, threshold)


# --------------------------------------------------------------------------- bikes


@dataclass
class Bike:
    """One tracked motorbike in one shot."""

    number: int
    track_id: int
    shot: int
    first_s: float
    last_s: float
    box: Box
    readings: list[Reading] = field(default_factory=list)
    next_due: float = 0.0
    last_readable_s: float | None = None
    verdict: Verdict | None = None
    judged_s: float | None = None
    judged_by: str = ""
    best_height: float = 0.0
    """Height of the largest crop read so far (its image is the bike's snapshot)."""
    best_box: Box | None = None
    """Box of the bike and its riders in that reading's frame (the event's box)."""
    best_s: float | None = None
    """Time of that reading: the moment the bike was best seen (the event's picture)."""

    @property
    def status(self) -> str:
        if self.verdict is not None:
            return VIOLATION if self.verdict.violation else COMPLIANT
        if self.judged_by:  # gone (or cut, or video end) with too few readings
            return NOT_JUDGED
        return CHECKING if self.readings else NOT_READ

    @property
    def riders_seen(self) -> int:
        """The rider count the detector saw most often while the bike was read."""
        counts = Counter(r.riders_seen for r in self.readings)
        return max(counts, key=lambda c: (counts[c], c)) if counts else 0


class HelmetMonitor:
    """Every bike of the video: readings, verdicts, and when each bike is judged.

    The pipeline calls :meth:`seen` for every bike in a frame, :meth:`due` / :meth:`observe`
    for the readings, and :meth:`step` once per frame; bikes judged since the last call are
    returned by :meth:`observe`, :meth:`step`, :meth:`new_shot` and :meth:`finish`. A bike is
    judged once and never again.
    """

    def __init__(self, rules: JudgeRules | None = None,
                 positions: Sequence[str] = POSITIONS) -> None:
        self.rules = rules or JudgeRules()
        self.positions = tuple(positions)
        self.bikes: list[Bike] = []
        self.active: dict[int, Bike] = {}
        self.shot = 1
        self.shot_starts = [0.0]

    def seen(self, track_id: int, t: float, box: Box, *, readable: bool) -> Bike:
        bike = self.active.get(track_id)
        if bike is None:
            bike = Bike(len(self.bikes) + 1, track_id, self.shot, t, t, box, next_due=t)
            self.bikes.append(bike)
            self.active[track_id] = bike
        bike.last_s, bike.box = t, box
        if readable:
            bike.last_readable_s = t
        return bike

    def due(self, bike: Bike, t: float) -> bool:
        """True when ``bike`` (readable now) should be read in this frame."""
        return (bike.verdict is None and not bike.judged_by
                and len(bike.readings) < self.rules.max_readings and t >= bike.next_due - 1e-9)

    def observe(self, bike: Bike, reading: Reading) -> list[Bike]:
        bike.readings.append(reading)
        bike.next_due = reading.t + self.rules.every_s
        if len(bike.readings) >= self.rules.max_readings:
            return [self._judge(bike, reading.t, "enough readings")]
        return []

    def step(self, t: float) -> list[Bike]:
        """Judge the bikes that stopped being readable, forget the ones long gone."""
        judged = []
        for track_id, bike in list(self.active.items()):
            if bike.verdict is None and not bike.judged_by \
                    and len(bike.readings) >= self.rules.min_readings \
                    and bike.last_readable_s is not None \
                    and t - bike.last_readable_s >= self.rules.judge_after_s - 1e-9:
                judged.append(self._judge(bike, t, "no longer readable"))
            if t - bike.last_s >= self.rules.lost_s - 1e-9:
                if bike.verdict is None and not bike.judged_by:
                    bike.judged_by = "left with too few readings" if bike.readings else ""
                del self.active[track_id]
        return judged

    def _close_all(self, t: float, reason: str) -> list[Bike]:
        judged = []
        for bike in self.active.values():
            if bike.verdict is not None or bike.judged_by:
                continue
            if len(bike.readings) >= self.rules.min_readings:
                judged.append(self._judge(bike, t, reason))
            elif bike.readings:
                bike.judged_by = f"{reason} with too few readings"
        self.active = {}
        return judged

    def new_shot(self, t: float) -> list[Bike]:
        """A scene cut: judge (or give up on) every bike of the old shot."""
        judged = self._close_all(t, "scene cut")
        self.shot += 1
        self.shot_starts.append(t)
        return judged

    def finish(self, t: float) -> list[Bike]:
        """The video ended: judge what can be judged (idempotent)."""
        return self._close_all(t, "video end")

    def _judge(self, bike: Bike, t: float, reason: str) -> Bike:
        bike.verdict = vote(bike.readings, self.rules, self.positions)
        bike.judged_s, bike.judged_by = t, reason
        return bike

    # -- results -------------------------------------------------------------------------

    def judged(self, bikes: Sequence[Bike] | None = None) -> list[Bike]:
        return [b for b in (self.bikes if bikes is None else bikes) if b.verdict is not None]


def compliance_pct(bikes: Sequence[Bike]) -> float | None:
    """Share of judged bikes on which every rider wears a helmet, in per cent."""
    judged = [b for b in bikes if b.verdict is not None]
    if not judged:
        return None
    return round(100 * sum(not b.verdict.violation for b in judged) / len(judged), 1)


def rate_rows(bikes: Sequence[Bike], bin_s: float, until_s: float) -> list[dict]:
    """Bikes judged per time bin (by the moment they were judged), with the compliance rate
    and the riders with and without a helmet; one row per bin up to ``until_s``."""
    if bin_s <= 0:
        raise ValueError("bin_s must be positive")
    count = max(1, math.ceil(until_s / bin_s - 1e-9))
    bins: list[list[Bike]] = [[] for _ in range(count)]
    for bike in bikes:
        if bike.verdict is not None:
            bins[min(count - 1, int(bike.judged_s // bin_s))].append(bike)
    rows = []
    for k, members in enumerate(bins):
        share = compliance_pct(members)
        rows.append({
            "time_s": round(k * bin_s, 2),
            "bikes_judged": len(members),
            "compliant": sum(not b.verdict.violation for b in members),
            "violations": sum(b.verdict.violation for b in members),
            "riders": sum(b.verdict.riders for b in members),
            "riders_no_helmet": sum(b.verdict.no_helmet for b in members),
            "compliance_pct": "" if share is None else share,
        })
    return rows


# --------------------------------------------------------------------------- privacy


@dataclass(frozen=True)
class FaceRules:
    """Where a face is blurred (README "How it works", step 7).

    How tall a head is cannot be read from the person's box alone: the box of a rider ends at
    their feet in one frame and at the handlebar in the next, so its height can halve while the
    head stays the same. So the head is taken between a smallest and a largest guess; the blur
    starts by the smallest and ends by the largest, and covers the face whichever is right.
    """

    head_min: tuple[float, float] = (0.17, 0.3)
    """The smallest head, crown to chin: the lesser of these shares of box height and width."""
    head_max: tuple[float, float, float] = (0.27, 0.45, 1.35)
    """The largest head: the greatest of these shares of box height, box width and the width
    of the head in the mask (when a car hides the body, the box is little more than a head)."""
    rider_top: float = 0.2
    """A rider's blur starts this share of the smallest head below the top of the box: the top
    edge of the helmet or the hair stays visible. Anyone else's whole head is blurred."""
    below: float = 1.1
    """The blur ends at this many largest heads below the top of the box, under the chin."""
    width: float = 1.6
    """Blur width as a share of the head's width (from the mask), or of 45 % of the box: wide
    enough for a passenger looking past the driver, whom the detector often takes for one."""


def face_band(box: Box, mask: np.ndarray | None, *, riding: bool,
              rules: FaceRules | None = None) -> tuple[int, int, int, int] | None:
    """The rectangle of a person's face to blur (frame pixels), or ``None`` if empty.

    The head's left and right edges come from the person's mask in the head rows when there
    is one (a head is seldom in the middle of a side view), else from the box centre.
    """
    rules = rules or FaceRules()
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    small = min(rules.head_min[0] * h, rules.head_min[1] * w)
    large = max(rules.head_max[0] * h, rules.head_max[1] * w)
    left, right = None, None
    if mask is not None and mask.any():
        rows = mask[max(0, int(y0)):max(0, int(math.ceil(y0 + small))), :]
        columns = np.flatnonzero(rows.any(axis=0)) if rows.size else np.array([])
        if len(columns):
            left, right = float(columns[0]), float(columns[-1] + 1)
            large = max(large, rules.head_max[2] * (right - left))
            if right - left > 0.8 * w:  # an arm or a neighbour: keep to the box centre
                left, right = None, None
    if left is None:
        centre, half = (x0 + x1) / 2, 0.225 * w
        left, right = centre - half, centre + half
    centre, half = (left + right) / 2, rules.width * (right - left) / 2
    by0 = y0 + rules.rider_top * small if riding else y0 - 0.05 * large
    by1 = min(y1, y0 + rules.below * large)
    band = (int(math.floor(centre - half)), int(math.floor(by0)),
            int(math.ceil(centre + half)), int(math.ceil(by1)))
    if band[2] - band[0] < 2 or band[3] - band[1] < 2:
        return None
    return band


@dataclass
class _Face:
    band: tuple[int, int, int, int]
    last_s: float
    sure: bool
    """The detector was sure of the person at least once: only such a face is held."""
    speed: tuple[float, float] = (0.0, 0.0)
    """Pixels per second, right and down, smoothed."""


class FaceMemory:
    """Keeps blurring a face for ``hold_s`` after the detector loses the person (a missed
    detection would otherwise show it for a frame or two), where it was and where it was going.

    Faces are followed by position, not by track number: a tracker gives no number to a new or
    doubtful person and changes the number of others, and either loses the face to hold.
    """

    def __init__(self, hold_s: float = 0.5) -> None:
        self.hold_s = hold_s
        self.faces: list[_Face] = []

    def update(self, t: float, seen: Sequence[tuple[int, int, int, int]],
               sure: Sequence[bool] | None = None) -> list[tuple[int, int, int, int]]:
        """Remember the bands ``seen`` now; return the held bands of the faces seen within
        ``hold_s`` that no band of this frame continues. ``sure``: which bands belong to people
        the detector is sure of (default all)."""
        sure = [True] * len(seen) if sure is None else sure
        self.faces = [f for f in self.faces if t - f.last_s <= self.hold_s + 1e-9]
        pairs = sorted((distance, k, j) for k, face in enumerate(self.faces)
                       for j, band in enumerate(seen)
                       if (distance := _apart(_moved(face, t), band)) < 1.0)
        old, new = {}, set()
        for _, k, j in pairs:  # nearest first, each face and each band once
            if k not in old and j not in new:
                old[k] = j
                new.add(j)
        held = []
        for k, face in enumerate(self.faces):
            if k not in old:
                if not face.sure:
                    continue
                moved = _moved(face, t)
                held.append((min(face.band[0], moved[0]), min(face.band[1], moved[1]),
                             max(face.band[2], moved[2]), max(face.band[3], moved[3])))
                continue
            band, gap = seen[old[k]], max(1e-6, t - face.last_s)
            now = ((band[0] + band[2] - face.band[0] - face.band[2]) / 2 / gap,
                   (band[1] - face.band[1]) / gap)
            face.speed = tuple(0.7 * v + 0.3 * n for v, n in zip(face.speed, now, strict=True))
            face.band, face.last_s = band, t
            face.sure = face.sure or bool(sure[old[k]])
        self.faces += [_Face(band, t, bool(sure[j])) for j, band in enumerate(seen)
                       if j not in new]
        return held

    def reset(self) -> None:
        self.faces.clear()


def _moved(face: _Face, t: float) -> tuple[int, int, int, int]:
    """The face's band where its speed takes it by ``t``, at most half its width away."""
    x0, y0, x1, y1 = face.band
    limit = (x1 - x0) / 2
    dx, dy = (round(min(limit, max(-limit, v * (t - face.last_s)))) for v in face.speed)
    return x0 + dx, y0 + dy, x1 + dx, y1 + dy


def _apart(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """How far two bands are apart, in band widths: their centres sideways, their tops (the
    steadier edge) up and down."""
    size = max(1.0, (a[2] - a[0] + b[2] - b[0]) / 2)
    return math.hypot((a[0] + a[2] - b[0] - b[2]) / 2, a[1] - b[1]) / size


def blur_region(image: np.ndarray, band: tuple[int, int, int, int]) -> None:
    """Pixelate then smooth ``band`` of ``image`` in place (clipped to the image)."""
    height, width = image.shape[:2]
    x0, y0, x1, y1 = max(0, band[0]), max(0, band[1]), min(width, band[2]), min(height, band[3])
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    region = image[y0:y1, x0:x1]
    small = cv2.resize(region, (max(1, (x1 - x0) // 8), max(1, (y1 - y0) // 8)),
                       interpolation=cv2.INTER_AREA)
    coarse = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    k = max(3, ((min(x1 - x0, y1 - y0) // 3) | 1))
    image[y0:y1, x0:x1] = cv2.GaussianBlur(coarse, (k, k), 0)


# --------------------------------------------------------------------------- scene cuts
# Copied from projects/ppe-compliance/logic.py (SceneCutDetector, CutRules), unchanged.


@dataclass(frozen=True)
class CutRules:
    threshold: float = 0.3
    """Bhattacharyya distance between the colour histograms of consecutive frames (0 = same
    colours, 1 = no overlap) from which the picture counts as a new shot."""
    min_gap_s: float = 1.0
    """No second cut within this time (a fade or a flash is one event)."""


class SceneCutDetector:
    """Finds hard cuts between shots from the colour histogram of a small copy of each frame.

    Camera motion and people moving change the histogram little; a cut to another place
    changes most of it.
    """

    SIZE = (96, 54)
    BINS = (12, 6, 6)

    def __init__(self, rules: CutRules | None = None) -> None:
        self.rules = rules or CutRules()
        self.previous: np.ndarray | None = None
        self.last_cut: float | None = None
        self.last_distance = 0.0

    def histogram(self, frame: np.ndarray) -> np.ndarray:
        small = cv2.resize(frame, self.SIZE, interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, list(self.BINS), [0, 180, 0, 256, 0, 256])
        return cv2.normalize(hist, hist).flatten()

    def update(self, frame: np.ndarray, t: float) -> bool:
        """True when ``frame`` starts a new shot."""
        hist = self.histogram(frame)
        previous, self.previous = self.previous, hist
        if previous is None:
            self.last_distance = 0.0
            return False
        self.last_distance = float(cv2.compareHist(previous, hist, cv2.HISTCMP_BHATTACHARYYA))
        if self.last_distance < self.rules.threshold:
            return False
        if self.last_cut is not None and t - self.last_cut < self.rules.min_gap_s:
            return False
        self.last_cut = t
        return True


# --------------------------------------------------------------------------- labels


def bike_label(bike: Bike, min_readings: int) -> str:
    """Short ASCII tag for the video: ``#7 2 riders, 1 NO HELMET``."""
    verdict = bike.verdict
    if verdict is not None:
        riders = f"{verdict.riders} rider" + ("s" if verdict.riders != 1 else "")
        if verdict.violation:
            return f"#{bike.number} {riders}, {verdict.no_helmet} NO HELMET"
        return f"#{bike.number} {riders}, helmets ok"
    if bike.status == NOT_JUDGED:
        return f"#{bike.number} not judged"
    if bike.readings:
        return f"#{bike.number} checking"
    return f"#{bike.number}"


def verdict_text(verdict: Verdict) -> str:
    """``2 riders: D helmet, P1 NO helmet``."""
    parts = [f"{seat} {'helmet' if state == HELMET else 'NO helmet'}"
             for seat, state in zip(verdict.seats, verdict.states, strict=True)]
    return f"{verdict.riders} rider{'s' if verdict.riders != 1 else ''}: " + ", ".join(parts)
