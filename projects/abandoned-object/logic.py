"""Left-luggage logic: the model-free part that decides what is an object, whose it is and when
it is left behind.

Vocabulary:

* **long-term background** - what the empty scene looks like. Learned in the first seconds as
  the per-pixel median of a few frames with the people masked out (a pixel nobody uncovered yet
  is *unknown* and learned later, so a person standing there at the start leaves no ghost), then
  following slow light changes where nothing is going on.
* **short-term background** - the median of the last ~2 s of frames. A person walking by is
  gone from it; something that was put down and stays is in it.
* **static pixel** - one where the short-term background differs from the long-term one, the
  current frame matches the short-term one (it does not move), no person covers it, and that
  has held for ``rest_frames``. Connected static pixels of a plausible size are a **blob**.
* **object** - a blob followed over time. It *came to rest* about ``rest_frames`` plus half the
  short-term window before it was confirmed. It is **removed** when, with no person covering
  it, the frame looks like the long-term background again over most of its pixels.
* **owner** - the tracked person nearest the object in the seconds before it came to rest
  (within ``radius``). An object with no owner (something that was there from the start, a
  shadow, a change of light) never raises an alarm.
* **unattended** - nobody within ``radius`` for ``unattended_frames``; **abandoned** - nobody
  within ``radius`` for ``abandoned_frames``. Abandoned is an alarm and stays until the object
  is removed; unattended ends when someone comes back.
* **picked up** - removed while a person was at it; the person is compared with the owner by
  track id, then by the colours of their clothes (people get a new track id when they leave and
  come back, and no re-identification model is used).

Everything here is unit-tested on synthetic frames and tracks (``tests/test_abandoned_object.py``).
"""

from __future__ import annotations

import warnings
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

Box = tuple[int, int, int, int]
"""``x0, y0, x1, y1`` in analysis pixels, ``x1`` / ``y1`` exclusive."""


def seconds_to_frames(seconds: float, fps: float) -> int:
    """Convert a duration to a whole number of frames (rounded, never negative)."""
    return max(0, round(seconds * fps))


# --- background model --------------------------------------------------------------------------


class BackgroundModel:
    """Long-term against short-term background, on small blurred BGR frames.

    Args:
        shape: ``(height, width)`` of the frames given to :meth:`update`.
        learn_frames: frames from the start used to learn the long-term background.
        sample_every: a short-term (and learning) sample is taken every this many frames.
        short_samples: samples in the short-term median.
        change_threshold: grey levels (largest channel difference) between the short-term and
            the long-term background that count as a change.
        still_threshold: largest difference between the frame and the short-term background
            for a pixel to count as not moving.
        rest_frames: how long a pixel must be changed and still to become static.
        adapt_frames: time constant with which the long-term background follows slow changes
            where nothing is going on (``0`` freezes it).
        roi: boolean mask of the analysed area (``None`` = everything).
    """

    def __init__(self, shape: tuple[int, int], *, learn_frames: int, sample_every: int = 4,
                 short_samples: int = 13, change_threshold: float = 35.0,
                 still_threshold: float = 25.0, rest_frames: int = 38, adapt_frames: int = 750,
                 roi: np.ndarray | None = None) -> None:
        height, width = shape
        self.shape = (height, width)
        self.learn_frames = max(1, int(learn_frames))
        self.sample_every = max(1, int(sample_every))
        self.change_threshold = float(change_threshold)
        self.still_threshold = float(still_threshold)
        self.rest_frames = max(1, int(rest_frames))
        self.adapt_frames = max(0, int(adapt_frames))
        self.roi = np.ones(shape, bool) if roi is None else np.asarray(roi, bool)
        self.long: np.ndarray | None = None
        """Long-term background (float32 BGR, so slow changes add up), ``None`` while learning."""
        self.long_u8: np.ndarray | None = None
        self.known = np.zeros(shape, bool)
        """Pixels whose long-term background has been seen free of people."""
        self.short: np.ndarray | None = None
        """Short-term background (uint8 BGR): the median of the last samples."""
        self.change = np.zeros(shape, bool)
        """Where the short-term background differs from the long-term one."""
        self.age = np.zeros(shape, np.int32)
        """Frames each pixel has been changed and still (frozen while a person covers it)."""
        self._unknown_still = np.zeros(shape, np.int32)
        samples = max(3, int(short_samples))
        self._samples: deque[np.ndarray] = deque(maxlen=samples + (samples % 2 == 0))  # odd
        self._learn: list[tuple[np.ndarray, np.ndarray]] = []
        self._next_sample = 0
        self._last_index: int | None = None
        self._first_index: int | None = None
        self._last_adapt: int | None = None

    @property
    def ready(self) -> bool:
        """True once the long-term background is learned and the short-term one exists."""
        return self.long is not None and self.short is not None

    @property
    def short_lag_frames(self) -> int:
        """About how long a change takes to reach the short-term median (half its window)."""
        return self._samples.maxlen * self.sample_every // 2

    def update(self, frame: np.ndarray, people: np.ndarray, index: int) -> np.ndarray:
        """Feed one frame (uint8 BGR, already blurred) and the mask of the pixels people
        cover; return the boolean mask of static pixels (all False while learning)."""
        frame = as_uint8(frame)
        people = np.asarray(people, bool)
        step = 1 if self._last_index is None else max(1, index - self._last_index)
        self._last_index = index
        if self._first_index is None:
            self._first_index = index
        sampled = index >= self._next_sample
        if sampled:
            self._next_sample = index + self.sample_every
            self._samples.append(frame)
            if len(self._samples) >= 3:
                self.short = median_image(self._samples)
        if self.long is None:
            if sampled:
                self._learn.append((frame, people))
            if index - self._first_index + 1 >= self.learn_frames and len(self._learn) >= 3:
                self._finish_learning()
            return np.zeros(self.shape, bool)
        if self.short is None:
            return np.zeros(self.shape, bool)

        if sampled:
            self.change = channel_difference(self.short, self.long_u8) > self.change_threshold
        still = channel_difference(frame, self.short) < self.still_threshold
        candidate = self.change & still & ~people & self.known & self.roi
        # Age grows while changed and still, holds while a person covers the pixel (someone
        # walking past a bag must not reset it), and falls back fast otherwise.
        self.age = np.where(candidate, self.age + step,
                            np.where(people, self.age, np.maximum(self.age - 3 * step, 0)))
        np.minimum(self.age, self.rest_frames * 4, out=self.age)

        # Pixels nobody has uncovered since the start are learned once they stay still.
        unknown = ~self.known & ~people & still
        self._unknown_still = np.where(unknown, self._unknown_still + step, 0)
        learned = self._unknown_still >= self.rest_frames
        if learned.any():
            self._set_long(learned, self.short)
            self.known |= learned

        if self.adapt_frames and sampled:
            elapsed = step if self._last_adapt is None else index - self._last_adapt
            self._last_adapt = index
            quiet = ~self.change & still & ~people & (self.age == 0) & self.known
            rate = min(1.0, elapsed / self.adapt_frames)
            values = self.long[quiet]
            values += rate * (frame[quiet].astype(np.float32) - values)
            self._set_long(quiet, values)
        return self.age >= self.rest_frames

    def _set_long(self, region: np.ndarray, values: np.ndarray) -> None:
        """Write ``values`` (an image, or one value per pixel of ``region``) into the long-term
        background, keeping its uint8 copy in step."""
        if values.shape[:2] == self.shape:
            values = values[region]
        self.long[region] = values
        self.long_u8[region] = np.clip(np.rint(values), 0, 255).astype(np.uint8)

    def _finish_learning(self) -> None:
        frames = np.stack([frame for frame, _ in self._learn]).astype(np.float32)
        covered = np.stack([people for _, people in self._learn])
        free = ~covered
        self.known = free.any(axis=0)
        masked = np.where(free[..., None], frames, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN pixels: unknown
            long = np.nanmedian(masked, axis=0)
        self.long = np.nan_to_num(long, nan=0.0).astype(np.float32)
        self.long_u8 = np.clip(np.rint(self.long), 0, 255).astype(np.uint8)
        self._learn = []

    def difference(self, frame: np.ndarray) -> np.ndarray:
        """Largest channel difference between ``frame`` and the long-term background."""
        if self.long_u8 is None:
            return np.zeros(self.shape, np.uint8)
        return channel_difference(as_uint8(frame), self.long_u8)

    def forget(self, region: np.ndarray) -> None:
        """Reset the static age of ``region`` (after its object was removed)."""
        self.age[np.asarray(region, bool)] = 0

    def absorb(self, region: np.ndarray, frame: np.ndarray) -> None:
        """Make ``region`` of ``frame`` part of the long-term background (a ghost)."""
        region = np.asarray(region, bool)
        if self.long is not None:
            self._set_long(region, as_uint8(frame).astype(np.float32))
            self.known |= region
        self.age[region] = 0


def as_uint8(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.dtype == np.uint8:
        return image
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def median_image(images: Sequence[np.ndarray]) -> np.ndarray:
    """Per-pixel median (the lower one for an even count) of same-sized uint8 images.

    A partial bubble-sort network of ``cv2.min`` / ``cv2.max`` - about ten times faster than
    ``np.median`` along a new axis for a dozen images.
    """
    values = list(images)
    count = len(values)
    middle = (count - 1) // 2
    for done in range(count - middle):
        for j in range(count - 1 - done):
            low = cv2.min(values[j], values[j + 1])
            values[j + 1] = cv2.max(values[j], values[j + 1])
            values[j] = low
    return values[middle]


def channel_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per pixel, the largest absolute difference over the colour channels (uint8)."""
    difference = cv2.absdiff(a, b)
    if difference.ndim == 2:
        return difference
    channels = cv2.split(difference)
    largest = channels[0]
    for channel in channels[1:]:
        largest = cv2.max(largest, channel)
    return largest


# --- blobs -------------------------------------------------------------------------------------


@dataclass
class Blob:
    """A connected group of static pixels."""

    box: Box
    area: int
    mask: np.ndarray
    """Boolean mask at analysis size."""

    @property
    def centre(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.box
        return (x0 + x1) / 2, (y0 + y1) / 2


def find_blobs(static: np.ndarray, *, min_side: int, max_side: int, min_area: int,
               close_px: int = 3) -> list[Blob]:
    """Clean the static mask (open, then close gaps of ``close_px``) and return its connected
    parts whose longer side is between ``min_side`` and ``max_side`` pixels."""
    mask = np.asarray(static, np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if close_px > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close_px, close_px), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    blobs = []
    for label in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[label])
        if area < min_area or not min_side <= max(w, h) <= max_side:
            continue
        blobs.append(Blob((x, y, x + w, y + h), area, labels == label))
    return blobs


def edge_energy(gray: np.ndarray, region: np.ndarray) -> float:
    """Mean gradient magnitude of ``gray`` over ``region``."""
    gray = np.asarray(gray, np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    region = np.asarray(region, bool)
    return float(np.hypot(gx, gy)[region].mean()) if region.any() else 0.0


def contour_band(mask: np.ndarray, width: int = 2) -> np.ndarray:
    """The pixels within ``width`` of the outline of ``mask`` (inside and outside)."""
    mask = np.asarray(mask, np.uint8)
    kernel = np.ones((2 * width + 1, 2 * width + 1), np.uint8)
    return cv2.dilate(mask, kernel).astype(bool) & ~cv2.erode(mask, kernel).astype(bool)


def is_ghost(frame: np.ndarray, background: np.ndarray, mask: np.ndarray,
             ratio: float = 1.0) -> bool:
    """A blob is a *ghost* - the background uncovered where something stood when the
    long-term background was learned - when its outline has stronger edges in the background
    than in the frame: a new object brings its outline with it, an uncovered floor does not."""
    band = contour_band(mask)
    frame_gray = cv2.cvtColor(np.asarray(frame, np.float32), cv2.COLOR_BGR2GRAY)
    background_gray = cv2.cvtColor(np.asarray(background, np.float32), cv2.COLOR_BGR2GRAY)
    return edge_energy(background_gray, band) > ratio * edge_energy(frame_gray, band)


# --- people ------------------------------------------------------------------------------------


@dataclass
class Person:
    """One tracked person on one frame, in analysis pixels."""

    track_id: int
    box: tuple[float, float, float, float]
    histogram: np.ndarray | None = None
    """Colour histogram of the person's pixels (see :func:`colour_histogram`)."""

    @property
    def centre(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.box
        return (x0 + x1) / 2, (y0 + y1) / 2


def colour_histogram(frame_bgr: np.ndarray, mask: np.ndarray, bins: tuple[int, int] = (12, 6),
                     min_pixels: int = 30) -> np.ndarray | None:
    """Normalised hue-saturation histogram of the masked pixels (``None`` if too few)."""
    mask = np.asarray(mask, np.uint8)
    if int(mask.sum()) < min_pixels:
        return None
    hsv = cv2.cvtColor(np.asarray(frame_bgr, np.uint8), cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist([hsv], [0, 1], mask, list(bins), [0, 180, 0, 256])
    total = float(histogram.sum())
    return (histogram / total).astype(np.float32) if total > 0 else None


def mean_histogram(histograms: Sequence[np.ndarray | None]) -> np.ndarray | None:
    usable = [h for h in histograms if h is not None]
    if not usable:
        return None
    mean = np.mean(np.stack(usable), axis=0).astype(np.float32)
    return mean / float(mean.sum())


def histogram_distance(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    """Bhattacharyya distance (0 = same colours, 1 = nothing in common); ``None`` if unknown."""
    if a is None or b is None:
        return None
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


def centre_distance(box: Sequence[float], point: tuple[float, float]) -> float:
    x0, y0, x1, y1 = box
    return float(np.hypot((x0 + x1) / 2 - point[0], (y0 + y1) / 2 - point[1]))


class PeopleMemory:
    """Who was where, recently.

    A person missed by the detector for a few frames is still *present* for ``hold_frames``
    at their last position; the history of the last ``history_frames`` is kept to look back
    for an object's owner and for whoever picked it up.
    """

    def __init__(self, hold_frames: int, history_frames: int) -> None:
        self.hold_frames = max(0, int(hold_frames))
        self.history_frames = max(1, int(history_frames))
        self.history: deque[tuple[int, list[Person]]] = deque()
        self._last: dict[int, tuple[int, Person]] = {}

    def update(self, people: Sequence[Person], index: int) -> None:
        people = list(people)
        self.history.append((index, people))
        while self.history and self.history[0][0] < index - self.history_frames:
            self.history.popleft()
        for person in people:
            self._last[person.track_id] = (index, person)
        for track_id in [t for t, (seen, _) in self._last.items()
                         if index - seen > max(self.hold_frames, self.history_frames)]:
            del self._last[track_id]

    def present(self, index: int) -> list[Person]:
        """People seen within the last ``hold_frames`` (at their last seen position)."""
        return [person for seen, person in self._last.values()
                if index - seen <= self.hold_frames]

    def nearest(self, point: tuple[float, float], index: int) -> tuple[Person | None, float]:
        """The present person whose box centre is nearest ``point``, and the distance."""
        best, best_distance = None, float("inf")
        for person in self.present(index):
            distance = centre_distance(person.box, point)
            if distance < best_distance:
                best, best_distance = person, distance
        return best, best_distance

    def between(self, first: int, last: int) -> list[tuple[int, list[Person]]]:
        return [(index, people) for index, people in self.history if first <= index <= last]


# --- objects and their states ------------------------------------------------------------------


ATTENDED, UNATTENDED, ABANDONED, REMOVED = "attended", "unattended", "abandoned", "removed"


@dataclass(kw_only=True)
class Attendance:
    """The attended -> unattended -> abandoned state of one owned object."""

    state: str = ATTENDED
    alone_since: int | None = None
    """First frame of the current stretch with nobody within the radius."""
    unattended_frame: int | None = None
    """Frame of the latest change to unattended."""
    abandoned_frame: int | None = None
    near_frames: int = 0
    near_reported: bool = False


def attendance_step(item: Attendance, near: bool, index: int, step: int,
                    rules: Rules) -> str | None:
    """Advance ``item`` by one frame; return the change it made, if any.

    Someone within the radius for ``attend_frames`` ends *unattended* (``"attended"``); on an
    abandoned object it is reported once per approach (``"person_near"``) and the alarm stays.
    Nobody within it for ``unattended_frames`` / ``abandoned_frames`` (counted from the first
    frame without anyone) gives ``"unattended"`` / ``"abandoned"``.
    """
    if near:
        item.near_frames += step
        if item.near_frames < rules.attend_frames:
            return None
        item.alone_since = None
        if item.state == UNATTENDED:
            item.state = ATTENDED
            return "attended"
        if item.state == ABANDONED and not item.near_reported:
            item.near_reported = True
            return "person_near"
        return None
    item.near_frames = 0
    item.near_reported = False
    if item.alone_since is None:
        item.alone_since = index
    alone = index - item.alone_since
    if item.state == ATTENDED and alone >= rules.unattended_frames:
        item.state = UNATTENDED
        item.unattended_frame = index
        return "unattended"
    if item.state == UNATTENDED and alone >= rules.abandoned_frames:
        item.state = ABANDONED
        item.abandoned_frame = index
        return "abandoned"
    return None


@dataclass(kw_only=True, eq=False)
class StaticObject(Attendance):
    """An object that came to rest, from confirmation to removal."""

    object_id: int
    box: Box
    mask: np.ndarray
    confirmed_frame: int
    rest_frame: int
    """Estimated frame it came to rest."""
    owner: int | None = None
    owner_distance: float | None = None
    owner_histogram: np.ndarray | None = None
    removed_frame: int | None = None
    removed_by: int | None = None
    by_owner: str = ""
    """How the remover compares with the owner: ``same track``, ``similar clothes (d)``,
    ``different clothes (d)``, ``unknown``; empty if nobody was near."""
    missing_frames: int = 0
    occluded: bool = False
    nearest: tuple[int, float] | None = None
    """``(track_id, distance)`` of the nearest present person on the latest frame."""
    contacts: list[tuple[int, int, float]] = field(default_factory=list)
    """``(frame, track_id, distance)`` of the people within the radius, recent frames only."""

    @property
    def owned(self) -> bool:
        return self.owner is not None

    @property
    def active(self) -> bool:
        return self.state != REMOVED

    @property
    def centre(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.box
        return (x0 + x1) / 2, (y0 + y1) / 2


@dataclass(frozen=True)
class Event:
    frame: int
    object_id: int
    kind: str
    """``placed``, ``unattended``, ``attended``, ``abandoned``, ``person_near``, ``picked_up``,
    ``removed`` (nobody near)."""
    person: int | None = None
    note: str = ""


@dataclass
class Rules:
    """Thresholds of :class:`LeftLuggageMonitor`, in analysis pixels and frames."""

    radius: float
    owner_frames: int
    unattended_frames: int
    abandoned_frames: int
    attend_frames: int = 10
    clear_frames: int = 12
    present_fraction: float = 0.35
    occluded_fraction: float = 0.2
    owner_match: float = 0.35
    """Largest histogram distance at which a remover with another track id is called the owner."""
    pickup_frames: int = 50
    """How far before the removal the remover is looked for."""
    min_side: int = 6
    max_side: int = 46
    min_area: int = 30
    ghost_ratio: float = 1.0
    """See :func:`is_ghost`; ``0`` turns the check off."""


class LeftLuggageMonitor:
    """Follows the static objects of one fixed camera and decides their states.

    Feed :meth:`update` every frame (small blurred BGR frame, the uint8 frame for colours,
    the people on it, the mask of the pixels they cover, the frame index). Events are
    collected in :attr:`events`; :attr:`objects` holds every object seen (removed ones too).
    """

    def __init__(self, background: BackgroundModel, rules: Rules,
                 people: PeopleMemory | None = None) -> None:
        self.background = background
        self.rules = rules
        self.people = people or PeopleMemory(
            hold_frames=rules.attend_frames * 2,
            history_frames=rules.owner_frames + background.rest_frames
            + background.short_lag_frames + rules.pickup_frames)
        self.objects: list[StaticObject] = []
        self.events: list[Event] = []
        self.ghosts: list[tuple[int, Box]] = []
        """``(frame, box)`` of every blob dropped as a ghost."""
        self.rejected_unowned = 0
        self._next_id = 1
        self._cooldown = 4 * background.short_lag_frames
        self.index = -1

    # -- public -----------------------------------------------------------------------------

    @property
    def active(self) -> list[StaticObject]:
        return [obj for obj in self.objects if obj.active]

    def update(self, frame: np.ndarray, people: Sequence[Person], people_mask: np.ndarray,
               index: int) -> list[Event]:
        """Process one frame; return the events it produced."""
        if index <= self.index:
            raise ValueError(f"index must increase: got {index} after {self.index}")
        step = 1 if self.index < 0 else index - self.index
        self.index = index
        before = len(self.events)
        self.people.update(people, index)
        static = self.background.update(frame, people_mask, index)
        if not self.background.ready:
            return []
        difference = self.background.difference(frame)
        for obj in self.active:
            self._check_presence(obj, difference, people_mask, index, step)
        self._add_new_objects(static, frame, index)
        for obj in self.active:
            if obj.owned:
                self._update_state(obj, index, step)
            else:
                person, distance = self.people.nearest(obj.centre, index)
                obj.nearest = None if person is None else (person.track_id, distance)
        return self.events[before:]

    # -- presence and removal ---------------------------------------------------------------

    def _check_presence(self, obj: StaticObject, difference: np.ndarray,
                        people_mask: np.ndarray, index: int, step: int) -> None:
        area = max(1, int(obj.mask.sum()))
        obj.occluded = float((people_mask & obj.mask).sum()) / area > self.rules.occluded_fraction
        if obj.occluded:
            return  # nobody can tell while someone stands on it
        changed = float((difference[obj.mask] > self.background.change_threshold).mean())
        if changed >= self.rules.present_fraction:
            obj.missing_frames = 0
            return
        obj.missing_frames += step
        if obj.missing_frames >= self.rules.clear_frames:
            self._remove(obj, index - obj.missing_frames + step)

    def _remove(self, obj: StaticObject, frame: int) -> None:
        obj.state = REMOVED
        obj.removed_frame = frame
        self.background.forget(obj.mask)
        recent = [(f, track, d) for f, track, d in obj.contacts
                  if frame - self.rules.pickup_frames <= f <= frame]
        if recent:
            last_frame = max(f for f, _, _ in recent)
            _, track, _ = min((c for c in recent if c[0] == last_frame), key=lambda c: c[2])
            obj.removed_by = track
            obj.by_owner = self._compare_with_owner(obj, track, frame)
        if obj.owned:
            kind = "picked_up" if obj.removed_by is not None else "removed"
            self.events.append(Event(frame, obj.object_id, kind, obj.removed_by, obj.by_owner))

    def _compare_with_owner(self, obj: StaticObject, track: int, frame: int) -> str:
        if obj.owner is None:
            return ""
        if track == obj.owner:
            return "same track"
        history = self.people.between(frame - self.rules.pickup_frames, frame)
        histogram = mean_histogram([p.histogram for _, people in history for p in people
                                    if p.track_id == track])
        distance = histogram_distance(obj.owner_histogram, histogram)
        if distance is None:
            return "unknown"
        verdict = "similar clothes" if distance <= self.rules.owner_match else "different clothes"
        return f"{verdict} ({distance:.2f})"

    # -- new objects -------------------------------------------------------------------------

    def _add_new_objects(self, static: np.ndarray, frame: np.ndarray, index: int) -> None:
        rules = self.rules
        blobs = find_blobs(static, min_side=rules.min_side, max_side=rules.max_side,
                           min_area=rules.min_area)
        for blob in blobs:
            if any(index - obj.removed_frame <= self._cooldown and (obj.mask & blob.mask).any()
                   for obj in self.objects if obj.removed_frame is not None):
                self.background.forget(blob.mask)  # the short-term median still remembers it
                continue
            match = next((obj for obj in self.active if (obj.mask & blob.mask).any()), None)
            if match is not None:
                if not match.occluded and blob.area >= 0.5 * match.mask.sum():
                    match.mask, match.box = blob.mask | match.mask & static, blob.box
                continue
            if rules.ghost_ratio > 0 and is_ghost(frame, self.background.long, blob.mask,
                                                  rules.ghost_ratio):
                self.background.absorb(blob.mask, frame)
                self.ghosts.append((index, blob.box))
                continue
            self._create(blob, index)

    def _create(self, blob: Blob, index: int) -> None:
        rest = index - self.background.rest_frames - self.background.short_lag_frames
        obj = StaticObject(object_id=self._next_id, box=blob.box, mask=blob.mask,
                           confirmed_frame=index, rest_frame=rest)
        self._next_id += 1
        owner, distance, histograms = self._find_owner(blob.centre, rest)
        if owner is None:
            self.rejected_unowned += 1
        else:
            obj.owner, obj.owner_distance = owner, distance
            obj.owner_histogram = mean_histogram(histograms)
            obj.alone_since = self._last_alone_start(blob.centre, rest, index)
            self.events.append(Event(max(rest, 0), obj.object_id, "placed", owner,
                                     f"owner {distance:.0f} px away"))
        self.objects.append(obj)

    def _find_owner(self, centre: tuple[float, float],
                    rest: int) -> tuple[int | None, float | None, list]:
        """The track nearest ``centre`` in the ``owner_frames`` before ``rest`` (and the
        short lag after it), if within the radius, with its colour histograms."""
        window = self.people.between(rest - self.rules.owner_frames,
                                     rest + self.background.short_lag_frames)
        best: dict[int, float] = {}
        for _, people in window:
            for person in people:
                distance = centre_distance(person.box, centre)
                best[person.track_id] = min(distance, best.get(person.track_id, float("inf")))
        if not best:
            return None, None, []
        owner = min(best, key=best.get)
        if best[owner] > self.rules.radius:
            return None, None, []
        histograms = [p.histogram for _, people in window for p in people if p.track_id == owner]
        return owner, best[owner], histograms

    def _last_alone_start(self, centre: tuple[float, float], rest: int, index: int) -> int | None:
        """First frame after the last one (since ``rest``) with someone within the radius;
        ``None`` when someone is within it now."""
        last_near = None
        for frame, people in self.people.between(rest, index):
            if any(centre_distance(p.box, centre) <= self.rules.radius for p in people):
                last_near = frame
        if last_near == index:
            return None
        return rest if last_near is None else last_near + 1

    # -- states ------------------------------------------------------------------------------

    def _update_state(self, obj: StaticObject, index: int, step: int) -> None:
        rules = self.rules
        person, distance = self.people.nearest(obj.centre, index)
        obj.nearest = None if person is None else (person.track_id, distance)
        obj.contacts = [c for c in obj.contacts if c[0] >= index - rules.pickup_frames]
        near = person is not None and distance <= rules.radius
        if near:
            obj.contacts.append((index, person.track_id, distance))
        change = attendance_step(obj, near, index, step, rules)
        if change in ("attended", "person_near"):
            self.events.append(Event(index, obj.object_id, change, person.track_id,
                                     self._compare_with_owner(obj, person.track_id, index)))
        elif change == "unattended":
            self.events.append(Event(index, obj.object_id, change, None,
                                     f"nobody within the radius since frame {obj.alone_since}"))
        elif change == "abandoned":
            self.events.append(Event(index, obj.object_id, change, obj.owner,
                                     f"owner #{obj.owner} gone; nobody within the radius "
                                     f"since frame {obj.alone_since}"))

    def alone_seconds(self, obj: StaticObject, fps: float) -> float | None:
        """Seconds with nobody within the radius, on the latest frame (``None`` if someone is)."""
        if obj.alone_since is None or not obj.active:
            return None
        return (self.index - obj.alone_since) / fps
