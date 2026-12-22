"""Independent observations of one stationary maize dish. No temporal voting."""

from dataclasses import dataclass, replace
from math import isfinite


@dataclass(frozen=True)
class Seed:
    # The exported TensorFlow model uses normalized y, x coordinates.
    top: float
    left: float
    bottom: float
    right: float
    label: int
    score: float

    def valid(self):
        return (
            self.label in (1, 2)
            and 0.50 <= self.score <= 1
            and 0 <= self.top < self.bottom <= 1
            and 0 <= self.left < self.right <= 1
        )

    def iou(self, b):
        h = max(0, min(self.bottom, b.bottom) - max(self.top, b.top))
        w = max(0, min(self.right, b.right) - max(self.left, b.left))
        area = (self.bottom - self.top) * (self.right - self.left)
        other = (b.bottom - b.top) * (b.right - b.left)
        return h * w / (area + other - h * w)


def select(seeds):
    """Apply the feasibility thresholds, including suppression across opposite classes."""
    kept = []
    for candidate in sorted((s for s in seeds if s.valid()), key=lambda s: -s.score):
        if all(b.iou(candidate) < 0.50 for b in kept):
            kept.append(candidate)
    return kept


@dataclass(frozen=True)
class Reading:
    index: int
    hours: float
    found: int
    sprouted: int
    percent: float | None
    review: str


class Dish:
    """Flag changes in either count. Withhold the percentage on an unstable denominator."""

    def __init__(self, minutes):
        if not isfinite(minutes) or minutes <= 0:
            raise ValueError("Enter a positive capture interval in minutes.")
        self.minutes = minutes
        self.total = 0
        self.previous = None

    def read(self, index, seeds):
        found = len(seeds)
        sprouted = sum(b.label == 2 for b in seeds)
        if self.total == 0:
            self.total = found
        reason = ""
        percent = None
        if not found:
            reason = "No seeds detected"
        elif found != self.total:
            reason = "Total differs from baseline"
        else:
            percent = round(100 * sprouted / found, 2)
            if self.previous is not None:
                if self.previous.percent is None:
                    reason = "Check after gap"
                elif self.previous.sprouted > sprouted:
                    reason = "Count fell"
                elif self.previous.sprouted < sprouted:
                    reason = "Count rose"
        row = Reading(index, index * self.minutes / 60, found, sprouted, percent, reason)
        self.previous = row
        return row


def review_context(readings, detections, tips):
    """Attach inspection reasons without changing a single count or percentage.

    A small root can be hard to see just before a count rises. Look back at
    most four captures and two hours, only across a flat, uninterrupted count.
    """
    rows = []
    for r, boxes, candidates in zip(readings, detections, tips, strict=True):
        reason = r.review
        if not reason and candidates:
            reason = "Possible tip"
        if not reason and any(b.label == 1 and b.score <= 0.95 for b in boxes):
            reason = "Uncertain box"
        if not reason:
            for after in readings[r.index + 1 : r.index + 5]:
                if after.hours - r.hours > 2 or after.percent is None:
                    break
                if after.sprouted != r.sprouted:
                    if after.sprouted > r.sprouted:
                        reason = "Before rise"
                    break
        rows.append(replace(r, review=reason))
    return rows
