"""Read one *fixed* staff. No learned model or temporal smoothing.

The upper part must stay dry. The original contrast-only estimate is a cross-check.
With a dry reference, look for where the local *pattern* of ticks changes, even
if contrast is still high in the reflection.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Staff:
    """Two marks at the centre of the staff, from high to low. Width in pixels."""

    start: tuple[float, float]
    end: tuple[float, float]
    upper_cm: float
    lower_cm: float
    width: int

    def __post_init__(self):
        if not np.isfinite([*self.start, *self.end, self.upper_cm, self.lower_cm]).all():
            raise ValueError("The marks and their readings must be finite.")
        if self.end[1] - self.start[1] < 100 or self.width < 8:
            raise ValueError("Use two marks at least 100 px apart vertically and width >= 8 px.")
        if self.upper_cm <= self.lower_cm:
            raise ValueError("The upper mark must have a higher reading.")

    def point(self, fraction: float) -> tuple[int, int]:
        (x0, y0), (x1, y1) = self.start, self.end
        return round(x0 + (x1 - x0) * fraction), round(y0 + (y1 - y0) * fraction)

    def level(self, fraction: float) -> float:
        return self.upper_cm + fraction * (self.lower_cm - self.upper_cm)

    def anchor(self) -> tuple[int, int, int, int]:
        """Dry patch on the upper staff, slightly left of centre for the tick column."""
        width = round(self.width * 1.48)
        x = round(self.point(0.137)[0] - 0.55 * width)
        y = self.point(0)[1]
        return x, y, x + width, self.point(0.274)[1]

    def check(self, width: int, height: int):
        x0, y0, x1, y1 = self.anchor()
        if not (
            0 <= x0 < x1 <= width
            and 0 <= y0 < y1 <= height
            and self.end[1] < height
            and all(
                self.width / 2 <= x < width - self.width / 2 for x in (self.start[0], self.end[0])
            )
        ):
            raise ValueError("The gauge and its dry patch must fit inside the frame.")


@dataclass(frozen=True)
class Reading:
    status: str
    cm: float | None = None
    point: tuple[int, int] | None = None
    match: float | None = None
    confidence: str = "none"
    reason: str = ""
    pattern_drop: float | None = None
    contrast_cm: float | None = None


# These fractions were fixed using the calibration images. Do not extend the
# fitted line outside the supported region when the maximum is at an edge.
TOP = 295 / 625
BOTTOM = 585 / 625


def boundary(contrast: np.ndarray) -> float | None:
    """Position along the measured 72% strip, or None if no dry texture."""
    baseline = np.median(contrast[:125])
    if not np.isfinite(baseline) or baseline <= 0:
        return None
    # Find the split with the largest cumulative excess of dry-edge energy.
    score = np.cumsum(np.clip(contrast / baseline, 0, 1) - 0.67)
    return (175 + int(np.argmax(score))) / 625


def strip(gray, staff, dx=0, dy=0):
    """Sample the painted strip at fixed fractions on a 625-row calibration grid."""
    f = np.arange(175, 625) / 625
    (x0, y0), (x1, y1) = staff.start, staff.end
    rows = np.rint(y0 + f * (y1 - y0)).astype(int) + dy
    cols = (
        np.rint(x0 + f * (x1 - x0)).astype(int)[:, None]
        + dx
        + np.arange(staff.width)
        - staff.width // 2
    )
    h, w = gray.shape
    if rows.min() < 0 or rows.max() >= h or cols.min() < 0 or cols.max() >= w:
        return None
    return gray[rows[:, None], cols]


def local_similarity(a, b, window):
    """Local zero-mean correlation across the staff, invariant to offset and gain."""

    def average(values):
        return cv2.blur(values.mean(axis=1)[:, None], (1, window)).ravel()

    u, v = average(a), average(b)
    var_a, var_b = average(a * a) - u * u, average(b * b) - v * v
    return (average(a * b) - u * v) / np.sqrt(np.maximum(var_a * var_b, 1))


def tick_profile(image):
    smooth = cv2.GaussianBlur(image.astype(float), (7, 7), 1.6)
    return smooth, cv2.Sobel(smooth, cv2.CV_64F, 0, 1)


def pattern_boundary(current, dry, stop):
    """Find a change from intact printing to water. Require support on both sides."""
    intensity, gradient = tick_profile(current)
    similarity = (
        0.55 * local_similarity(intensity, dry[0], 19)
        + 0.45 * local_similarity(gradient, dry[1], 21)
    )[:stop]
    if np.mean(similarity[:125]) < 0.60:
        return None, None, "pattern mismatch"
    row = int(np.argmax(np.cumsum(similarity - 0.45)))
    if row < 120 or row > 410:
        return None, None, "outside band"
    if row > stop - 5:
        return None, None, "dry to limit"
    drop = float(np.mean(similarity[row - 20 : row]) - np.mean(similarity[row + 1 : row + 21]))
    if drop < 0.25:
        return None, drop, "unclear edge"
    return (175 + row) / 625, drop, "estimated"


class Reader:
    def __init__(
        self,
        staff: Staff,
        reference: np.ndarray | None = None,
        *,
        dry_frame: np.ndarray | None = None,
        dry_to_cm: float | None = None,
    ):
        self.staff = staff
        self.reference = reference
        self.dry = None
        self.stop = 450
        if dry_frame is not None:
            if dry_frame.ndim != 2:
                raise ValueError("The dry reference must be greyscale.")
            staff.check(dry_frame.shape[1], dry_frame.shape[0])
            x, y, r, b = staff.anchor()
            self.reference = dry_frame[y:b, x:r].copy()
            self.dry = tick_profile(strip(dry_frame, staff))
            # Leave half a comparison window above the bottom of the dry segment.
            limit = staff.lower_cm if dry_to_cm is None else dry_to_cm
            if not staff.lower_cm <= limit < staff.upper_cm:
                raise ValueError("Dry limit must lie between the two calibration marks.")
            fraction = (staff.upper_cm - limit) / (staff.upper_cm - staff.lower_cm)
            self.stop = round(fraction * 625) - 175 - 10
            if self.stop < 145:
                raise ValueError("More of the reference staff needs to be dry.")

    @property
    def low_cm(self):
        return self.staff.level(min(BOTTOM, (175 + self.stop - 5) / 625))

    def read(self, frame: np.ndarray) -> Reading:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        staff = self.staff
        staff.check(w, h)
        x, y, r, b = staff.anchor()
        if self.reference is None:
            self.reference = gray[y:b, x:r].copy()
        if self.reference.shape != (b - y, r - x):
            raise ValueError("Reference size and gauge differ. Recalibrate on this video.")
        if np.ptp(self.reference) == 0:
            return Reading("no dry pattern")
        mx, my = max(0, x - staff.width), max(0, y - staff.width)
        region = gray[my : b + staff.width, mx : r + staff.width]
        scores = cv2.matchTemplate(region, self.reference, cv2.TM_CCOEFF_NORMED)
        _, best, _, (u, v) = cv2.minMaxLoc(scores)
        dx, dy = u + mx - x, v + my - y
        if best < (0.50 if self.dry is not None else 0.65):
            return Reading("weak match", match=best)
        current = strip(gray, staff, dx, dy)
        if current is None:
            return Reading("staff clipped", match=best)
        stripe = cv2.GaussianBlur(current.astype(float), (5, 5), 1.4)
        energy = np.abs(cv2.Sobel(stripe, cv2.CV_64F, 0, 1)).mean(axis=1)
        location = boundary(cv2.blur(energy[:, None], (1, 17)).ravel())
        contrast_cm = (
            staff.level(location)
            if location is not None and TOP <= location <= BOTTOM and best >= 0.65
            else None
        )
        confidence, reason, drop = "review", "contrast only", None
        if self.dry is not None:
            location, drop, status = pattern_boundary(current, self.dry, self.stop)
            if location is None:
                return Reading(status, match=best, pattern_drop=drop, contrast_cm=contrast_cm)
            if best < 0.65:
                reason = "weak alignment"
            elif contrast_cm is None or abs(staff.level(location) - contrast_cm) > 2:
                reason = "possible reflection"
            elif drop < 0.45:
                reason = "weak transition"
            else:
                confidence, reason = "strong", "methods agree"
        elif contrast_cm is None:
            return Reading("no dry pattern" if location is None else "outside band", match=best)
        px, py = staff.point(location)
        return Reading(
            "estimated",
            staff.level(location),
            (px + dx, py + dy),
            best,
            confidence,
            reason,
            drop,
            contrast_cm,
        )
