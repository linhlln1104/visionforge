"""Gauge reading: the model-free logic - needle angle, line fit, calibration, alarms.

Everything here is classical image processing (OpenCV and numpy) and plain arithmetic, so it
is unit-tested on dials drawn with OpenCV (``tests/test_gauge_reading.py``).

Angles. Inside this module angles are *image angles*: degrees from the 3 o'clock direction,
growing clockwise on screen (the image y axis points down), the convention of
``cv2.warpPolar`` and ``atan2(dy, dx)``. The configuration uses *clock angles* - degrees
clockwise from 12 o'clock, easier to read off a dial - and :func:`clock_to_image` /
:func:`image_to_clock` convert between the two.

One frame of one gauge (:class:`NeedleReader`):

1. **Needle signal** (:func:`needle_signal`): bright on dark uses the darkest colour channel
   (a white needle is bright in all three, coloured print in one or two); dark on light the
   inverse of the brightest; ``red`` the redness.
2. **Polar profile**: the signal is unwrapped around the dial centre (0.25 degree steps) and
   averaged over a ring that skips the hub and the numerals. A static background is removed
   *along the angle*: each angle minus the median of its neighbourhood, so broad glows and
   the hub halo go and a narrow needle stays - even one that never moves, which a background
   learned over time would erase.
3. **Coarse angle**: the strongest peak, refined to sub-step precision; the second strongest
   peak outside +-20 degrees gives the separation part of the confidence.
4. **Line fit**: along the needle, at every radius of a wider ring, the needle's cross-section
   centre (local contrast) gives one point; a weighted straight line is fitted to them, with
   one round of outlier rejection. A needle whose pivot is not the dial centre is still a
   straight line, so the fit absorbs the offset.
5. **Reading**: where that line crosses the tick circle (the dial radius), as a clock angle,
   turned into a value by the calibration.

Across frames: :class:`ShiftTracker` (phase correlation, camera shake), :class:`PivotEstimator`
(the point nearest to all needle lines) and :class:`Alarm` (threshold with hysteresis, hold
and release times).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

Polarity = Literal["bright", "dark"]
Channel = Literal["neutral", "luma", "red"]
Direction = Literal["clockwise", "counterclockwise"]

ANGLE_STEPS = 1440
"""Angular resolution of the polar unwrap: 0.25 degree."""


# --------------------------------------------------------------------------- angles


def clock_to_image(clock_deg: float) -> float:
    """Clock angle (clockwise from 12 o'clock) -> image angle (clockwise from 3 o'clock)."""
    return (clock_deg - 90.0) % 360.0


def image_to_clock(image_deg: float) -> float:
    return (image_deg + 90.0) % 360.0


def angle_diff(a: float, b: float) -> float:
    """Signed smallest difference ``a - b`` in degrees, in [-180, 180)."""
    return (a - b + 180.0) % 360.0 - 180.0


# --------------------------------------------------------------------------- calibration


@dataclass(frozen=True)
class Mark:
    """One calibration mark: the dial shows ``value`` at clock angle ``angle``."""

    angle: float
    value: float


class Calibration:
    """Clock angle -> value, from two marks (linear) or a table of marks (piecewise linear).

    The marks are ordered along the scale in ``direction`` (the way the values grow) starting
    from the first mark; the sweep from the first to the last must be under 360 degrees.
    Two marks give a linear scale, extrapolated beyond them (a needle resting below the first
    mark reads below its value). Three or more give a piecewise-linear table - for scales that
    are not linear - extrapolated with its end segments. An angle in the dead zone between the
    last and the first mark counts as beyond whichever end is nearer.
    """

    def __init__(self, marks: Sequence[Mark], direction: Direction = "clockwise") -> None:
        if len(marks) < 2:
            raise ValueError("a calibration needs at least two marks")
        self.marks = list(marks)
        self.direction = direction
        sweeps = [self._sweep_from_first(m.angle) for m in self.marks]
        if any(b <= a for a, b in zip(sweeps, sweeps[1:], strict=False)):
            raise ValueError(
                f"calibration marks must follow each other {direction} from the first one "
                f"(sweeps from the first mark: {[round(s, 2) for s in sweeps]} degrees)")
        values = [m.value for m in self.marks]
        steps = np.diff(values)
        if not (np.all(steps > 0) or np.all(steps < 0)):
            raise ValueError("calibration values must all increase or all decrease along the "
                             "scale")
        self.sweeps = np.array(sweeps, dtype=float)
        self.values = np.array(values, dtype=float)

    def _sweep_from_first(self, angle: float) -> float:
        first = self.marks[0].angle
        delta = angle - first if self.direction == "clockwise" else first - angle
        return delta % 360.0

    @property
    def span_deg(self) -> float:
        return float(self.sweeps[-1])

    def sweep(self, clock_deg: float) -> float:
        """Degrees along the scale from the first mark (negative below it)."""
        s = self._sweep_from_first(clock_deg)
        if s > self.span_deg + (360.0 - self.span_deg) / 2:
            s -= 360.0  # in the dead zone, nearer the first mark: below the scale
        return s

    def value(self, clock_deg: float) -> float:
        s = self.sweep(clock_deg)
        sw, va = self.sweeps, self.values
        if s <= sw[0]:
            i = 0
        elif s >= sw[-1]:
            i = len(sw) - 2
        else:
            i = int(np.searchsorted(sw, s, side="right")) - 1
        slope = (va[i + 1] - va[i]) / (sw[i + 1] - sw[i])
        return float(va[i] + (s - sw[i]) * slope)

    def angle(self, value: float) -> float:
        """Inverse: the clock angle at which the dial shows ``value``."""
        sw, va = self.sweeps, self.values
        order = np.argsort(va)
        v_sorted, s_sorted = va[order], sw[order]
        if value <= v_sorted[0]:
            i = 0
        elif value >= v_sorted[-1]:
            i = len(v_sorted) - 2
        else:
            i = int(np.searchsorted(v_sorted, value, side="right")) - 1
        slope = (s_sorted[i + 1] - s_sorted[i]) / (v_sorted[i + 1] - v_sorted[i])
        s = s_sorted[i] + (value - v_sorted[i]) * slope
        sign = 1.0 if self.direction == "clockwise" else -1.0
        return (self.marks[0].angle + sign * s) % 360.0

    def per_degree(self) -> float:
        """Average value change per degree of needle travel (for error estimates)."""
        return float(abs(self.values[-1] - self.values[0]) / self.span_deg)


# --------------------------------------------------------------------------- dial geometry


@dataclass(frozen=True)
class Dial:
    """A dial in pixels: the centre of its scale and the radius of its tick circle."""

    cx: float
    cy: float
    radius: float

    def shifted(self, dx: float, dy: float) -> Dial:
        return Dial(self.cx + dx, self.cy + dy, self.radius)

    def point_at(self, image_deg: float, fraction: float = 1.0) -> tuple[float, float]:
        a = math.radians(image_deg)
        r = self.radius * fraction
        return self.cx + r * math.cos(a), self.cy + r * math.sin(a)

    def box(self, margin: float = 1.3) -> tuple[int, int, int, int]:
        """``x0, y0, x1, y1`` of a square of ``margin`` radii around the centre (unclipped)."""
        r = self.radius * margin
        return (math.floor(self.cx - r), math.floor(self.cy - r), math.ceil(self.cx + r),
                math.ceil(self.cy + r))


def needle_signal(frame: np.ndarray, polarity: Polarity = "bright",
                  channel: Channel = "neutral") -> np.ndarray:
    """A float32 image in which the needle is bright.

    ``neutral``: a white (or black) needle is bright (or dark) in all three channels, coloured
    print in only one or two, so bright on dark uses the darkest channel and dark on light the
    inverse of the brightest. ``luma``: the grey level (or its inverse). ``red``: the redness
    ``R - max(G, B)`` (polarity is ignored).
    """
    if frame.ndim == 2:
        grey = frame.astype(np.float32)
        return grey if polarity == "bright" else 255.0 - grey
    b, g, r = cv2.split(frame)
    if channel == "red":
        return cv2.subtract(r, cv2.max(g, b)).astype(np.float32)  # saturates at 0
    if channel == "luma":
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    elif polarity == "bright":
        return cv2.min(cv2.min(b, g), r).astype(np.float32)
    else:
        grey = cv2.max(cv2.max(b, g), r).astype(np.float32)
    return grey if polarity == "bright" else 255.0 - grey


def polar(signal: np.ndarray, cx: float, cy: float, max_radius: float,
          radial_steps: int) -> np.ndarray:
    """``(ANGLE_STEPS, radial_steps)`` unwrap: row i is image angle ``i * 360 / ANGLE_STEPS``,
    column j radius ``j * max_radius / radial_steps``."""
    return cv2.warpPolar(signal, (radial_steps, ANGLE_STEPS), (cx, cy), max_radius,
                         cv2.WARP_POLAR_LINEAR | cv2.INTER_LINEAR)


def circular_median_filter(values: np.ndarray, half_width: int) -> np.ndarray:
    """Running median over ``2 * half_width + 1`` neighbours of a circular 1-D array."""
    padded = np.concatenate([values[-half_width:], values, values[:half_width]])
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * half_width + 1)
    return np.median(windows, axis=1)


def circular_smooth(values: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return values
    half = width // 2
    padded = np.concatenate([values[-half:], values, values[:half]])
    return np.convolve(padded, np.ones(width) / width, mode="valid")[:len(values)]


# --------------------------------------------------------------------------- one reading


@dataclass
class Reading:
    """The needle of one gauge on one frame."""

    found: bool
    clock_deg: float | None = None
    """Where the needle line crosses the tick circle, clockwise from 12 o'clock."""
    direction_clock_deg: float | None = None
    """The direction the needle line points in, whatever its pivot."""
    coarse_clock_deg: float | None = None
    """The strongest angle of the ring profile (before the line fit)."""
    value: float | None = None
    confidence: float = 0.0
    separation: float = 0.0
    """1 - second strongest peak / strongest peak of the ring profile."""
    coverage: float = 0.0
    """Share of the radii of the fit ring where the needle was traced."""
    residual_px: float | None = None
    points: int = 0
    line: tuple[float, float, float, float] | None = None
    """``(x, y, dx, dy)`` in frame pixels: a point on the needle line and its outward unit
    direction."""
    tip: tuple[float, float] | None = None
    inner: tuple[float, float] | None = None
    """Where the traced needle starts (its innermost inlier, projected on the line)."""
    shift: tuple[float, float] = (0.0, 0.0)


@dataclass
class ReaderSettings:
    polarity: Polarity = "bright"
    channel: Channel = "neutral"
    ring: tuple[float, float] = (0.35, 0.65)
    """Radii (fractions of the dial radius) where the needle angle is searched."""
    fit: tuple[float, float] = (0.3, 0.88)
    """Radii where the needle line is fitted."""
    background_deg: float = 12.0
    """Half-width of the angular neighbourhood whose median is the background."""
    search_deg: float = 6.0
    """The line fit looks this far either side of the coarse angle."""
    min_contrast: float = 12.0
    """Grey levels above the local background a needle point must reach."""
    separation_good: float = 0.5
    """Confidence = separation / separation_good x coverage / coverage_good x
    residual_good_px / residual, each part capped at 1 (see :meth:`NeedleReader.read`)."""
    coverage_good: float = 0.7
    residual_good_px: float = 2.0


class NeedleReader:
    """Reads one gauge per frame (see the module docstring for the steps)."""

    def __init__(self, dial: Dial, calibration: Calibration | None,
                 settings: ReaderSettings | None = None, pivot: tuple[float, float] | None = None
                 ) -> None:
        self.dial = dial
        self.calibration = calibration
        self.s = settings or ReaderSettings()
        self.pivot = pivot
        """A fixed pivot (frame pixels, before shift): the line is then fitted through it."""
        self.max_radius = dial.radius * max(1.0, self.s.fit[1], self.s.ring[1])
        self.radial_steps = max(16, round(self.max_radius))
        self.step_deg = 360.0 / ANGLE_STEPS

    def _col(self, fraction: float) -> int:
        return int(round(fraction * self.dial.radius / self.max_radius * self.radial_steps))

    def read(self, frame: np.ndarray, shift: tuple[float, float] = (0.0, 0.0)) -> Reading:
        s = self.s
        dial = self.dial.shifted(*shift)
        # only the dial's square is converted (the needle signal of a whole frame costs more
        # than everything else together)
        h, w = frame.shape[:2]
        r = self.max_radius + 2
        x0, y0 = max(0, math.floor(dial.cx - r)), max(0, math.floor(dial.cy - r))
        x1, y1 = min(w, math.ceil(dial.cx + r) + 1), min(h, math.ceil(dial.cy + r) + 1)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return Reading(found=False, shift=shift)
        signal = needle_signal(frame[y0:y1, x0:x1], s.polarity, s.channel)
        image = polar(signal, dial.cx - x0, dial.cy - y0, self.max_radius, self.radial_steps)

        # 2-3. ring profile, background removed along the angle, strongest peak
        a, b = self._col(s.ring[0]), max(self._col(s.ring[0]) + 1, self._col(s.ring[1]))
        profile = image[:, a:b].mean(axis=1)
        half_bg = max(2, round(s.background_deg / self.step_deg))
        contrast = profile - circular_median_filter(profile, half_bg)
        smooth = circular_smooth(contrast, 5)
        k = int(np.argmax(smooth))
        peak = float(smooth[k])
        if peak <= 0:
            return Reading(found=False, shift=shift)
        half_peak = round(30 / self.step_deg)  # the peak's run above half height, +-30 deg
        idx = np.arange(k - half_peak, k + half_peak + 1)
        run = _runs(smooth[idx % ANGLE_STEPS], 0.5 * peak, around=half_peak)
        coarse = (k - half_peak + run[0][0]) * self.step_deg
        far = np.abs(((np.arange(ANGLE_STEPS) - k + ANGLE_STEPS // 2) % ANGLE_STEPS)
                     - ANGLE_STEPS // 2) > round(20 / self.step_deg)
        second = float(max(smooth[far].max(), 0.0))
        separation = 1.0 - second / peak

        # 4. trace the needle across the fit ring. At every radius, the cross-sections that
        # stand out of the local background (within +-background_deg) are candidates; the one
        # nearest the coarse angle (within +-search_deg), then the one nearest that first
        # line - wherever an off-centre pivot puts it - gives one point per radius.
        rows = np.arange(k - half_bg, k + half_bg + 1)
        c0, c1 = self._col(s.fit[0]), max(self._col(s.fit[0]) + 2, self._col(s.fit[1]))
        c1 = min(c1, self.radial_steps)
        window = image[rows % ANGLE_STEPS, c0:c1]
        local = window - np.median(window, axis=0, keepdims=True)
        col_max = local.max(axis=0)
        strong = max(s.min_contrast, 0.35 * float(np.percentile(col_max, 90)))
        radii = (np.arange(c0, c1) + 0.5) * self.max_radius / self.radial_steps
        reading = Reading(found=False, coarse_clock_deg=image_to_clock(coarse),
                          separation=separation, shift=shift)
        candidates = []  # per column: [(x, y, strength, degrees off the coarse angle, width)]
        for j in np.nonzero(col_max >= strong)[0]:
            level = max(s.min_contrast, 0.5 * float(col_max[j]))
            points = []
            for row, strength, length in _runs(local[:, j], level, drop_edges=True):
                ang = (k - half_bg + row) * self.step_deg
                a = math.radians(ang)
                width = length * math.radians(self.step_deg) * radii[j]
                points.append((radii[j] * math.cos(a), radii[j] * math.sin(a), strength,
                               abs(angle_diff(ang, coarse)), width))
            if points:
                candidates.append(points)
        pivot = None
        if self.pivot is not None:
            pivot = np.array([self.pivot[0] + shift[0] - dial.cx,
                              self.pivot[1] + shift[1] - dial.cy])
        a0 = math.radians(coarse)
        origin, direction = np.zeros(2), np.array([math.cos(a0), math.sin(a0)])
        fit = None
        reach = math.inf
        for first in (True, False):
            normal = np.array([-direction[1], direction[0]])
            chosen = []
            for points in candidates:
                usable = [p for p in points if not first or p[3] <= s.search_deg]
                if not usable:
                    continue
                dist = [abs((p[0] - origin[0]) * normal[0] + (p[1] - origin[1]) * normal[1])
                        for p in usable]
                best = min(range(len(dist)), key=dist.__getitem__)
                if dist[best] <= reach:
                    chosen.append(usable[best])
            if not first and chosen:
                # a cross-section much wider than the needle is the needle over print (a
                # numeral, a tick): its centre is pulled sideways
                widest = 1.6 * float(np.median([p[4] for p in chosen])) + 1.0
                chosen = [p for p in chosen if p[4] <= widest]
            if len(chosen) < 5:
                return reading
            pts = np.array([p[:2] for p in chosen])
            w = np.array([p[2] for p in chosen])
            fit = fit_line(pts, w, pivot=pivot)
            if fit is None:
                return reading
            origin, direction = np.array(fit[0]), np.array(fit[1])
            reach = max(3.0, 3.0 * fit[3])  # the second pass keeps to the first line
        (px, py), (dx, dy), inliers, residual = fit
        if dx * math.cos(math.radians(coarse)) + dy * math.sin(math.radians(coarse)) < 0:
            dx, dy = -dx, -dy
        t = circle_crossing((px, py), (dx, dy), dial.radius)
        if t is None:
            return reading
        tip = (px + t * dx, py + t * dy)
        clock = image_to_clock(math.degrees(math.atan2(tip[1], tip[0])))
        along = (pts[inliers] - [px, py]) @ [dx, dy]
        t_in = float(along.min())
        coverage = float(inliers.sum()) / max(1, c1 - c0)
        confidence = (min(1.0, max(0.0, separation) / s.separation_good)
                      * min(1.0, coverage / s.coverage_good)
                      * min(1.0, max(s.residual_good_px, 0.012 * dial.radius) / max(residual,
                                                                                    1e-6)))
        reading.found = True
        reading.clock_deg = clock
        reading.direction_clock_deg = image_to_clock(math.degrees(math.atan2(dy, dx)))
        reading.value = self.calibration.value(clock) if self.calibration else None
        reading.confidence = round(confidence, 4)
        reading.coverage = coverage
        reading.residual_px = residual
        reading.points = int(inliers.sum())
        reading.line = (dial.cx + px, dial.cy + py, dx, dy)
        reading.tip = (dial.cx + tip[0], dial.cy + tip[1])
        reading.inner = (dial.cx + px + t_in * dx, dial.cy + py + t_in * dy)
        return reading


def _runs(values: np.ndarray, level: float, around: int | None = None,
          drop_edges: bool = False) -> list[tuple[float, float, int]]:
    """Runs of ``values`` above ``level``: ``(centroid index, maximum, length)`` of each.

    The centroid weighs each sample by its height above ``level``, so a flat-topped
    cross-section (a wide needle near its pivot) is centred, not placed at its first maximum.
    With ``around``, only the run containing that index is returned (empty if below);
    ``drop_edges`` leaves out runs cut by either end (their centre is unknown).
    """
    above = np.concatenate([[False], values > level, [False]])
    edges = np.flatnonzero(np.diff(above.astype(np.int8)))
    out = []
    n = len(values)
    for i, j in zip(edges[::2], edges[1::2], strict=True):
        if drop_edges and (i == 0 or j == n):
            continue
        if around is not None and not i <= around < j:
            continue
        w = values[i:j] - level
        out.append((float(i + np.dot(np.arange(j - i), w) / max(float(w.sum()), 1e-9)),
                    float(values[i:j].max()), int(j - i)))
    return out


def fit_line(points: np.ndarray, weights: np.ndarray, pivot: np.ndarray | None = None,
             reject_px: float = 2.0):
    """Weighted straight line through ``points`` (N x 2), one round of outlier rejection.

    Returns ``(point, direction, inlier_mask, rms_residual)`` or ``None``. With ``pivot`` the
    line is forced through that point and only its direction is fitted.
    """
    inliers = np.ones(len(points), bool)
    result = None
    for _ in range(2):
        p, w = points[inliers], weights[inliers]
        if len(p) < 3 or w.sum() <= 0:
            return None
        if pivot is None:
            centre = np.average(p, axis=0, weights=w)
        else:
            centre = pivot
        d = p - centre
        cov = (d * w[:, None]).T @ d / w.sum()
        _, vecs = np.linalg.eigh(cov)
        direction = vecs[:, 1]
        normal = np.array([-direction[1], direction[0]])
        resid = np.abs((points - centre) @ normal)
        mad = float(np.median(resid[inliers]))
        result = (centre, direction, inliers.copy(),
                  float(np.sqrt(np.average(resid[inliers] ** 2, weights=weights[inliers]))))
        inliers = resid <= max(reject_px, 3.0 * 1.4826 * mad)
    if result is None or result[2].sum() < 3:
        return None
    centre, direction, inl, rms = result
    return (float(centre[0]), float(centre[1])), (float(direction[0]), float(direction[1])), \
        inl, rms


def circle_crossing(point: tuple[float, float], direction: tuple[float, float],
                    radius: float) -> float | None:
    """Largest ``t`` with ``|point + t * direction| = radius`` (unit direction), or ``None``."""
    px, py = point
    dx, dy = direction
    b = px * dx + py * dy
    c = px * px + py * py - radius * radius
    disc = b * b - c
    if disc < 0:
        return None
    return -b + math.sqrt(disc)


# --------------------------------------------------------------------------- across frames


class ShiftTracker:
    """Camera shift of a region against its first frame, by phase correlation.

    ``box`` is ``x0, y0, x1, y1`` in frame pixels (clipped to the frame); the region is
    compared at ``scale`` of its size, and the shift is returned in frame pixels.
    """

    def __init__(self, box: tuple[int, int, int, int], scale: float = 0.5) -> None:
        self.box = box
        self.scale = scale
        self.reference: np.ndarray | None = None
        self.window: np.ndarray | None = None
        self.response = 1.0

    def _crop(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = self.box
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        crop = frame[y0:y1, x0:x1]
        if crop.ndim == 3:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if self.scale != 1.0:
            crop = cv2.resize(crop, None, fx=self.scale, fy=self.scale,
                              interpolation=cv2.INTER_AREA)
        return crop.astype(np.float64)

    def update(self, frame: np.ndarray) -> tuple[float, float]:
        crop = self._crop(frame)
        if self.reference is None or crop.shape != self.reference.shape:
            self.reference = crop
            self.window = cv2.createHanningWindow((crop.shape[1], crop.shape[0]), cv2.CV_64F)
            return 0.0, 0.0
        (dx, dy), self.response = cv2.phaseCorrelate(self.reference, crop, self.window)
        return dx / self.scale, dy / self.scale


class PivotEstimator:
    """The point nearest (least squares) to all needle lines seen so far.

    Lines are added in dial-relative coordinates (shift removed). The estimate needs lines at
    least ``min_spread_deg`` apart in direction: a needle that does not move does not say
    where it turns.
    """

    def __init__(self, min_spread_deg: float = 20.0) -> None:
        self.a = np.zeros((2, 2))
        self.b = np.zeros(2)
        self.count = 0
        self.min_spread = min_spread_deg
        self._angles: list[float] = []

    def add(self, point: tuple[float, float], direction: tuple[float, float],
            weight: float = 1.0) -> None:
        n = np.array([-direction[1], direction[0]])
        outer = np.outer(n, n) * weight
        self.a += outer
        self.b += outer @ np.asarray(point, float)
        self.count += 1
        self._angles.append(math.degrees(math.atan2(direction[1], direction[0])) % 360)

    def spread_deg(self) -> float:
        if len(self._angles) < 2:
            return 0.0
        angles = np.sort(np.array(self._angles))
        gaps = np.diff(np.concatenate([angles, [angles[0] + 360]]))
        return float(360.0 - gaps.max())

    def estimate(self) -> tuple[float, float] | None:
        if self.count < 3 or self.spread_deg() < self.min_spread:
            return None
        if np.linalg.cond(self.a) > 1e6:
            return None
        x, y = np.linalg.solve(self.a, self.b)
        return float(x), float(y)


# --------------------------------------------------------------------------- alarms


@dataclass
class AlarmEvent:
    gauge: str
    alarm: str
    rule: str
    start_s: float
    raised_s: float
    end_s: float | None = None
    peak: float | None = None
    open: bool = False

    @property
    def duration_s(self) -> float | None:
        return None if self.end_s is None else round(self.end_s - self.start_s, 3)

    def row(self, decimals: int = 1) -> dict:
        return {"gauge": self.gauge, "alarm": self.alarm, "rule": self.rule,
                "start_s": round(self.start_s, 3), "raised_s": round(self.raised_s, 3),
                "end_s": None if self.end_s is None else round(self.end_s, 3),
                "duration_s": self.duration_s,
                "peak": None if self.peak is None else round(self.peak, decimals),
                "open": self.open}


@dataclass
class Alarm:
    """A threshold on a reading, with hysteresis, a hold time and a release time.

    ``above`` (or ``below``) is the level that raises it, once the reading has stayed beyond
    it for ``hold_s``; ``clear`` is the level on the safe side that ends it, once the reading
    has stayed there for ``release_s`` (default: the raise level, no hysteresis). The event is
    dated from when the reading first went beyond the level, and to when it came back.
    Readings of ``None`` (needle not found, or not confident) change nothing.
    """

    gauge: str
    name: str
    above: float | None = None
    below: float | None = None
    clear: float | None = None
    hold_s: float = 0.0
    release_s: float = 0.0
    event: AlarmEvent | None = None
    events: list[AlarmEvent] = field(default_factory=list)
    _beyond_since: float | None = None
    _clear_since: float | None = None
    _pending_peak: float | None = None

    def __post_init__(self) -> None:
        if (self.above is None) == (self.below is None):
            raise ValueError(f"alarm {self.name}: give exactly one of above / below")
        if self.clear is None:
            self.clear = self.above if self.above is not None else self.below
        if self.above is not None and self.clear > self.above:
            raise ValueError(f"alarm {self.name}: clear ({self.clear}) must not be above "
                             f"the raise level ({self.above})")
        if self.below is not None and self.clear < self.below:
            raise ValueError(f"alarm {self.name}: clear ({self.clear}) must not be below "
                             f"the raise level ({self.below})")

    @property
    def rule(self) -> str:
        if self.above is not None:
            return f"> {self.above:g} (clear < {self.clear:g})"
        return f"< {self.below:g} (clear > {self.clear:g})"

    @property
    def active(self) -> bool:
        return self.event is not None

    @property
    def peak(self) -> float | None:
        """The worst reading so far of the alarm that is on, or of the readings beyond the level
        that may still raise it; ``None`` while there are none."""
        return self._pending_peak if self.event is None else self.event.peak

    def _beyond(self, value: float) -> bool:
        return value > self.above if self.above is not None else value < self.below

    def _cleared(self, value: float) -> bool:
        return value < self.clear if self.above is not None else value > self.clear

    def _worse(self, a: float | None, b: float) -> float:
        if a is None:
            return b
        return max(a, b) if self.above is not None else min(a, b)

    def update(self, t: float, value: float | None) -> bool:
        if value is None:
            return self.active
        if self.event is None:
            if not self._beyond(value):
                self._beyond_since = None
                self._pending_peak = None
                return False
            if self._beyond_since is None:
                self._beyond_since = t
            self._pending_peak = self._worse(self._pending_peak, value)
            if t - self._beyond_since >= self.hold_s - 1e-9:
                self.event = AlarmEvent(self.gauge, self.name, self.rule, self._beyond_since,
                                        t, peak=self._pending_peak)
                self._clear_since = None
            return self.active
        if self._cleared(value):
            if self._clear_since is None:
                self._clear_since = t
            if t - self._clear_since >= self.release_s - 1e-9:
                self._close(self._clear_since)
        else:
            self._clear_since = None
            self.event.peak = self._worse(self.event.peak, value)
        return self.active

    def _close(self, t: float, open_: bool = False) -> None:
        if self.event is not None:
            self.event.end_s = max(t, self.event.start_s)
            self.event.open = open_
            self.events.append(self.event)
        self.event = None
        self._beyond_since = None
        self._clear_since = None
        self._pending_peak = None

    def finish(self, t: float) -> list[AlarmEvent]:
        """Close an alarm still raised at the end (``open``) and return all events."""
        if self.event is not None:
            self._close(t, open_=True)
        return list(self.events)


# --------------------------------------------------------------------------- finding dials


def find_dials(image: np.ndarray, min_radius: int | None = None,
               max_radius: int | None = None, sensitivity: float = 40.0,
               count: int = 6) -> list[tuple[float, float, float]]:
    """Circle candidates ``(cx, cy, r)`` in pixels by the Hough transform, strongest first.

    Meant to be run once on a still (best the median of a few frames, so the needle smears
    out). ``sensitivity`` is OpenCV's accumulator threshold (``param2``): lower finds more.
    """
    grey = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    grey = cv2.medianBlur(grey, 5)
    short = min(grey.shape[:2])
    min_radius = min_radius or max(10, short // 12)
    max_radius = max_radius or short // 2
    circles = cv2.HoughCircles(grey, cv2.HOUGH_GRADIENT, dp=1, minDist=max(10, min_radius),
                               param1=100, param2=sensitivity, minRadius=min_radius,
                               maxRadius=max_radius)
    if circles is None:
        return []
    return [tuple(float(v) for v in c) for c in circles[0][:count]]
