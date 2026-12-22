"""Horizontal oscillation of one bright feature. All times are presentation timestamps.

The estimator works on a scalar position per frame. Its frequency and amplitude are
independent of the gain and of any resampling done for the output video.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lombscargle

Box = tuple[int, int, int, int]
STEP_HZ = 0.001
MIN_CONFIRMED_PX = 0.013  # Recomputed with benchmark.py --split calibration.


def order_box(points: Box, width: int, height: int) -> Box:
    """Return two inclusive pixel corners, even if picked in reverse order."""
    x0, y0, x1, y1 = points
    left, right = sorted((x0, x1))
    top, bottom = sorted((y0, y1))
    if not (0 <= left <= right < width and 0 <= top <= bottom < height):
        raise ValueError("Both corners must lie within the frame.")
    if right - left < 4 or bottom - top < 1:
        raise ValueError("Select at least 5 columns and 2 rows, including dark margins.")
    return left, top, right, bottom


def position(patch: np.ndarray) -> float | None:
    """Horizontal centre of positive contrast relative to each row's median."""
    mass = np.maximum(0, patch - np.median(patch, axis=1, keepdims=True))
    columns = mass.sum(axis=0)
    total = columns.sum()
    if not total:
        return None
    return float(columns @ np.arange(len(columns)) / total)


@dataclass
class Fit:
    """The original trace, dominant oscillation and evidence for accepting or rejecting it."""

    time: np.ndarray
    x: np.ndarray
    frequency: np.ndarray
    power: np.ndarray
    wave: np.ndarray
    reason: str | None
    hz: float | None = None
    peak_px: float | None = None
    gain: float = 1.0
    split_check: bool = False

    @property
    def span(self) -> float:
        return float(self.time[-1] - self.time[0])

    @property
    def rate(self) -> float:
        return (len(self.time) - 1) / self.span if self.span else 0.0

    def row(self) -> dict:
        return {
            "status": self.reason or "measured",
            "frequency_hz": self.hz,
            "peak_px": None if self.peak_px is None else round(self.peak_px, 5),
            "max_power": round(float(self.power.max()), 5) if self.power.size else None,
            "applied_gain": round(self.gain, 4),
            "small_signal_confirmed": self.split_check,
        }

    def sampling_warning(self, high: float) -> str:
        """A reminder of ambiguity, never an attempt to label a peak as an alias."""
        if not self.rate:
            return "Aliasing cannot be assessed from a single frame."
        limit = self.rate / 2
        clipped = (" The search excludes frequencies at or above this value."
                   if high >= limit else "")
        return (f"Aliasing: mean sampling rate {self.rate:.2f} fps, half-rate {limit:.2f} Hz."
                f"{clipped} Even a strong peak may be faster motion sampled too slowly. "
                "One recording cannot rule this out. Check with a higher capture rate.")


def spectrum(t: np.ndarray, y: np.ndarray, freq: np.ndarray) -> np.ndarray:
    """Bound the time-by-frequency workspace used by vectorised versions of SciPy."""
    size = max(1, 500_000 // len(t))
    return np.concatenate([
        lombscargle(t, y, 2 * np.pi * freq[i:i + size], normalize=True)
        for i in range(0, len(freq), size)
    ])


def coherent_halves(t: np.ndarray, y: np.ndarray, basis: np.ndarray, hz: float) -> bool:
    """Verify one weak candidate in both time halves, using a shared phase origin.

    Fit a local offset and slope to avoid giving drift credit for a periodic component.
    Check concentration, amplitude and phase separately, including on irregular samples.
    """
    if len(t) < 96 or hz * (t[-1] - t[0]) < 5:
        return False
    first = t < (t[0] + t[-1]) / 2
    amplitudes = []
    for select in (first, ~first):
        ts = t[select]
        if len(ts) < 32 or hz * (ts[-1] - ts[0]) < 2:
            return False
        line = np.column_stack([np.ones(len(ts)), ts - ts.mean()])
        design = np.column_stack([line, basis[select]])
        ys = y[select]
        coeff, _, rank, _ = np.linalg.lstsq(design, ys, rcond=None)
        if rank < 4:
            return False
        noise = np.linalg.norm(ys - design @ coeff)
        baseline = np.linalg.norm(ys - line @ np.linalg.lstsq(line, ys, rcond=None)[0])
        if baseline < 1e-9 or 1 - (noise / baseline)**2 < 0.075:
            return False
        amplitudes.append(coeff[-2:])
    a, b = amplitudes
    small, large = sorted((np.linalg.norm(a), np.linalg.norm(b)))
    return bool(small >= 0.5 * large and a @ b >= np.cos(np.pi / 6) * small * large)


def measure(times, positions, width: int, low: float, high: float, gain: float,
            *, small_floor_px: float = MIN_CONFIRMED_PX) -> Fit:
    """Fit one sinusoid. A rejected measurement always leaves the crop unchanged."""
    t = np.asarray(times, dtype=float)
    x = np.asarray(positions, dtype=float)
    if not len(t) or t.shape != x.shape:
        raise ValueError("Expected one position for each time.")
    if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("Increasing presentation timestamps required.")
    if not (0 < low < high and gain >= 1):
        raise ValueError("Check frequency range and gain.")
    freq = np.empty(0)
    power = np.empty(0)

    def reject(reason: str) -> Fit:
        return Fit(t, x, freq, power, np.zeros_like(x), reason)

    if len(t) < 12:
        return reject("too few frames")
    if not np.all(np.isfinite(x)):
        return reject("lost contrast")
    tc = t - t.mean()
    y = x - np.polyval(np.polyfit(tc, x, 1), tc)
    rms = np.std(y)
    small_signal = bool(rms < 0.04)
    if rms < 0.005:
        return reject("motion too small")
    # Never claim to resolve a frequency at or beyond half the mean sampling rate.
    rate = (len(t) - 1) / (t[-1] - t[0])
    freq = np.arange(np.ceil(low / STEP_HZ), np.floor(high / STEP_HZ) + 1) * STEP_HZ
    freq = freq[freq < rate / 2]
    if not freq.size:
        return reject("sampling too slow")
    power = spectrum(tc, y, freq)
    peak = np.argmax(power)
    hz = round(float(freq[peak]), 3)
    if not np.isfinite(power).all() or power[peak] < (0.10 if small_signal else 0.30):
        return reject("weak spectral peak")
    if hz * (t[-1] - t[0]) < 3:
        return reject("fewer than 3 cycles")
    phi = 2 * np.pi * tc * hz
    basis = np.column_stack([np.sin(phi), np.cos(phi)])
    if small_signal and not coherent_halves(tc, y, basis, hz):
        return reject("small signal unconfirmed")
    coeff = np.linalg.lstsq(basis, y, rcond=None)[0]
    amplitude = float(np.linalg.norm(coeff))
    if small_signal and amplitude < small_floor_px:
        return reject("below control floor")
    wave = basis @ coeff
    # Keep the measured centroid in the frame even at extreme requested gain.
    room = np.where(wave > 0, width - 1 - x, x)
    cap = 1 + float((room / np.maximum(1e-12, np.abs(wave))).min())
    return Fit(t, x, freq, power, wave, None, hz, amplitude, min(gain, cap), small_signal)


def display_counts(times: np.ndarray) -> np.ndarray:
    """Map the original N samples onto N evenly spaced times by nearest presentation time."""
    grid = np.linspace(times[0], times[-1], len(times))
    cuts = (times[:-1] + times[1:]) * 0.5
    return np.bincount(np.searchsorted(cuts, grid), minlength=len(times))
