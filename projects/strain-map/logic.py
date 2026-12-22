"""Longitudinal length change and publication rules for a fixed material grid."""

from dataclasses import dataclass

import numpy as np

ROWS, COLS = 25, 9
CELLS = (ROWS - 2) * COLS


@dataclass(frozen=True)
class Reading:
    local: np.ndarray
    gauge: float | None
    status: str
    valid: int
    spans: int


def initial_grid(image):
    h, w = image.shape
    if min(h, w) < 80:
        raise ValueError("Use a larger view of one speckled sample.")
    profile = np.mean(image[h // 3 : 2 * h // 3], axis=0)
    x = np.flatnonzero(profile > (profile.max() + np.percentile(profile, 10)) / 2)
    if not x.size or not 0.15 * w < x[-1] - x[0] < 0.9 * w:
        raise ValueError("Expected bright specimen edges against a dark background.")
    centre, width = (x[-1] + x[0]) / 2, x[-1] - x[0]
    xs = centre + np.linspace(-0.38, 0.38, COLS) * width
    ys = h / 2 + np.linspace(-1.2, 1.2, ROWS) * min(width, 0.22 * h)
    return np.float32(np.stack(np.meshgrid(xs, ys), axis=-1)).reshape(-1, 2)


def patch_scales(reference, tracked, alive):
    """Estimate width and length ratios from surviving pairs in the previous grid."""
    a, b = [p.reshape(ROWS, COLS, 2) for p in (reference, tracked)]
    keep = alive.reshape(ROWS, COLS) & np.isfinite(b).all(axis=-1)

    def scale(start, end, axis):
        use = keep[start] & keep[end]
        if use.sum() < 5:
            return 1.0
        original = a[end][use, axis] - a[start][use, axis]
        current = b[end][use, axis] - b[start][use, axis]
        ratio = np.median(current / original)
        return ratio if 0.5 < ratio < 1.5 else 1.0

    # Sample whole widths and overlapping quarter lengths. Long baselines
    # reduce the effect of subpixel noise on the small reference patches.
    step = (ROWS - 1) // 4
    return scale(np.s_[:, 0], np.s_[:, -1], 0), scale(np.s_[:-step], np.s_[step:], 1)


def measure(reference, tracked, good, dark_gap):
    """Measure each two-row interval and the nine full column spans independently."""
    a, b = [p.reshape(ROWS, COLS, 2) for p in (reference, tracked)]
    keep = good.reshape(ROWS, COLS) & np.isfinite(b).all(axis=-1)
    initial = np.linalg.norm(a[2:] - a[:-2], axis=2)
    length = np.linalg.norm(b[2:] - b[:-2], axis=2)
    local = (length / initial - 1) * 100
    valid = keep[:-2] & keep[1:-1] & keep[2:] & (local > -5) & (local < 35)
    n = int(valid.sum())
    both = keep[0] & keep[-1]
    spans = int(both.sum())
    gauge = None
    if dark_gap:
        status = "dark_gap"
    elif n < 0.8 * CELLS:
        status = "sparse_grid"
    elif spans < 5:
        status = "few_spans"
    else:
        old = np.linalg.norm(a[-1] - a[0], axis=1)
        new = np.linalg.norm(b[-1] - b[0], axis=1)
        gauge = float(np.median((new[both] / old[both] - 1) * 100))
        status = "measured"
    return Reading(np.where(valid, local, np.nan), gauge, status, n, spans)
