"""Known single-step and cyclic deformations, plus full sample comparisons."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd
from logic import CELLS
from pipeline import DIGEST
from texture import Tracker, vertical

from core.paths import ASSETS_DIR
from core.review import matches_sample
from core.video import read_frame


def controls(frame, device):
    h, w = frame.shape
    for name, scale, x, y in [("identity", 1, 0, 0), ("shift", 1, 4, 3), ("stretch", 1.01, 0, 0)]:
        affine = np.float32([[1, 0, x], [0, scale, y + (1 - scale) * h / 2]])
        warped = cv.warpAffine(frame, affine, (w, h))
        result = Tracker(frame, device).update(warped)
        if result.gauge is None:
            raise ValueError(f"{name} unexpectedly withheld")
        expected = (scale - 1) * 100
        print(
            f"{name:8} target {expected:g}%  median {result.gauge:.6f}%  "
            f"{result.valid} cells  local MAE {np.nanmean(abs(result.local - expected)):.6f} pp"
        )


def cycle(frame, device, adapt_patches):
    """Simulate a stretch to 20% with 6% narrowing and a return to the original image."""
    h, w = frame.shape
    tracker = Tracker(frame, device, adapt_patches=adapt_patches)
    errors, local = [], []
    for step in [*range(1, 51), *range(49, -1, -1)]:
        # Warp the source once per target to avoid repeated interpolation blur.
        affine = np.float32(
            [[1 - step * 0.0012, 0, w * step * 0.0006], [0, 1 + step * 0.004, -h * step * 0.002]]
        )
        result = tracker.update(cv.warpAffine(frame, affine, (w, h)))
        target = step * 0.4
        errors.append(result.gauge - target if result.gauge is not None else np.nan)
        local.extend((result.local - target).ravel())
    gauge = np.array(errors)
    print(
        f"Cycle adapt_patches={adapt_patches}: {np.isfinite(gauge).sum()}/100 readings, "
        f"{np.isfinite(local).sum()}/{100 * CELLS} cells, "
        f"loading gauge MAE {np.nanmean(abs(gauge[:50])):.6f} pp, "
        f"full gauge MAE {np.nanmean(abs(gauge)):.6f} pp, "
        f"max {np.nanmax(abs(gauge)):.6f} pp, "
        f"local MAE {np.nanmean(np.abs(local)):.6f} pp, "
        f"return to zero {gauge[-1]:+.6f} pp"
    )


def read_run(folder):
    metadata = json.loads((folder / "sample_summary.json").read_text(encoding="utf8"))
    if not metadata["sample"] or metadata["frames_processed"] != 519:
        raise ValueError(f"Expected a full run of the bundled video at {folder}")
    rows = pd.read_csv(folder / "sample_summary.csv", index_col="frame")
    cells = pd.read_csv(folder / "sample_cells.csv", index_col=["frame", "axial", "transverse"])
    if len(rows) != 519 or len(cells) != 518 * CELLS or not cells.index.is_unique:
        raise ValueError("Incomplete or duplicate sample data")
    return rows, cells.local_percent


def compare(left, right):
    a, x = read_run(left)
    b, y = read_run(right)
    if not a.index.equals(b.index) or not x.index.equals(y.index):
        raise ValueError("Mismatched frame or cell indices")
    gauge = (a.gauge_percent - b.gauge_percent).abs()
    delta = (x - y).abs()
    print(
        f"Status changes {(a.status != b.status).sum()}, "
        f"{gauge.count()} shared readings, max difference {gauge.max():.8f} pp at {gauge.idxmax()}"
    )
    print(
        f"Changed cell masks {(x.isna() ^ y.isna()).sum()}, {delta.count()} shared cells, "
        f"max difference {delta.max():.6f} pp at {delta.idxmax()}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("LEFT", "RIGHT"))
    options = parser.parse_args()
    video = ASSETS_DIR / "strain-map/sample.mp4"
    if not matches_sample(video, DIGEST):
        parser.error("Restore the bundled clip to run its controls.")
    frame = vertical(read_frame(video))
    controls(frame, options.device)
    for adaptive in (False, True):
        cycle(frame, options.device, adaptive)
    if options.compare:
        compare(*options.compare)


if __name__ == "__main__":
    main()
