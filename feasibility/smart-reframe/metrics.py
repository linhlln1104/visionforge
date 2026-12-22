"""Scoring maths. The only module that reads reference crops."""

from __future__ import annotations

import zipfile
from itertools import combinations
from pathlib import Path

import numpy as np


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of boxes x1, y1, x2, y2 (last axis), counting pixels as `retargetvid_eval.py` does."""
    wide = np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]) + 1
    high = np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]) + 1
    inter = np.clip(wide, 0, None) * np.clip(high, 0, None)
    area_a = (a[..., 2] - a[..., 0] + 1) * (a[..., 3] - a[..., 1] + 1)
    area_b = (b[..., 2] - b[..., 0] + 1) * (b[..., 3] - b[..., 1] + 1)
    return inter / (area_a + area_b - inter)


def parse_crops(text: str) -> np.ndarray:
    """One `x1,y1,x2,y2` line per frame; negative values become 0, as in the official scorer."""
    rows = [[int(v) for v in line.split(",")] for line in text.split()]
    return np.array(rows).clip(0, None)


def load_references(folder: Path, clip: int, ratio: str = "1-3") -> np.ndarray:
    """(6 annotators, frames, 4) reference crops of one clip."""
    crops = []
    for person in range(1, 7):
        with zipfile.ZipFile(folder / f"annotator_{person}.zip") as archive:
            name = f"annotator_{person}/{clip:03d}_{ratio}.txt"
            crops.append(parse_crops(archive.read(name).decode()))
    return np.stack(crops)


def fit_length(boxes: np.ndarray, frames: int) -> np.ndarray:
    """Cut or repeat the last row so there is one box per reference frame."""
    if len(boxes) >= frames:
        return boxes[:frames]
    return np.concatenate([boxes, np.repeat(boxes[-1:], frames - len(boxes), axis=0)])


def against_people(boxes: np.ndarray, references: np.ndarray) -> np.ndarray:
    """(frames,) IoU averaged over the annotators."""
    return iou(fit_length(boxes, references.shape[1])[None], references).mean(axis=0)


def people_agreement(references: np.ndarray) -> float:
    """Mean IoU over the 15 annotator pairs of one clip."""
    return float(
        np.mean([iou(references[a], references[b]).mean() for a, b in combinations(range(6), 2)])
    )


def holds(crops: np.ndarray, x1: np.ndarray, x2: np.ndarray, tolerance: float) -> np.ndarray:
    """True where a crop contains the box from x1 to x2 horizontally."""
    return (x1 >= crops[..., 0] - tolerance) & (x2 <= crops[..., 2] + tolerance)


def jitter(path: np.ndarray, starts: list[int]) -> tuple[float, float, float]:
    """Mean speed, 95th percentile speed and mean acceleration, in % of width per frame.

    Differences never cross a shot cut.
    """
    speeds, accelerations = [], []
    for a, b in zip(starts, [*starts[1:], len(path)], strict=True):
        speeds.append(np.abs(np.diff(path[a:b])))
        accelerations.append(np.abs(np.diff(path[a:b], n=2)))
    speed = 100 * np.concatenate(speeds)
    acceleration = 100 * np.concatenate(accelerations)
    if not len(speed):
        return 0.0, 0.0, 0.0
    mean_acceleration = float(acceleration.mean()) if len(acceleration) else 0.0
    return float(speed.mean()), float(np.percentile(speed, 95)), mean_acceleration


def bootstrap_interval(differences: np.ndarray, samples: int = 10_000, seed: int = 0):
    """95 % percentile interval of the mean, resampling clips."""
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(differences), (samples, len(differences)))
    low, high = np.percentile(differences[picks].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)
