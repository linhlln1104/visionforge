"""Find where a specimen stretches in bands: places that grow at once while the rest waits.

Works on the extension along the strip, one value per place (the median across the width). A place
belongs to a band while it grows by ``growth`` percentage points within ``frames`` frames. Places
and frames that touch are one band.
"""

from __future__ import annotations

import cv2 as cv
import numpy as np
from pydantic import Field

from core.config import StrictModel


class BandRules(StrictModel):
    """When a stretching part of the strip counts as a band."""

    frames: int = Field(5, ge=2)
    """The growth is taken over this many frames."""
    growth: float = Field(0.7, gt=0)
    """Percentage points a place must grow within ``frames``."""
    places: int = Field(4, ge=1)
    """A band crosses at least this many of the 23 places along the strip."""


def along(local: np.ndarray) -> np.ndarray:
    """Median extension across the width, ``(frames, places)``. A place needs more than half of
    its cells, else it is NaN."""
    result = np.full(local.shape[:2], np.nan)
    enough = np.isfinite(local).sum(axis=2) * 2 > local.shape[2]
    result[enough] = np.nanmedian(local[enough], axis=1)
    return result


def growing(extension: np.ndarray, frames: int) -> np.ndarray:
    """Growth of every place over ``frames`` frames, noted at the middle of them."""
    result = np.full(extension.shape, np.nan)
    if len(extension) > frames:
        middle = (frames + 1) // 2
        result[middle:middle + len(extension) - frames] = extension[frames:] - extension[:-frames]
    return result


def find_bands(local: np.ndarray, rules: BandRules) -> list[dict]:
    """Bands in order of their start. ``local`` is ``(frames, places, cells across)`` in percent.

    ``path`` holds, for every place it crosses, the frame at which the place grew fastest on
    average; ``way`` is ``right`` or ``left`` when the band moves, else ``stays``.
    """
    extension = along(local)
    speed = growing(extension, rules.frames)
    mask = (np.nan_to_num(speed, nan=0.0) >= rules.growth).astype(np.uint8)
    count, labels, stats, _ = cv.connectedComponentsWithStats(mask, connectivity=8)
    measured = np.flatnonzero(np.isfinite(extension).any(axis=1))
    last = int(measured[-1]) if measured.size else 0
    bands = []
    for label in range(1, count):
        first_place, start, places, length = (int(v) for v in stats[label, :4])
        if places < rules.places:
            continue
        inside = labels == label
        path, grew = [], []
        for place in range(first_place, first_place + places):
            when = np.flatnonzero(inside[:, place])
            path.append([round(float(np.average(when, weights=speed[when, place])), 1), place])
            before = extension[max(0, when[0] - rules.frames), place]
            after = extension[max(0, when[0] - rules.frames):when[-1] + rules.frames + 1, place]
            grew.append(np.nanmax(after) - before)
        end = start + length - 1
        bands.append({
            "start": start, "end": end, "places": [first_place, first_place + places - 1],
            "path": path, "way": direction(path), "grew": round(float(np.nanmedian(grew)), 3),
            "fastest": round(float(speed[inside].max()), 3),
            "open": bool(end + (rules.frames + 1) // 2 >= last),
        })
    return sorted(bands, key=lambda band: (band["start"], band["places"]))


def direction(path: list[list[float]]) -> str:
    """Whether the band runs to the right or left of the strip, or stays where it is."""
    when, place = np.array(path, dtype=float).T
    if len(path) < 3 or np.ptp(when) < 2:
        return "stays"
    agreement = np.corrcoef(when, place)[0, 1]
    return "stays" if abs(agreement) < 0.75 else "right" if agreement > 0 else "left"
