"""Where on the floor a shot was taken from: the shooter's feet, from the picture to metres.

At least four points of the floor with known places (corners of any painted court) give the
homography of the floor. It holds for the floor only, so the feet must stand on it: a shooter
jumps, and seen from a low camera half a metre of height looks like several metres of distance.
:func:`standing` therefore takes the height of the feet from where they were lowest in the
moment before the release.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from pydantic import Field, model_validator

from core.config import Point2, StrictModel, Units, scale_points


class CourtPoint(StrictModel):
    """A point of the floor: where it is in the picture and where on the plan."""

    image: Point2
    """May lie outside the picture (where two lines would meet)."""
    floor: Point2
    """Metres."""


class CourtConfig(StrictModel):
    points: list[CourtPoint] = Field(min_length=4)
    units: Units = "pixel"
    hoop: Point2
    """The point of the floor under the middle of the rim, in metres."""
    area: tuple[float, float, float, float]
    """``x0, y0, x1, y1`` of the floor in use, in metres; nobody shoots from outside it."""
    lines: list[list[Point2]] = Field(default_factory=list)
    """Painted lines to draw on the plan, each a list of points in metres."""
    bands: list[float] = Field(default_factory=lambda: [2.5, 5.5], min_length=1)
    """Distances from the hoop (metres) between which the page counts separately."""

    @model_validator(mode="after")
    def _validate(self) -> CourtConfig:
        x0, y0, x1, y1 = self.area
        if x0 >= x1 or y0 >= y1:
            raise ValueError("court.area must be x0, y0, x1, y1 with x0 < x1 and y0 < y1")
        if any(b <= a for a, b in zip([0.0, *self.bands], self.bands, strict=False)):
            raise ValueError("court.bands must be positive and grow")
        return self


class Court:
    """Turns points of the picture into places on the floor."""

    def __init__(self, config: CourtConfig, width: int, height: int) -> None:
        self.config = config
        self.size = width, height
        image = scale_points([p.image for p in config.points], config.units, width, height)
        floor = np.array([p.floor for p in config.points], dtype=np.float64)
        matrix, _ = cv2.findHomography(np.asarray(image, dtype=np.float64), floor)
        if matrix is None:
            raise ValueError("court.points: no floor fits them (are three on one line?)")
        self.matrix = matrix

    def place(self, x: float, y: float) -> tuple[float, float] | None:
        """Metres on the floor, or None outside ``area``."""
        a, b, w = self.matrix @ np.array([x, y, 1.0])
        if abs(w) < 1e-9:
            return None
        u, v = float(a / w), float(b / w)
        x0, y0, x1, y1 = self.config.area
        return (u, v) if x0 <= u <= x1 and y0 <= v <= y1 else None

    def distance(self, place: tuple[float, float]) -> float:
        """Metres from the hoop."""
        return float(np.hypot(place[0] - self.config.hoop[0], place[1] - self.config.hoop[1]))


def standing(boxes: Sequence[Sequence[float]], width: int, height: int,
             ) -> tuple[float, float] | None:
    """The feet of one person, from their ``boxes`` in the moment before the release, the last
    one at the release: below the middle of the last box, at the lowest edge of all of them,
    when they still stood on the floor. None when the picture cuts the person off."""
    if not len(boxes):
        return None
    x0, _, x1, _ = boxes[-1]
    y = float(max(box[3] for box in boxes))
    if x0 <= 2 or x1 >= width - 2 or y >= height - 2:
        return None
    return float(x0 + x1) / 2, y
