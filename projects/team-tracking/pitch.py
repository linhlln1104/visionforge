"""Places on a soccer pitch in metres, from the crossings of its painted lines in the picture.

The camera stands still, so the pitch is measured once: every :data:`MARKS` entry the user can see
gets its pixel in the config. :class:`Pitch` finds the camera that explains them and turns the feet
of a player into metres. Two kinds of picture:

* ``flat`` - an ordinary lens: straight lines stay straight, a homography is enough (4 marks);
* ``panorama`` - a wide picture stitched from several cameras: the touch line is a curve. Columns
  are angles around the camera and rows are angles up and down; the place, direction and scale of
  the camera are fitted to the marks (8 marks).

``x`` runs along the pitch from the left goal line, ``y`` across it from the touch line nearest to
the camera. How well the marks fit is measured in metres (:attr:`Pitch.errors`): one that was
clicked wrongly stands out there.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import cv2
import numpy as np
from pydantic import Field, model_validator

from core.config import Point2, StrictModel, Units, scale_points

BOX_DEPTH, BOX_HALF = 16.5, 20.16
GOAL_AREA_DEPTH, GOAL_AREA_HALF = 5.5, 9.16
CIRCLE, SPOT, GOAL_HALF = 9.15, 11.0, 3.66


def marks(length: float, width: float) -> dict[str, tuple[float, float]]:
    """Every crossing of painted lines that can be named in the config, in metres.

    ``left`` and ``right`` are the goal lines as seen from the camera, ``near`` and ``far`` the
    sides. ``box`` is the penalty area, ``area`` the small goal area; ``-line`` is where it meets
    the goal line, ``-corner`` its corner on the pitch.
    """
    middle = width / 2
    found = {"half-near": (length / 2, 0.0), "half-far": (length / 2, width),
             "circle-near": (length / 2, middle - CIRCLE),
             "circle-far": (length / 2, middle + CIRCLE),
             "centre": (length / 2, middle)}
    for side, goal, inward in (("left", 0.0, 1), ("right", length, -1)):
        found[f"{side}-spot"] = (goal + inward * SPOT, middle)
        for edge, y, across in (("near", 0.0, -1), ("far", width, 1)):
            found[f"{side}-corner-{edge}"] = (goal, y)
            for name, depth, half in (("box", BOX_DEPTH, BOX_HALF),
                                      ("area", GOAL_AREA_DEPTH, GOAL_AREA_HALF)):
                found[f"{side}-{name}-{edge}-line"] = (goal, middle + across * half)
                found[f"{side}-{name}-{edge}-corner"] = (goal + inward * depth,
                                                         middle + across * half)
    return found


MARKS = tuple(marks(105, 68))


class PitchConfig(StrictModel):
    """Turns places in the picture into metres; needs a camera that does not move."""

    length: float = Field(105.0, ge=20, le=130)
    width: float = Field(68.0, ge=15, le=100)
    lens: Literal["flat", "panorama"] = "flat"
    marks: dict[str, Point2]
    """Where the crossings of the lines are in the picture; names as in :func:`marks`."""
    units: Units = "pixel"
    margin: float = Field(1.5, ge=0, le=10)
    """People further than this (metres) outside the lines are left out: the bench, spectators."""

    @model_validator(mode="after")
    def _known(self) -> PitchConfig:
        unknown = sorted(set(self.marks) - set(MARKS))
        if unknown:
            raise ValueError(f"pitch.marks: unknown {unknown}; the names are {sorted(MARKS)}")
        need = 4 if self.lens == "flat" else 8
        if len(self.marks) < need:
            raise ValueError(f"pitch.marks: a {self.lens} picture needs at least {need} marks, "
                             f"got {len(self.marks)}")
        return self


class Pitch:
    """The pitch of one recording, measured from its marks."""

    def __init__(self, config: PitchConfig, width: int, height: int) -> None:
        self.config = config
        known = marks(config.length, config.width)
        self.names = list(config.marks)
        self._image = np.asarray(scale_points([config.marks[n] for n in self.names],
                                              config.units, width, height), dtype=np.float64)
        self._floor = np.array([known[n] for n in self.names], dtype=np.float64)
        lens = _Flat if config.lens == "flat" else _Panorama
        self.lens = lens(self._image, self._floor, width, height)
        placed = self.lens.place(self._image)
        self.errors: dict[str, float] = {
            name: round(float(np.hypot(*(p - q))), 2)
            for name, p, q in zip(self.names, placed, self._floor, strict=True)}
        """Metres between where a mark is and where the fitted camera puts it."""
        if not np.isfinite(placed).all() or np.median(list(self.errors.values())) > 3:
            raise ValueError("pitch.marks: no camera explains these marks; check the names, and "
                             "that near is the side of the camera. Errors in metres: "
                             f"{self.errors}")

    def place(self, points: np.ndarray) -> np.ndarray:
        """``(N, 2)`` pixels of the ground to metres; NaN above the horizon."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        return self.lens.place(points)

    def pixel(self, floor: np.ndarray) -> np.ndarray:
        """``(N, 2)`` metres to pixels."""
        return self.lens.pixel(np.asarray(floor, dtype=np.float64).reshape(-1, 2))

    def spread(self, points: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        """``(N, 2, 2)`` covariance in square metres of places read from ``points`` that may be
        ``sigma`` ``(N, 2)`` pixels wrong across and down. At the far side a pixel up or down is
        half a metre and one across a few centimetres."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        turn = np.stack([self.place(points + step) - self.place(points - step)
                         for step in ((0.5, 0), (0, 0.5))], axis=2)
        return np.einsum("nij,nj,nkj->nik", turn, np.asarray(sigma, dtype=float) ** 2, turn)

    def grain(self, points: np.ndarray) -> np.ndarray:
        """Metres on the ground that one pixel up or down stands for: how exact a place can be."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        step = self.place(points + (0, 0.5)) - self.place(points - (0, 0.5))
        return np.hypot(*step.T)

    def on(self, floor: np.ndarray) -> np.ndarray:
        """Which places are on the pitch, ``margin`` included."""
        x, y = np.asarray(floor, dtype=np.float64).reshape(-1, 2).T
        m = self.config.margin
        with np.errstate(invalid="ignore"):
            return ((x >= -m) & (x <= self.config.length + m)
                    & (y >= -m) & (y <= self.config.width + m))


class _Flat:
    def __init__(self, image: np.ndarray, floor: np.ndarray, width: int, height: int) -> None:
        self.matrix, _ = cv2.findHomography(image, floor)
        if self.matrix is None or abs(np.linalg.det(self.matrix)) < 1e-15:
            raise ValueError("pitch.marks: no floor fits them (are three on one line?)")
        self.sign = np.sign(np.median((np.c_[image, np.ones(len(image))] @ self.matrix.T)[:, 2]))

    def place(self, points: np.ndarray) -> np.ndarray:
        x, y, w = (np.c_[points, np.ones(len(points))] @ self.matrix.T).T
        seen = w * self.sign > 1e-9
        w = np.where(seen, w, np.nan)
        return np.c_[x / w, y / w]

    def pixel(self, floor: np.ndarray) -> np.ndarray:
        x, y, w = (np.c_[floor, np.ones(len(floor))] @ np.linalg.inv(self.matrix).T).T
        return np.c_[x / w, y / w]


class _Panorama:
    """Parameters: scale of a column and of a row (pixels per radian), the pixel straight ahead,
    the place of the camera (metres), its three angles, and how unevenly the columns are spread."""

    SCALES = np.array([100, 100, 50, 50, 3, 3, 2, 0.1, 0.1, 0.05, 0.05])

    def __init__(self, image: np.ndarray, floor: np.ndarray, width: int, height: int) -> None:
        from scipy.optimize import least_squares

        length, across = floor[:, 0].max(), floor[:, 1].max()
        best = None
        for high in (6.0, 14.0):
            for back in (0.15, 0.4):
                angle = 2 * np.arctan2(length / 2, back * across + 5)  # the pitch fills the width
                scale = width / angle
                start = np.array([scale, scale, width / 2, height * 0.4, length / 2,
                                  -back * across, high, 0, 0.1, 0, 0])
                fit = least_squares(lambda p: (self._project(p, floor) - image).ravel(), start,
                                    x_scale=self.SCALES, loss="soft_l1", f_scale=3,
                                    max_nfev=400)
                if best is None or fit.cost < best.cost:
                    best = fit
        self.params = best.x

    @staticmethod
    def _turn(params: Sequence[float]) -> np.ndarray:
        """Rows: right, down and ahead of the camera, in pitch coordinates (x, y, up)."""
        yaw, pitch, roll = params[7:10]
        c, s = np.cos(yaw), np.sin(yaw)
        level = np.array([[c, -s, 0], [0, 0, -1], [s, c, 0]])
        c, s = np.cos(pitch), np.sin(pitch)
        nod = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        c, s = np.cos(roll), np.sin(roll)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ nod @ level

    @classmethod
    def _project(cls, params: np.ndarray, floor: np.ndarray) -> np.ndarray:
        fu, fv, u0, v0, cx, cy, cz = params[:7]
        rays = np.c_[floor, np.zeros(len(floor))] - (cx, cy, cz)
        x, y, z = (rays @ cls._turn(params).T).T
        side = np.arctan2(x, z)
        return np.c_[u0 + fu * (side + params[10] * side ** 3),
                     v0 + fv * np.arctan2(y, np.hypot(x, z))]

    def pixel(self, floor: np.ndarray) -> np.ndarray:
        return self._project(self.params, floor)

    def place(self, points: np.ndarray) -> np.ndarray:
        fu, fv, u0, v0, cx, cy, cz = self.params[:7]
        wanted = (points[:, 0] - u0) / fu
        side = wanted.copy()
        for _ in range(12):  # undo the uneven columns
            side -= (side + self.params[10] * side ** 3 - wanted) / (1 + 3 * self.params[10]
                                                                     * side ** 2)
        rays = np.c_[np.sin(side), np.tan((points[:, 1] - v0) / fv), np.cos(side)]
        rays = rays @ self._turn(self.params)
        down = np.where(rays[:, 2] < -1e-6, -rays[:, 2], np.nan)
        return np.c_[cx + rays[:, 0] / down * cz, cy + rays[:, 1] / down * cz]


def lines(length: float, width: float) -> list[list[tuple[float, float]]]:
    """The painted lines of the pitch as polylines in metres, for plans."""
    middle = width / 2
    drawn = [[(0, 0), (length, 0), (length, width), (0, width), (0, 0)],
             [(length / 2, 0), (length / 2, width)],
             _arc(length / 2, middle, CIRCLE, 0, 2 * np.pi)]
    reach = float(np.arccos((BOX_DEPTH - SPOT) / CIRCLE))
    for goal, inward in ((0.0, 1), (length, -1)):
        for depth, half in ((BOX_DEPTH, BOX_HALF), (GOAL_AREA_DEPTH, GOAL_AREA_HALF)):
            x = goal + inward * depth
            drawn.append([(goal, middle - half), (x, middle - half), (x, middle + half),
                          (goal, middle + half)])
        turn = 0.0 if inward > 0 else np.pi
        drawn.append(_arc(goal + inward * SPOT, middle, CIRCLE, turn - reach, turn + reach))
        drawn.append([(goal, middle - GOAL_HALF), (goal - inward * 2, middle - GOAL_HALF),
                      (goal - inward * 2, middle + GOAL_HALF), (goal, middle + GOAL_HALF)])
    return [[(round(float(x), 2), round(float(y), 2)) for x, y in line] for line in drawn]


def _arc(x: float, y: float, radius: float, start: float, end: float
         ) -> list[tuple[float, float]]:
    turns = np.linspace(start, end, max(8, round((end - start) * 10)))
    return [(x + radius * np.cos(t), y + radius * np.sin(t)) for t in turns]
