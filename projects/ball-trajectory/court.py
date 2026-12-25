"""The court in metres: where on the floor somebody stands, while the camera moves.

A person marks four points of the court once per shot (``page.court`` in the config): the corners
of the far end line and the ends of one line across. That gives the homography from the court to
that picture. Adding up the movement of the camera from there drifts, by up to 0.9 m within 7 s on
the sample, so :class:`CourtTracker` finds the painted lines again in every picture: it looks for
a bright ridge across each expected line and fits the court to all of them at once. The tape of
the net and shirts are bright as well; they do not fit the other lines and lose their weight.

Coordinates are metres: ``x`` from the left to the right side line as the camera sees them, ``y``
from the far end line (0) to the near one (``length``).
"""

from __future__ import annotations

import cv2
import numpy as np
from pydantic import Field, field_validator

from core.config import StrictModel

SAMPLES = 48
"""Places looked at along the part of each line that is in the picture."""
CLOSE_PX = 2.5
"""A ridge this far from the fitted line (at 1280 px width) has lost all its weight."""
MIN_INLIERS = 10
"""A line counts as seen with this many ridges on it."""


class CourtFit(StrictModel):
    """Four points of the court in one picture, marked by a person."""

    time_s: float = Field(0.0, ge=0)
    line_m: float = Field(12.0, gt=0)
    """The line across whose two ends are the third and fourth point, in metres from the far end
    line. On a volleyball court: 6 and 12 the attack lines, 9 under the net, 18 the near end."""
    points: list[tuple[float, float]] = Field(min_length=4, max_length=4)
    """Shares of the picture: far left corner, far right corner, right end of the line, left end."""

    @field_validator("points")
    @classmethod
    def in_order(cls, points):
        turn = []
        for k in range(4):
            (ax, ay), (bx, by), (cx, cy) = (points[(k + n) % 4] for n in range(3))
            turn.append((bx - ax) * (cy - by) - (by - ay) * (cx - bx))
        if min(turn) <= 0:
            raise ValueError("court points go around: far left, far right, near right, near left")
        return points


class CourtConfig(StrictModel):
    width_m: float = Field(9.0, gt=0)
    length_m: float = Field(18.0, gt=0)
    lines_m: list[float] = Field(default_factory=lambda: [0.0, 6.0, 9.0, 12.0, 18.0], min_length=3)
    """Every painted line across, in metres from the far end line."""
    search_px: float = Field(7.0, gt=0)
    """How far from its expected place a line is looked for, at 1280 px width."""
    hold_s: float = Field(1.0, ge=0)
    """With too few lines in view the camera movement alone is used for this long."""
    fits: list[CourtFit] = Field(default_factory=list)
    """One per shot of the video. Pictures of the shot before it have no places."""


def project(h: np.ndarray, points) -> np.ndarray:
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    out = np.column_stack((points, np.ones(len(points)))) @ np.asarray(h).T
    return out[:, :2] / out[:, 2:]


class CourtTracker:
    """Court -> picture homography for every frame."""

    def __init__(self, config: CourtConfig, fps: float) -> None:
        self.config = config
        self.hold = round(config.hold_s * fps)
        self.fits = {round(fit.time_s * fps): fit for fit in config.fits}
        w = config.width_m
        across = [((0.0, y), (w, y)) for y in config.lines_m]
        ends = min(config.lines_m), max(config.lines_m)
        self.lines = [*across, *(((x, ends[0]), (x, ends[1])) for x in (0.0, w))]
        self.court: np.ndarray | None = None
        self.since = 0
        self.last_to_ref = np.eye(3)
        self.shot = -1
        self.seen: list[int] = []
        """Numbers of the lines found in the latest picture, for the tests and the README."""

    def update(self, frame: np.ndarray, index: int, to_ref: np.ndarray, shot: int,
               people: np.ndarray) -> np.ndarray | None:
        """``to_ref``: picture -> first picture of the shot (``motion.py``). ``people``: boxes,
        in which no line is looked for."""
        if shot != self.shot:
            self.court, self.shot = None, shot
        elif self.court is not None:
            self.court = np.linalg.inv(to_ref) @ self.last_to_ref @ self.court
        self.last_to_ref = to_ref
        if index in self.fits:
            self.court, self.since = self._marked(self.fits[index], frame), 0
        self.seen = []
        if self.court is None:
            return None
        found = self._find(frame, self.court, people)
        if found is None:
            self.since += 1
        else:
            self.court, self.since = found, 0
        if self.since > self.hold:
            self.court = None
            return None
        self.court = self.court / self.court[2, 2]
        return self.court

    def _marked(self, fit: CourtFit, frame: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        w = self.config.width_m
        court = np.float32([(0, 0), (w, 0), (w, fit.line_m), (0, fit.line_m)])
        points = np.float32(fit.points) * (width, height)
        return cv2.getPerspectiveTransform(court, points.astype(np.float32)).astype(float)

    def _ridges(self, gray: np.ndarray, court: np.ndarray, reach: float, people: np.ndarray
                ) -> list[np.ndarray]:
        """Per line the bright points near it, ``(N, 2)`` pixels."""
        height, width = gray.shape
        steps = np.arange(-reach, reach + 0.5, 0.5)
        side = 4.0 * width / 1280
        found = []
        for a, b in self.lines:
            share = np.linspace(0.005, 0.995, 8 * SAMPLES)[:, None]
            on_court = np.asarray(a) + (np.asarray(b) - np.asarray(a)) * share
            depth = np.column_stack((on_court, np.ones(len(on_court)))) @ court[2]
            points = project(court, on_court)
            inside = ((depth * court[2, 2] > 0) & (points > reach + side).all(axis=1)
                      & (points[:, 0] < width - reach - side)
                      & (points[:, 1] < height - reach - side))
            points = points[inside]
            if len(points) > 1:  # evenly in the picture, not on the floor
                way = np.append(0, np.hypot(*np.diff(points, axis=0).T).cumsum())
                points = points[np.unique(np.searchsorted(way, np.linspace(0, way[-1], SAMPLES)))]
            inside = np.ones(len(points), bool)
            for x0, y0, x1, y1 in people:
                inside &= ~((points[:, 0] >= x0) & (points[:, 0] <= x1)
                            & (points[:, 1] >= y0) & (points[:, 1] <= y1))
            points = points[inside]
            if len(points) < 2:
                found.append(np.empty((0, 2)))
                continue
            along = points[-1] - points[0]
            normal = np.array([-along[1], along[0]]) / max(float(np.hypot(*along)), 1e-9)

            def look(offset, points=points, normal=normal):
                places = points[:, None] + (steps[None, :, None] + offset) * normal
                return cv2.remap(gray, places.astype(np.float32), None, cv2.INTER_LINEAR)

            ridge = look(0) - np.maximum(look(-side), look(side))
            best = ridge.argmax(axis=1)
            good = (ridge.max(axis=1) > 12) & (best > 0) & (best < len(steps) - 1)
            found.append(points[good] + steps[best[good], None] * normal)
        return found

    def _find(self, frame: np.ndarray, court: np.ndarray, people: np.ndarray
              ) -> np.ndarray | None:
        height, width = frame.shape[:2]
        zoom = width / 1280
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (0, 0),
                                max(zoom, 0.5)).astype(np.float32)
        across = len(self.config.lines_m)
        for reach in (self.config.search_px, self.config.search_px, 4.0):
            ridges = self._ridges(gray, court, reach * zoom, people)
            result = fit_lines(court, self.lines, ridges, CLOSE_PX * zoom, (width, height))
            if result is None:
                return None
            new, inliers = result
            self.seen = [k for k, count in enumerate(inliers) if count >= MIN_INLIERS]
            if sum(k < across for k in self.seen) < 2 or sum(k >= across for k in self.seen) < 2:
                return None
            court = new
        return court


def fit_lines(court: np.ndarray, lines, ridges, close: float, size: tuple[int, int]
              ) -> tuple[np.ndarray, list[int]] | None:
    """The court -> picture homography whose lines pass through the ridges, starting from
    ``court``, and how many ridges lie on each line.

    ``line · (G q) = 0`` is linear in the picture -> court homography ``G``, so every round is one
    small least-squares problem; ridges far from their line lose weight from round to round
    (Tukey). The four corners of the starting guess hold it weakly where no line is in view.
    """
    if sum(len(points) for points in ridges) < 3 * MIN_INLIERS:
        return None
    scale = np.array([[2 / size[0], 0, -1], [0, 2 / size[0], -size[1] / size[0]], [0, 0, 1.0]])
    guess = np.linalg.inv(court) @ np.linalg.inv(scale)
    guess /= np.linalg.norm(guess)
    worlds = [np.cross((*a, 1.0), (*b, 1.0)) / np.hypot(*np.subtract(b, a)) for a, b in lines]
    points = [np.column_stack((p, np.ones(len(p)))) @ scale.T for p in ridges]
    unit = 2 / size[0]
    ends = np.array([end for line in lines[-2:] for end in line])
    anchors = np.column_stack((project(court, ends), np.ones(4))) @ scale.T
    inliers = [0] * len(lines)
    for wide in (4.0, 2.0, 1.0, 1.0, 1.0):
        rows = []
        for k, (world, q) in enumerate(zip(worlds, points, strict=True)):
            if not len(q):
                continue
            image = guess.T @ world
            norm = np.hypot(*image[:2])
            off = q @ image / norm / unit
            weight = np.clip(1 - (off / (close * wide)) ** 2, 0, None) ** 2
            inliers[k] = int((np.abs(off) < close).sum())
            rows.append((weight / norm)[:, None] * np.einsum("i,nj->nij", world, q).reshape(-1, 9))
        for q, (x, y) in zip(anchors, ends, strict=True):
            for world in ((1.0, 0.0, -x), (0.0, 1.0, -y)):
                image = guess.T @ np.asarray(world)
                rows.append((0.02 / np.hypot(*image[:2]) * np.outer(world, q)).reshape(1, 9))
        solution = np.linalg.svd(np.vstack(rows), full_matrices=False)[2][-1].reshape(3, 3)
        guess = solution * np.sign((solution * guess).sum())
    result = np.linalg.inv(guess @ scale)
    return (result / result[2, 2], inliers) if np.isfinite(result).all() else None

