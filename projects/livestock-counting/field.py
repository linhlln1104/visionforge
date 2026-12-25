"""From the picture to the field: how the drone moved, and what a find looks like from above.

:class:`FieldMotion` is ``projects/parking-occupancy/motion.py`` (projects do not import each
other) with one change: the animals of the first picture are no landmarks, the grass is.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np


def move(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Transform ``(N, 2)`` points with a 3x3 matrix."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    if not len(points):
        return np.zeros((0, 2))
    return cv2.perspectiveTransform(points, np.asarray(matrix, dtype=np.float64)).reshape(-1, 2)


class FieldMotion:
    """Homography from the first picture (the field) to each later one.

    Corners are picked once and followed straight from the first picture with Lucas-Kanade optical
    flow, starting from where the last homography puts them: errors do not add up. Pictures are
    evened out first, because the exposure of a drone changes with the clouds.
    """

    GRID = (8, 5)

    def __init__(self, scale: float = 0.5, max_corners: int = 1200, min_inliers: int = 40,
                 ransac_px: float = 2.5) -> None:
        self.scale, self.max_corners = scale, max_corners
        self.min_inliers, self.ransac_px = min_inliers, ransac_px
        self.reference: np.ndarray | None = None
        self.corners = np.zeros((0, 2), np.float32)
        self.to_frame = np.eye(3)
        self.inliers = 0
        self.failures = 0
        """Pictures without a match: the last homography was kept."""
        self._even = cv2.createCLAHE(3.0, (8, 5))

    def _grey(self, frame: np.ndarray) -> np.ndarray:
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        grey = cv2.resize(grey, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        return self._even.apply(grey)

    def _pick(self, grey: np.ndarray, animals: np.ndarray | None) -> np.ndarray:
        free = np.full(grey.shape, 255, np.uint8)
        if animals is not None:
            small = cv2.resize(animals.astype(np.uint8), grey.shape[::-1],
                               interpolation=cv2.INTER_NEAREST)
            free[cv2.dilate(small, np.ones((13, 13), np.uint8)) > 0] = 0
        across, down = self.GRID
        height, width = grey.shape
        picked = []
        for row in range(down):
            for column in range(across):
                cell = (slice(height * row // down, height * (row + 1) // down),
                        slice(width * column // across, width * (column + 1) // across))
                found = cv2.goodFeaturesToTrack(grey[cell], self.max_corners // (across * down),
                                                0.02, 6, mask=free[cell], blockSize=7)
                if found is not None:
                    picked.append(found.reshape(-1, 2) + [cell[1].start, cell[0].start])
        return np.concatenate(picked).astype(np.float32) if picked else self.corners

    def update(self, frame: np.ndarray, animals: np.ndarray | None = None) -> np.ndarray:
        """Feed one picture; ``animals`` is a mask of them, used on the first one only."""
        grey = self._grey(frame)
        if self.reference is None:
            self.reference, self.corners = grey, self._pick(grey, animals)
            self.inliers = len(self.corners)
        elif not (len(self.corners) >= self.min_inliers and self._register(grey)):
            self.failures += 1
        return self.to_frame

    def _register(self, grey: np.ndarray) -> bool:
        small = np.diag([self.scale, self.scale, 1.0])
        big = np.linalg.inv(small)
        guess = move(small @ self.to_frame @ big, self.corners).astype(np.float32)
        found, status, _ = cv2.calcOpticalFlowPyrLK(
            self.reference, grey, self.corners.reshape(-1, 1, 2), guess.reshape(-1, 1, 2),
            winSize=(21, 21), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        ok = status.ravel() == 1
        if ok.sum() < self.min_inliers:
            return False
        matrix, inliers = cv2.findHomography(self.corners[ok], found.reshape(-1, 2)[ok],
                                             cv2.USAC_MAGSAC, self.ransac_px * self.scale)
        count = 0 if inliers is None else int(inliers.sum())
        if matrix is None or count < self.min_inliers:
            return False
        full = big @ matrix @ small
        self.to_frame, self.inliers = full / full[2, 2], count
        return True


def body(outline: np.ndarray) -> tuple[tuple[float, float], float, float]:
    """Middle, length and direction (degrees, 0-180) of an animal from its outline ``(N, 2)``."""
    (x, y), (a, b), turn = cv2.minAreaRect(np.asarray(outline, np.float32))
    if b > a:
        a, turn = b, turn + 90
    return (float(x), float(y)), float(a), float(turn % 180)


def upright(picture: np.ndarray, middle: tuple[float, float], length: float, angle: float,
            size: tuple[int, int], room: float = 1.0) -> np.ndarray:
    """Cut an animal out, turned so that its body runs from top to bottom.

    ``size`` is width and height of the result, ``room`` how many body lengths fit its height.
    """
    width, height = size
    matrix = cv2.getRotationMatrix2D(middle, angle - 90, height / (room * length))
    matrix[:, 2] += width / 2 - middle[0], height / 2 - middle[1]
    return cv2.warpAffine(picture, matrix, size, flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


DARK, LIGHT, RED = 1, 2, 3


def coat_map(frame: np.ndarray, mask: np.ndarray, box: np.ndarray) -> np.ndarray:
    """The animal's box with each pixel dark, light or red; 0 is grass or in between."""
    x0, y0, x1, y1 = (int(max(0, v)) for v in box)
    inside = np.ascontiguousarray(mask[y0:y1, x0:x1], dtype=np.uint8)
    if not inside.size:
        return np.zeros((1, 1), np.uint8)
    core = cv2.erode(inside, np.ones((5, 5), np.uint8), borderValue=0)
    if core.sum() > 30:
        inside = core
    lab = cv2.cvtColor(frame[y0:y1, x0:x1].astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    kinds = np.where(lab[..., 0] < 40, DARK, np.where(lab[..., 0] > 55, LIGHT, 0))
    kinds[(lab[..., 1] > 8) & (lab[..., 2] > 8)] = RED
    return np.where(inside > 0, kinds, 0).astype(np.uint8)


class Shadows:
    """Where the shadows fall.

    An outline often takes in the shadow beside the animal. Black patches lie anywhere on a cow,
    shadows all on one side: over a herd the dark part of the outlines leans that way. The sun
    stands still during a flight, so all pictures so far have a say.
    """

    def __init__(self, least: float = 0.05) -> None:
        self.least = least
        self.leans: list[np.ndarray] = []

    def add(self, maps: Sequence[np.ndarray]) -> float | None:
        """The direction in degrees after this picture, ``None`` without clear shadows."""
        for kinds in maps:
            dark, lit = np.argwhere(kinds == DARK), np.argwhere(kinds >= LIGHT)
            if min(len(dark), len(lit)) > 0.1 * np.count_nonzero(kinds) and kinds.size > 1:
                self.leans.append((dark.mean(axis=0) - lit.mean(axis=0)) / max(kinds.shape))
        if len(self.leans) < 5:
            return None
        y, x = np.median(self.leans, axis=0)
        return float(np.degrees(np.arctan2(y, x))) if np.hypot(x, y) > self.least else None


def coat_shares(kinds: np.ndarray, shadow: float | None = None) -> tuple[float, float, float]:
    """How much of an animal is black, white and red. What is dark behind the last light spot, seen
    along the ``shadow``, is left out."""
    if shadow is not None:
        height, width = kinds.shape
        size = int(np.hypot(height, width)) + 2
        turn = cv2.getRotationMatrix2D((width / 2, height / 2), shadow, 1.0)
        turn[:, 2] += (size - width) / 2, (size - height) / 2
        kinds = cv2.warpAffine(kinds, turn, (size, size), flags=cv2.INTER_NEAREST)
        light = kinds >= LIGHT
        after = np.cumsum(light[:, ::-1], axis=1)[:, ::-1] == 0
        kinds = np.where((kinds == DARK) & after & light.any(axis=1)[:, None], 0, kinds)
    whole = max(1, np.count_nonzero(kinds))
    return tuple(float(np.count_nonzero(kinds == k) / whole) for k in (DARK, LIGHT, RED))
