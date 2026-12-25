"""Keep the parking slots on the ground when the camera moves a little.

The slots are drawn once, on the first frame. A camera on a pole needs nothing more; a drone that
holds its position still drifts and tilts by tens of pixels, and near the edge of the picture
that is most of a bay. :class:`CameraMotion` estimates, for every frame, the homography between
it and the first frame, so ``logic.moved_regions`` can carry the slots over.

Adapted from ``projects/crowd-map/logic.py`` (projects do not import each other), without the
people mask: parked cars are good landmarks, and the few that drive off become outliers.
"""

from __future__ import annotations

import cv2
import numpy as np


def apply_homography(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Transform ``(N, 2)`` points with a 3x3 matrix."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, np.asarray(matrix, dtype=np.float64)).reshape(-1, 2)


class CameraMotion:
    """Homography from the first frame (the reference) to each new one.

    Corners are picked once on the reference; on every frame they are followed with pyramidal
    Lucas-Kanade optical flow straight from the reference (starting from where the previous
    homography puts them), and a homography is fitted to the matches with MAGSAC++ (OpenCV's
    robust successor of RANSAC). Registering to the reference, not frame to frame, means errors
    do not add up over time.

    Args:
        scale: Work on frames resized by this factor (faster; corners are still sub-pixel).
        max_corners: Corners picked on the reference, spread over a grid so that the edges of
            the picture, where a tilt shows most, are covered too.
        min_inliers: Below this many inliers the frame keeps the previous homography.
        ransac_px: Inlier threshold, in pixels of the full frame.
    """

    GRID = (8, 5)
    """Cells (across, down) that share the corners evenly."""

    def __init__(self, scale: float = 0.5, max_corners: int = 800, min_inliers: int = 40,
                 ransac_px: float = 2.0) -> None:
        if not 0 < scale <= 1:
            raise ValueError("scale must be in (0, 1]")
        self.scale = float(scale)
        self.max_corners = int(max_corners)
        self.min_inliers = int(min_inliers)
        self.ransac_px = float(ransac_px)
        self.reference: np.ndarray | None = None
        self.corners = np.zeros((0, 2), dtype=np.float32)
        self.to_frame = np.eye(3)
        """Reference frame -> current frame, in full-frame pixels."""
        self.inliers = 0
        self.failures = 0
        """Frames on which no homography was found and the previous one was kept."""

    def _grey(self, frame: np.ndarray) -> np.ndarray:
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if self.scale == 1:
            return grey
        return cv2.resize(grey, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)

    def _pick_corners(self, grey: np.ndarray) -> np.ndarray:
        across, down = self.GRID
        height, width = grey.shape
        per_cell = max(1, self.max_corners // (across * down))
        picked = []
        for row in range(down):
            for column in range(across):
                y0, y1 = height * row // down, height * (row + 1) // down
                x0, x1 = width * column // across, width * (column + 1) // across
                found = cv2.goodFeaturesToTrack(grey[y0:y1, x0:x1], per_cell, 0.02, 6, blockSize=7)
                if found is not None:
                    picked.append(found.reshape(-1, 2) + [x0, y0])
        return np.concatenate(picked).astype(np.float32) if picked else self.corners

    def update(self, frame: np.ndarray) -> np.ndarray:
        """Feed one frame; return the homography from reference pixels to this frame's."""
        grey = self._grey(frame)
        if self.reference is None:
            self.reference = grey
            self.corners = self._pick_corners(grey)
            self.inliers = len(self.corners)
            return self.to_frame
        if len(self.corners) >= self.min_inliers and self._register(grey):
            return self.to_frame
        self.failures += 1
        return self.to_frame

    def _register(self, grey: np.ndarray) -> bool:
        to_small = np.diag([self.scale, self.scale, 1.0])
        small = to_small @ self.to_frame @ np.linalg.inv(to_small)
        guess = apply_homography(small, self.corners).astype(np.float32).reshape(-1, 1, 2)
        found, status, _ = cv2.calcOpticalFlowPyrLK(
            self.reference, grey, self.corners.reshape(-1, 1, 2), guess, winSize=(15, 15),
            maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        ok = status.ravel() == 1
        if ok.sum() < self.min_inliers:
            return False
        matrix, inliers = cv2.findHomography(self.corners[ok], found.reshape(-1, 2)[ok],
                                             cv2.USAC_MAGSAC, self.ransac_px * self.scale)
        count = 0 if inliers is None else int(inliers.sum())
        if matrix is None or count < self.min_inliers:
            return False
        full = np.linalg.inv(to_small) @ matrix @ to_small
        self.to_frame, self.inliers = full / full[2, 2], count
        return True

    def shift_px(self, width: int, height: int) -> tuple[float, float]:
        """How far the picture has moved from the reference, in pixels: at its centre, and at
        the corner that moved most."""
        points = np.array([[width / 2, height / 2], [0, 0], [width, 0], [width, height],
                           [0, height]])
        moved = np.linalg.norm(apply_homography(self.to_frame, points) - points, axis=1)
        return float(moved[0]), float(moved[1:].max())
