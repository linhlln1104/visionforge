"""Camera motion and hard cuts for the whole frame, and a rim that follows the camera.

Two estimates, for two jobs:

* :class:`CameraMotion` (copied from ``projects/ball-trajectory/motion.py``, unchanged) maps
  every frame onto the first frame of its *scene* with a homography fitted to corners on the
  background, the people left out. The ball linker works in those reference coordinates, and
  a poor fit marks a **hard cut**: a new scene, where tracking starts again.
* :class:`RimTracker` follows the rim itself. The rim is closer to the camera than the trees
  and buildings behind it, so when a hand-held camera drifts or orbits, the background
  homography moves the rim line by 10 to 40 pixels the wrong way (parallax). The tracker
  takes corners on the backboard right around the rim (people left out), follows them with
  Lucas-Kanade optical flow from a *key frame*, and fits a similarity (shift, rotation,
  scale) from the key frame to the current frame with RANSAC: the rim line is the key frame's
  line moved by that fit. Fitting to the key frame rather than chaining frame to frame keeps
  small errors from adding up; when too few corners are left, the current frame becomes the
  new key frame.

Plain OpenCV and numpy, no model: the unit tests run both on synthetic images.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

IDENTITY = np.eye(3)


# -- whole-frame motion and cuts (copied from projects/ball-trajectory/motion.py) -----------

@dataclass(frozen=True)
class MotionStep:
    """Result of :meth:`CameraMotion.update` for one frame."""

    to_ref: np.ndarray
    """3x3 homography from this frame's pixels to the shot's reference frame (its first)."""
    shot: int
    """0 for the first shot; +1 at every detected cut."""
    cut: bool
    """True on the first frame of a new shot (not on the very first frame)."""
    tracked: int
    """Corners followed from the previous frame (0 on a shot's first frame)."""
    inliers: int
    """Corners that agree with the fitted homography."""
    residual: float
    """Mean absolute grey-level difference (0-255) between this frame and the previous one
    warped by the fitted homography, over the area outside the people."""


def people_mask(shape: tuple[int, int], boxes: np.ndarray, scale: float,
                grow: float = 0.15) -> np.ndarray:
    """A uint8 mask, 255 where corners may be taken: everywhere except the (grown) boxes.

    ``boxes`` are ``(N, 4)`` xyxy in full-resolution pixels; ``scale`` maps them onto the
    ``shape`` (rows, cols) of the small working image; ``grow`` enlarges each box by that
    fraction of its size on every side (arms and the ball in the hands stick out of a box).
    """
    mask = np.full(shape, 255, dtype=np.uint8)
    for x1, y1, x2, y2 in np.asarray(boxes, dtype=float).reshape(-1, 4):
        dx, dy = (x2 - x1) * grow, (y2 - y1) * grow
        cv2.rectangle(mask, (int((x1 - dx) * scale), int((y1 - dy) * scale)),
                      (int(np.ceil((x2 + dx) * scale)), int(np.ceil((y2 + dy) * scale))), 0, -1)
    return mask


def apply_h(h: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a homography to ``(N, 2)`` points (returns ``(N, 2)`` floats)."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(points) == 0:
        return points
    ones = np.ones((len(points), 1))
    mapped = np.hstack([points, ones]) @ np.asarray(h, dtype=float).T
    return mapped[:, :2] / mapped[:, 2:3]


class CameraMotion:
    """Frame -> shot-reference homographies, with cut detection.

    Args:
        width: Width of the grey working image (the estimate is made at this size).
        max_corners / min_distance: corner detection on the previous frame.
        ransac_px: RANSAC reprojection threshold in working-image pixels.
        min_inliers: fewer agreeing corners than this = a cut.
        cut_residual: a mean grey-level difference after warping above this = a cut.
        exclude_grow: how much the people's boxes are enlarged before their area is excluded.
    """

    def __init__(self, width: int = 640, max_corners: int = 400, min_distance: int = 8,
                 ransac_px: float = 2.0, min_inliers: int = 30, cut_residual: float = 30.0,
                 exclude_grow: float = 0.15) -> None:
        self.width = width
        self.max_corners = max_corners
        self.min_distance = min_distance
        self.ransac_px = ransac_px
        self.min_inliers = min_inliers
        self.cut_residual = cut_residual
        self.exclude_grow = exclude_grow
        self.reset()

    def reset(self) -> None:
        self._previous: np.ndarray | None = None
        self._previous_boxes = np.empty((0, 4))
        self._to_ref = IDENTITY.copy()
        self.shot = 0

    def _small(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        grey = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        scale = min(1.0, self.width / grey.shape[1])
        if scale < 1.0:
            size = (round(grey.shape[1] * scale), round(grey.shape[0] * scale))
            grey = cv2.resize(grey, size, interpolation=cv2.INTER_AREA)
        return grey, scale

    def estimate(self, previous: np.ndarray, current: np.ndarray, mask: np.ndarray,
                 ) -> tuple[np.ndarray | None, int, int, float]:
        """Homography current -> previous on the small images, with its support:
        ``(h or None, corners tracked, inliers, residual)``."""
        corners = cv2.goodFeaturesToTrack(previous, self.max_corners, 0.01, self.min_distance,
                                          mask=mask)
        if corners is None or len(corners) < 4:
            return None, 0, 0, 255.0
        moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, corners, None)
        good = status.ravel() == 1
        if good.sum() < 4:
            return None, int(good.sum()), 0, 255.0
        h, inlier = cv2.findHomography(moved[good], corners[good], cv2.RANSAC, self.ransac_px)
        if h is None:
            return None, int(good.sum()), 0, 255.0
        # How well the fit explains the picture: warp the previous frame onto the current one.
        warped = cv2.warpPerspective(previous, np.linalg.inv(h), previous.shape[::-1],
                                     flags=cv2.INTER_LINEAR, borderValue=0)
        valid = cv2.warpPerspective(mask, np.linalg.inv(h), previous.shape[::-1],
                                    flags=cv2.INTER_NEAREST, borderValue=0) > 0
        diff = cv2.absdiff(warped, current)
        residual = float(diff[valid].mean()) if valid.any() else 255.0
        return h, int(good.sum()), int(inlier.sum()), residual

    def update(self, frame: np.ndarray, people_boxes: np.ndarray | None = None) -> MotionStep:
        """Add the next frame (BGR or grey) and the people's boxes on it (xyxy, pixels)."""
        boxes = np.empty((0, 4)) if people_boxes is None else np.asarray(people_boxes, float)
        current, scale = self._small(frame)
        previous, self._previous = self._previous, current
        previous_boxes, self._previous_boxes = self._previous_boxes, boxes.reshape(-1, 4)
        if previous is None or previous.shape != current.shape:
            self._to_ref = IDENTITY.copy()
            return MotionStep(self._to_ref.copy(), self.shot, False, 0, 0, 0.0)

        mask = people_mask(previous.shape, previous_boxes, scale, self.exclude_grow)
        h, tracked, inliers, residual = self.estimate(previous, current, mask)
        if h is None or inliers < self.min_inliers or residual > self.cut_residual:
            self.shot += 1
            self._to_ref = IDENTITY.copy()
            return MotionStep(self._to_ref.copy(), self.shot, True, tracked, inliers, residual)
        # Back to full resolution: S^-1 h S, with S scaling full -> small.
        s = np.diag([scale, scale, 1.0])
        h_full = np.linalg.inv(s) @ h @ s
        self._to_ref = self._to_ref @ h_full
        self._to_ref /= self._to_ref[2, 2]
        return MotionStep(self._to_ref.copy(), self.shot, False, tracked, inliers, residual)


# -- the rim ---------------------------------------------------------------------------------

def rim_region(rim: np.ndarray, shape: tuple[int, int], side: float, above: float,
               below: float) -> tuple[int, int, int, int]:
    """The box ``(x0, y0, x1, y1)`` around a rim line where its corners are taken: ``side``
    rim widths left and right of its centre, ``above`` widths above and ``below`` under it,
    clipped to an image of ``shape`` (rows, cols)."""
    rim = np.asarray(rim, dtype=float).reshape(2, 2)
    width = float(np.linalg.norm(rim[1] - rim[0]))
    cx, cy = rim.mean(axis=0)
    rows, cols = shape
    x0 = int(np.clip(cx - side * width, 0, cols))
    x1 = int(np.clip(cx + side * width, 0, cols))
    y0 = int(np.clip(cy - above * width, 0, rows))
    y1 = int(np.clip(cy + below * width, 0, rows))
    return x0, y0, x1, y1


@dataclass(frozen=True)
class RimStep:
    """Result of :meth:`RimTracker.update` for one frame."""

    rim: np.ndarray | None
    """``(2, 2)`` start and end of the rim line in this frame's pixels, or None (no rim)."""
    corners: int
    """Corners still followed from the key frame."""
    inliers: int
    """Corners that agree with the fitted similarity (0 when no fit was made)."""
    moved: bool
    """True when this frame's fit moved the rim; False when it was kept where it was."""


class RimTracker:
    """Follows a rim line through a scene with corners on the backboard around it.

    :meth:`start` places the rim (from the config) on a frame; :meth:`update` moves it into
    every following frame; :meth:`stop` drops it (a hard cut). Without enough agreeing corners
    the rim stays where it was (a still camera needs no corners).

    Args:
        side / above / below: the region the corners come from, in rim widths (see
            :func:`rim_region`): the backboard is about four rim widths wide, so 1.2 widths
            each side and 1.2 above keep mostly the board and the rim itself.
        max_corners / min_distance: corner detection in that region.
        ransac_px: RANSAC threshold in pixels.
        min_inliers: fewer agreeing corners than this = no move this frame.
        min_corners: fewer corners left than this = the current frame becomes the key frame.
    """

    def __init__(self, side: float = 1.2, above: float = 1.2, below: float = 0.6,
                 max_corners: int = 200, min_distance: int = 4, ransac_px: float = 1.5,
                 min_inliers: int = 8, min_corners: int = 25,
                 exclude_grow: float = 0.15) -> None:
        self.side, self.above, self.below = side, above, below
        self.max_corners = max_corners
        self.min_distance = min_distance
        self.ransac_px = ransac_px
        self.min_inliers = min_inliers
        self.min_corners = min_corners
        self.exclude_grow = exclude_grow
        self.stop()

    @property
    def rim(self) -> np.ndarray | None:
        return None if self._rim is None else self._rim.copy()

    def stop(self) -> None:
        """No rim (until :meth:`start`)."""
        self._rim: np.ndarray | None = None
        self._grey: np.ndarray | None = None
        self._key_rim = self._key_points = self._points = None

    def _seed(self, grey: np.ndarray, boxes: np.ndarray) -> None:
        """Make ``grey`` the key frame: corners around the current rim, people left out."""
        x0, y0, x1, y1 = rim_region(self._rim, grey.shape, self.side, self.above, self.below)
        mask = np.zeros(grey.shape, dtype=np.uint8)
        mask[y0:y1, x0:x1] = 255
        mask &= people_mask(grey.shape, boxes, 1.0, self.exclude_grow)
        found = cv2.goodFeaturesToTrack(grey, self.max_corners, 0.01, self.min_distance,
                                        mask=mask)
        points = np.empty((0, 2), np.float32) if found is None else found.reshape(-1, 2)
        self._key_rim = self._rim.copy()
        self._key_points = points.astype(np.float32)
        self._points = points.astype(np.float32)

    @staticmethod
    def _to_grey(frame: np.ndarray) -> np.ndarray:
        return frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def start(self, frame: np.ndarray, rim: np.ndarray,
              people_boxes: np.ndarray | None = None) -> RimStep:
        """Put the rim line ``rim`` (``(2, 2)`` pixels) on ``frame`` and make it the key frame."""
        self._rim = np.asarray(rim, dtype=float).reshape(2, 2).copy()
        self._grey = self._to_grey(frame)
        boxes = np.empty((0, 4)) if people_boxes is None else np.asarray(people_boxes, float)
        self._seed(self._grey, boxes)
        return RimStep(self.rim, len(self._points), 0, False)

    def update(self, frame: np.ndarray, people_boxes: np.ndarray | None = None) -> RimStep:
        """Move the rim into the next frame (BGR or grey); people's boxes are on this frame."""
        if self._rim is None:
            return RimStep(None, 0, 0, False)
        grey = self._to_grey(frame)
        boxes = np.empty((0, 4)) if people_boxes is None else np.asarray(people_boxes, float)
        previous, self._grey = self._grey, grey
        inliers, moved = 0, False
        if previous is not None and previous.shape == grey.shape and len(self._points) >= 4:
            found, status, _ = cv2.calcOpticalFlowPyrLK(
                previous, grey, self._points.reshape(-1, 1, 2), None, winSize=(21, 21),
                maxLevel=3)
            good = status.ravel() == 1
            found = found.reshape(-1, 2)
            if good.sum() >= 4:
                fit, inlier = cv2.estimateAffinePartial2D(
                    self._key_points[good], found[good], method=cv2.RANSAC,
                    ransacReprojThreshold=self.ransac_px)
                if fit is not None and int(inlier.sum()) >= self.min_inliers:
                    inliers, moved = int(inlier.sum()), True
                    self._rim = self._key_rim @ fit[:, :2].T + fit[:, 2]
                    keep = np.flatnonzero(good)[inlier.ravel() == 1]
                    self._key_points = self._key_points[keep]
                    self._points = found[keep]
                else:
                    self._key_points = self._key_points[good]
                    self._points = found[good]
        if len(self._points) < self.min_corners:
            self._seed(grey, boxes)
        return RimStep(self.rim, len(self._points), inliers, moved)
