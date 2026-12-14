"""Model-free logic of drone-mosaic: keypoints, matching, transforms, the mosaic and the map.

Everything here works on arrays (score maps, descriptors, point lists, frames, track points),
so it is unit-tested without a model and without a video:

* :func:`superpoint_nms`, :func:`sample_descriptors`, :func:`extract_keypoints` - SuperPoint's
  post-processing in NumPy/OpenCV. The ONNX network from Qualcomm AI Hub returns only the dense
  score map and the dense descriptor map; non-maximum suppression, border removal, top-k and
  descriptor sampling are rewritten here from ``qai_hub_models/models/superpoint/
  postprocess.py`` (``extract_keypoints``, v0.68.0, BSD-3-Clause) and from the functions it
  calls in rpautrat/SuperPoint ``superpoint_pytorch.py`` (``batched_nms``,
  ``sample_descriptors``, MIT).
* :func:`mutual_nearest` - mutual nearest neighbour on L2-normalised descriptors, as
  ``match_descriptors`` in the same ``postprocess.py``.
* :func:`fit_similarity` - RANSAC similarity (rotation, uniform scale, shift). A homography has
  two more degrees of freedom that a chain of 60 pairs turns into a keystone; a similarity
  cannot tilt the map.
* :class:`TransformChain` - frame-to-map transforms of the keyframes, chained pair by pair,
  with a fallback when a pair has too few inliers, and interpolation for the frames between.
* :class:`MosaicCanvas` - grows the map as keyframes arrive; every map pixel shows the frame
  whose centre is nearest to it (no feathering: blending two frames ghosts anything that is
  not flat or not still).
* :class:`TrackLog` and :func:`build_map_objects` - tracked detections in image space,
  projected onto the map; parked vehicles merged by map position, moving ones kept apart.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import cv2
import numpy as np

# --- SuperPoint post-processing -------------------------------------------------------------

STRIDE = 8
"""SuperPoint's descriptor map is 8 times smaller than the image."""


def _max_pool(values: np.ndarray, radius: int) -> np.ndarray:
    """``torch.nn.functional.max_pool2d(kernel=2r+1, stride=1, padding=r)``: a grey dilation
    whose border counts as minus infinity."""
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    return cv2.dilate(values, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=-1e9)


def superpoint_nms(scores: np.ndarray, radius: int = 4) -> np.ndarray:
    """``batched_nms`` of rpautrat/SuperPoint for one ``(H, W)`` score map: every score that is
    not the maximum of its ``2r+1`` window is set to 0 (two passes, as upstream)."""
    scores = np.asarray(scores, dtype=np.float32)
    zeros = np.zeros_like(scores)
    max_mask = scores == _max_pool(scores, radius)
    for _ in range(2):
        suppressed = _max_pool(max_mask.astype(np.float32), radius) > 0
        rest = np.where(suppressed, zeros, scores)
        new_max = rest == _max_pool(rest, radius)
        max_mask = max_mask | (new_max & ~suppressed)
    return np.where(max_mask, scores, zeros)


def sample_descriptors(keypoints: np.ndarray, dense: np.ndarray, stride: int = STRIDE
                       ) -> np.ndarray:
    """Descriptors at ``keypoints`` ``(N, 2)`` (x, y in score-map pixels) from the dense map
    ``(C, H / stride, W / stride)``: bilinear, as ``grid_sample(align_corners=False)`` with zero
    padding, then L2-normalised. Returns ``(N, C)``."""
    channels, height, width = dense.shape
    keypoints = np.asarray(keypoints, dtype=np.float64).reshape(-1, 2)
    x = (keypoints[:, 0] + 0.5) / stride - 0.5
    y = (keypoints[:, 1] + 0.5) / stride - 0.5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    out = np.zeros((len(keypoints), channels), np.float32)
    for dx in (0, 1):
        for dy in (0, 1):
            xi, yi = x0 + dx, y0 + dy
            weight = (1 - np.abs(x - xi)) * (1 - np.abs(y - yi))
            inside = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
            out[inside] += (weight[inside, None] * dense[:, yi[inside], xi[inside]].T)
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
    return out


def extract_keypoints(scores: np.ndarray, dense: np.ndarray, *, threshold: float = 0.001,
                      top_k: int = 1000, nms_radius: int = 4, border: int = 4
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keypoints, their scores and descriptors from one image's dense SuperPoint outputs.

    Defaults are those of ``qai_hub_models/models/superpoint/app.py`` (threshold 0.001, top
    1000, NMS radius 4, border 4). Returns ``(keypoints (N, 2) x/y, scores (N,),
    descriptors (N, C))``, strongest first.
    """
    scores = superpoint_nms(scores, nms_radius)
    if border:
        scores[:border] = -1
        scores[-border:] = -1
        scores[:, :border] = -1
        scores[:, -border:] = -1
    ys, xs = np.nonzero(scores > threshold)
    values = scores[ys, xs]
    order = np.argsort(-values, kind="stable")[:top_k]
    keypoints = np.stack([xs[order], ys[order]], axis=1).astype(np.float32)
    return keypoints, values[order], sample_descriptors(keypoints, dense)


def mutual_nearest(desc_a: np.ndarray, desc_b: np.ndarray) -> np.ndarray:
    """Mutual nearest neighbours between two sets of L2-normalised descriptors: ``(M, 2)``
    index pairs ``(i in a, j in b)`` such that each is the other's best match."""
    if len(desc_a) == 0 or len(desc_b) == 0:
        return np.zeros((0, 2), int)
    similarity = desc_a @ desc_b.T
    a_to_b = similarity.argmax(axis=1)
    b_to_a = similarity.argmax(axis=0)
    mutual = np.flatnonzero(b_to_a[a_to_b] == np.arange(len(desc_a)))
    return np.stack([mutual, a_to_b[mutual]], axis=1)


# --- transforms -----------------------------------------------------------------------------


def transform_points(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 3x3 affine/similarity ``matrix`` to ``(N, 2)`` points."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def fit_similarity(points_ref: np.ndarray, points_new: np.ndarray, threshold: float = 3.0,
                   min_points: int = 4) -> tuple[np.ndarray | None, np.ndarray]:
    """RANSAC similarity mapping ``points_new`` onto ``points_ref`` (same order).

    Returns ``(3x3 matrix or None, inlier mask)``; ``threshold`` is the reprojection error in
    pixels below which a match counts as an inlier.
    """
    points_ref = np.asarray(points_ref, np.float32).reshape(-1, 2)
    points_new = np.asarray(points_new, np.float32).reshape(-1, 2)
    if len(points_ref) < min_points:
        return None, np.zeros(len(points_ref), bool)
    affine, mask = cv2.estimateAffinePartial2D(points_new, points_ref, method=cv2.RANSAC,
                                               ransacReprojThreshold=threshold, maxIters=5000,
                                               confidence=0.999)
    if affine is None or mask is None:
        return None, np.zeros(len(points_ref), bool)
    return np.vstack([affine, [0.0, 0.0, 1.0]]), mask.ravel().astype(bool)


def similarity_params(matrix: np.ndarray) -> tuple[float, float, float, float]:
    """``(scale, angle in degrees counter-clockwise in the image, tx, ty)`` of a similarity."""
    a, b = matrix[0, 0], matrix[1, 0]
    return (float(math.hypot(a, b)), float(math.degrees(math.atan2(-b, a))),
            float(matrix[0, 2]), float(matrix[1, 2]))


def similarity_matrix(scale: float, angle_deg: float, tx: float, ty: float) -> np.ndarray:
    """Inverse of :func:`similarity_params`."""
    theta = math.radians(angle_deg)
    a, b = scale * math.cos(theta), -scale * math.sin(theta)
    return np.array([[a, -b, tx], [b, a, ty], [0.0, 0.0, 1.0]])


def interpolate_similarity(first: np.ndarray, second: np.ndarray, fraction: float
                           ) -> np.ndarray:
    """Similarity ``fraction`` of the way from ``first`` to ``second``: scale, angle (the short
    way round) and shift interpolated separately."""
    s0, a0, x0, y0 = similarity_params(first)
    s1, a1, x1, y1 = similarity_params(second)
    turn = (a1 - a0 + 180.0) % 360.0 - 180.0
    f = float(fraction)
    return similarity_matrix(s0 + f * (s1 - s0), a0 + f * turn, x0 + f * (x1 - x0),
                             y0 + f * (y1 - y0))


@dataclass
class Keyframe:
    """One registered keyframe: ``transform`` maps its pixels onto the map."""

    frame: int
    transform: np.ndarray
    matches: int = 0
    inliers: int = 0
    fallback: bool = False
    """True when the pair to the previous keyframe had too few inliers and the previous
    step was repeated instead (constant motion)."""


class TransformChain:
    """Frame-to-map transforms of the keyframes, chained pair by pair.

    The map is the first keyframe's pixel grid. Each later keyframe gets ``T_k = T_(k-1) @ S``,
    ``S`` mapping it onto the previous keyframe. A pair with fewer than ``min_inliers``
    inliers (or no fit) repeats the previous step instead and is flagged ``fallback``.
    """

    def __init__(self, min_inliers: int = 15) -> None:
        self.min_inliers = min_inliers
        self.keyframes: list[Keyframe] = []
        self._last_step = np.eye(3)

    def __len__(self) -> int:
        return len(self.keyframes)

    def add(self, frame: int, step: np.ndarray | None = None, matches: int = 0,
            inliers: int = 0) -> Keyframe:
        """Register keyframe ``frame``; ``step`` maps it onto the previous keyframe."""
        if not self.keyframes:
            keyframe = Keyframe(frame, np.eye(3), matches, inliers)
        else:
            fallback = step is None or inliers < self.min_inliers
            if fallback:
                step = self._last_step
            else:
                self._last_step = step
            keyframe = Keyframe(frame, self.keyframes[-1].transform @ step, matches, inliers,
                                fallback)
        self.keyframes.append(keyframe)
        return keyframe

    @property
    def fallbacks(self) -> list[int]:
        return [k.frame for k in self.keyframes if k.fallback]

    def at(self, frame: int) -> np.ndarray:
        """Transform of any frame: interpolated between the keyframes around it; before the
        first keyframe, the first one's; after the last, extrapolated from the last two."""
        if not self.keyframes:
            return np.eye(3)
        frames = [k.frame for k in self.keyframes]
        position = int(np.searchsorted(frames, frame, side="right")) - 1
        if position < 0:
            return self.keyframes[0].transform
        if position >= len(frames) - 1:
            if len(frames) < 2 or frame == frames[-1]:
                return self.keyframes[-1].transform
            # Past the last keyframe: carry on at the last pair's motion, for at most two
            # more keyframe gaps (the frames that arrive before the next keyframe is placed).
            before, after = self.keyframes[-2], self.keyframes[-1]
            fraction = min((frame - before.frame) / (after.frame - before.frame), 3.0)
            return interpolate_similarity(before.transform, after.transform, fraction)
        before, after = self.keyframes[position], self.keyframes[position + 1]
        fraction = (frame - before.frame) / (after.frame - before.frame)
        return interpolate_similarity(before.transform, after.transform, fraction)

    def centres(self, frame_wh: tuple[int, int]) -> np.ndarray:
        """Map position of every keyframe's centre (the camera path), ``(K, 2)``."""
        centre = np.array([[frame_wh[0] / 2, frame_wh[1] / 2]])
        if not self.keyframes:
            return np.zeros((0, 2))
        return np.array([transform_points(k.transform, centre)[0] for k in self.keyframes])

    def scale_drift(self) -> float:
        """Scale of the last keyframe relative to the first (1 = no drift)."""
        return similarity_params(self.keyframes[-1].transform)[0] if self.keyframes else 1.0


# --- the mosaic -----------------------------------------------------------------------------


def frame_corners(width: int, height: int) -> np.ndarray:
    return np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float64)


class MosaicCanvas:
    """A map that grows as frames are added, each pixel taken from the nearest frame centre.

    ``scale`` is canvas pixels per map pixel (map pixels are the first keyframe's pixels).
    The canvas grows in steps of ``margin`` pixels when a frame lands outside it; a frame that
    would make it larger than ``max_megapixels`` is refused (``add`` returns False), which only
    happens when the chain of transforms has gone badly wrong.
    """

    def __init__(self, scale: float = 1.0, margin: int = 256, max_megapixels: float = 40.0
                 ) -> None:
        self.scale = scale
        self.margin = margin
        self.max_pixels = max_megapixels * 1e6
        self.image: np.ndarray | None = None
        self.distance: np.ndarray | None = None
        self.origin = np.zeros(2)  # canvas position of map (0, 0)
        self.frames = 0
        self.refused = 0
        self.version = 0  # bumped whenever the canvas changes

    @property
    def size(self) -> tuple[int, int]:
        """``(width, height)`` of the canvas."""
        return (0, 0) if self.image is None else (self.image.shape[1], self.image.shape[0])

    def to_canvas(self, points_map: np.ndarray) -> np.ndarray:
        """Map coordinates ``(N, 2)`` to canvas pixels."""
        return np.asarray(points_map, dtype=np.float64).reshape(-1, 2) * self.scale + self.origin

    def canvas_transform(self, transform: np.ndarray) -> np.ndarray:
        """3x3 from frame pixels to canvas pixels for a frame-to-map ``transform``."""
        place = np.array([[self.scale, 0, self.origin[0]], [0, self.scale, self.origin[1]],
                          [0, 0, 1.0]])
        return place @ transform

    def _grow(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        width, height = self.size
        left = max(0, math.ceil(-x0) + self.margin) if x0 < 0 else 0
        top = max(0, math.ceil(-y0) + self.margin) if y0 < 0 else 0
        right = math.ceil(x1 - width) + self.margin if x1 > width else 0
        bottom = math.ceil(y1 - height) + self.margin if y1 > height else 0
        if not (left or top or right or bottom):
            return True
        new_w, new_h = width + left + right, height + top + bottom
        if new_w * new_h > self.max_pixels:
            return False
        image = np.zeros((new_h, new_w, 3), np.uint8)
        distance = np.full((new_h, new_w), np.inf, np.float32)
        if self.image is not None:
            image[top:top + height, left:left + width] = self.image
            distance[top:top + height, left:left + width] = self.distance
        self.image, self.distance = image, distance
        self.origin = self.origin + [left, top]
        return True

    def add(self, frame: np.ndarray, transform: np.ndarray) -> bool:
        """Paint ``frame`` (BGR) placed by its frame-to-map ``transform``."""
        height, width = frame.shape[:2]
        if self.image is None:
            self.image = np.zeros((0, 0, 3), np.uint8)
            self.distance = np.zeros((0, 0), np.float32)
        corners = transform_points(self.canvas_transform(transform), frame_corners(width, height))
        (x0, y0), (x1, y1) = corners.min(axis=0), corners.max(axis=0)
        if not self._grow(x0, y0, x1, y1):
            self.refused += 1
            return False
        placed = self.canvas_transform(transform)
        corners = transform_points(placed, frame_corners(width, height))
        cw, ch = self.size
        rx0, ry0 = max(0, math.floor(corners[:, 0].min())), max(0, math.floor(corners[:, 1].min()))
        rx1, ry1 = min(cw, math.ceil(corners[:, 0].max())), min(ch, math.ceil(corners[:, 1].max()))
        if rx1 <= rx0 or ry1 <= ry0:
            return False
        local = np.array([[1, 0, -rx0], [0, 1, -ry0], [0, 0, 1.0]]) @ placed
        size = (rx1 - rx0, ry1 - ry0)
        warped = cv2.warpAffine(frame, local[:2], size, flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
        inside = cv2.warpAffine(np.full((height, width), 255, np.uint8), local[:2], size,
                                flags=cv2.INTER_NEAREST, borderValue=0) > 0
        cx, cy = transform_points(local, [[width / 2, height / 2]])[0]
        ys = (np.arange(size[1], dtype=np.float32) - cy)[:, None]
        xs = (np.arange(size[0], dtype=np.float32) - cx)[None, :]
        distance = xs * xs + ys * ys  # squared: same order, no square root
        region = self.distance[ry0:ry1, rx0:rx1]
        better = inside & (distance < region)
        np.copyto(self.image[ry0:ry1, rx0:rx1], warped, where=better[..., None])
        np.copyto(region, distance, where=better)
        self.frames += 1
        self.version += 1
        return True

    def covered_box(self) -> tuple[int, int, int, int]:
        """``(x0, y0, x1, y1)`` of the painted part of the canvas."""
        if self.image is None or not np.isfinite(self.distance).any():
            return 0, 0, 0, 0
        painted = np.isfinite(self.distance)
        rows, cols = np.flatnonzero(painted.any(axis=1)), np.flatnonzero(painted.any(axis=0))
        return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1

    def painted(self) -> np.ndarray:
        """Boolean mask of the canvas pixels that show a frame."""
        return np.isfinite(self.distance) if self.distance is not None else np.zeros((0, 0), bool)


# --- objects on the map ---------------------------------------------------------------------


@dataclass
class TrackPoint:
    frame: int
    x: float
    y: float
    length: float
    """Long side of the box in image pixels."""
    class_id: int
    confidence: float
    whole: bool = True
    """False when the box touches the frame edge: the car is cut off, the box is short and
    its centre is off, so the point does not place the car if better ones exist."""


class TrackLog:
    """Tracked detections in image space, kept until the transforms are known."""

    def __init__(self) -> None:
        self.tracks: dict[int, list[TrackPoint]] = defaultdict(list)
        self.detections_per_frame: dict[int, int] = {}

    def add(self, frame: int, centres: np.ndarray, lengths: np.ndarray, track_ids: np.ndarray,
            class_ids: np.ndarray, confidences: np.ndarray | None = None,
            whole: np.ndarray | None = None) -> None:
        confidences = np.ones(len(track_ids)) if confidences is None else confidences
        whole = np.ones(len(track_ids), bool) if whole is None else whole
        for (x, y), length, tid, cid, conf, full in zip(
                np.asarray(centres).reshape(-1, 2), lengths, track_ids, class_ids, confidences,
                whole, strict=True):
            self.tracks[int(tid)].append(TrackPoint(frame, float(x), float(y), float(length),
                                                    int(cid), float(conf), bool(full)))

    def count_detections(self, frame: int, count: int) -> None:
        self.detections_per_frame[frame] = int(count)

    @property
    def detections_summed(self) -> int:
        """Detections summed over all frames: what counting frame by frame would report."""
        return sum(self.detections_per_frame.values())

    def on_map(self, transform_at: Callable[[int], np.ndarray]) -> dict[int, np.ndarray]:
        """Every track as an ``(n, 7)`` array: frame, map x, map y, length on the map, class,
        confidence, whole (1 or 0, see :attr:`TrackPoint.whole`)."""
        out = {}
        for tid, points in self.tracks.items():
            rows = []
            for p in points:
                matrix = transform_at(p.frame)
                (mx, my), = transform_points(matrix, [[p.x, p.y]])
                scale = math.sqrt(abs(np.linalg.det(matrix[:2, :2])))
                rows.append((p.frame, mx, my, p.length * scale, p.class_id, p.confidence,
                             float(p.whole)))
            out[tid] = np.array(rows, dtype=np.float64)
        return out


@dataclass
class MapObject:
    """A vehicle placed on the map."""

    kind: str
    """``parked`` (merged by map position) or ``moving`` (one per track; approximate)."""
    class_id: int
    x: float
    y: float
    track_ids: list[int]
    first_frame: int
    last_frame: int
    frames: int
    travelled: float
    """Largest distance of the object from its median map position, in map pixels."""
    path: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    id: int = 0


def _vote(points: np.ndarray) -> int:
    votes: dict[int, float] = defaultdict(float)
    for class_id, confidence in points[:, 4:6]:
        votes[int(class_id)] += float(confidence)
    return max(votes, key=votes.get)


MIN_WHOLE = 3
"""Sightings of a whole (uncut) box a track needs before only those place it on the map."""


def placing_points(track: np.ndarray) -> np.ndarray:
    """The rows of ``track`` that place it: its whole sightings when it has at least
    :data:`MIN_WHOLE` of them, otherwise all (a car that is never fully in view)."""
    if track.shape[1] > 6:
        whole = track[track[:, 6] > 0]
        if len(whole) >= MIN_WHOLE:
            return whole
    return track


def build_map_objects(tracks: Mapping[int, np.ndarray], *, min_frames: int = 8,
                      parked_travel: float = 0.5, merge_distance: float = 0.6,
                      max_overlap: int = 0) -> tuple[list[MapObject], float]:
    """Parked and moving vehicles from tracks on the map (see :meth:`TrackLog.on_map`).

    Distances are in vehicle lengths: the median length on the map of all kept tracks.

    * A track seen in fewer than ``min_frames`` frames is dropped (flicker).
    * Positions, lengths and travel come from :func:`placing_points`: a box cut off by the
      frame edge would make a parked car look as if it moved.
    * A track that stays within ``parked_travel`` lengths of its median position is parked.
      Parked tracks are merged into one object when their positions are within
      ``merge_distance`` lengths and they share at most ``max_overlap`` frames: the tracker
      lost the car and found it again. Two tracks seen in the same frames are two cars, however
      close (side by side in a car park).
    * Every other track is a moving vehicle, reported as it is. A moving car the tracker lost
      becomes two tracks, so their number is approximate.

    Returns ``(objects, median length)``: parked objects first, then moving ones, each list
    numbered from 1 in the order the vehicles were first seen (stable while the video plays).
    """
    kept = {tid: t for tid, t in tracks.items() if len(t) >= min_frames}
    if not kept:
        return [], 0.0
    placing = {tid: placing_points(t) for tid, t in kept.items()}
    length = float(np.median(np.concatenate([p[:, 3] for p in placing.values()])))
    length = max(length, 1e-6)
    parked_tracks, moving = [], []
    for tid, t in kept.items():
        centre = np.median(placing[tid][:, 1:3], axis=0)
        travel = float(np.max(np.linalg.norm(placing[tid][:, 1:3] - centre, axis=1)))
        entry = (tid, t, centre, travel)
        (parked_tracks if travel < parked_travel * length else moving).append(entry)

    groups: list[dict] = []
    for tid, t, centre, _ in sorted(parked_tracks, key=lambda e: (-len(e[1]), e[0])):
        frames = set(t[:, 0].astype(int))
        best, best_distance = None, merge_distance * length
        for group in groups:
            distance = float(np.linalg.norm(group["centre"] - centre))
            if distance < best_distance and len(group["frames"] & frames) <= max_overlap:
                best, best_distance = group, distance
        if best is None:
            groups.append({"ids": [tid], "points": [t], "placing": [placing[tid]],
                           "frames": frames, "centre": centre})
        else:
            best["ids"].append(tid)
            best["points"].append(t)
            best["placing"].append(placing[tid])
            best["frames"] |= frames
            best["centre"] = np.median(np.vstack(best["placing"])[:, 1:3], axis=0)

    parked = []
    for group in groups:
        points, place = np.vstack(group["points"]), np.vstack(group["placing"])
        centre = group["centre"]
        parked.append(MapObject(
            kind="parked", class_id=_vote(points), x=float(centre[0]), y=float(centre[1]),
            track_ids=sorted(group["ids"]), first_frame=int(points[:, 0].min()),
            last_frame=int(points[:, 0].max()), frames=len(group["frames"]),
            travelled=float(np.max(np.linalg.norm(place[:, 1:3] - centre, axis=1)))))
    movers = []
    for tid, t, _, travel in moving:
        order = np.argsort(t[:, 0])
        movers.append(MapObject(
            kind="moving", class_id=_vote(t), x=float(t[order[-1], 1]), y=float(t[order[-1], 2]),
            track_ids=[tid], first_frame=int(t[:, 0].min()), last_frame=int(t[:, 0].max()),
            frames=len(t), travelled=travel, path=t[order][:, 1:3]))
    parked.sort(key=lambda o: (o.first_frame, o.x, o.y))
    movers.sort(key=lambda o: (o.first_frame, o.track_ids[0]))
    for number, obj in enumerate(parked, 1):
        obj.id = number
    for number, obj in enumerate(movers, 1):
        obj.id = number
    return parked + movers, length


def inlier_stats(values: list[int]) -> dict:
    """Median, minimum and count of inlier numbers (``None`` when empty)."""
    if not values:
        return {"median": None, "min": None, "pairs": 0}
    return {"median": float(np.median(values)), "min": int(min(values)), "pairs": len(values)}
