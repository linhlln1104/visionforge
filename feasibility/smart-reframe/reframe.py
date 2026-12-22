"""Plan a vertical crop path from cached signals. Pure NumPy: no model and no reference label.

Positions are the crop centre as a fraction of the source width. Each frame gives every candidate
centre a score (how much of what matters the window would hold); dynamic programming then picks
one path per shot with a limited speed and a price for every move, and a Gaussian eases the moves.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

PERSON = 0
ANIMALS = tuple(range(14, 24))
VEHICLES = tuple(range(1, 9))
GRID = 161  # candidate crop centres


@dataclass(frozen=True)
class Params:
    """Tuned on development clips 001-100 only."""

    cut_change: float = 30.0  # HSV change that starts a new shot ...
    cut_ratio: float = 3.0  # ... when also this many times the change around it
    min_confidence: float = 0.2
    animal: float = 2.0  # class weights, relative to a person
    vehicle: float = 0.555
    other: float = 0.564
    size_power: float = 0.258  # weight grows with box area to this power
    moving_boost: float = 1.713  # extra weight for boxes that move against the background
    centre_pull: float = 0.459  # preference for windows centred on a box, not just inside it
    face: float = 0.453
    split_face: float = 2.0  # price for a window edge that runs through a face
    motion: float = 0.242
    saliency: float = 1.5
    centre: float = 0.922  # prior for the middle of the frame
    move_cost: float = 5.769  # score given up per full frame width travelled
    max_speed: float = 0.576  # frame widths per second
    ease_seconds: float = 0.2  # Gaussian sigma applied to the path
    still_range: float = 0.016  # a shot whose path spans less than this does not move at all


def load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def shot_starts(change: np.ndarray, params: Params, around: int = 8, shortest: int = 8) -> list:
    """First frame of every shot; a cut is a spike well above its neighbourhood."""
    starts = [0]
    for t in range(1, len(change)):
        near = np.r_[change[max(1, t - around) : t], change[t + 1 : t + 1 + around]]
        local = near.mean() if len(near) else 0.0
        is_cut = change[t] > params.cut_change and change[t] > params.cut_ratio * local
        if is_cut and t - starts[-1] >= shortest:
            starts.append(t)
    return starts


def crop_fraction(size: np.ndarray, aspect: float) -> float:
    """Crop width as a fraction of the source width, for a full-height crop of width:height."""
    width, height = float(size[0]), float(size[1])
    return min(1.0, height * aspect / width)


def grid(fraction: float) -> np.ndarray:
    return np.linspace(fraction / 2, 1 - fraction / 2, GRID)


def coverage(x1: np.ndarray, x2: np.ndarray, centres: np.ndarray, fraction: float, pull: float):
    """(boxes, centres) array: how well each window holds each box, 0 to 1."""
    low, high = centres - fraction / 2, centres + fraction / 2
    overlap = np.clip(np.minimum(x2[:, None], high) - np.maximum(x1[:, None], low), 0, None)
    held = overlap / np.minimum(x2 - x1, fraction).clip(1e-6)[:, None]
    middle = (x1 + x2)[:, None] / 2
    offset = np.abs(centres - middle) / ((x2 - x1)[:, None] / 2 + fraction / 2)
    return held.clip(0, 1) * (1 - pull * offset.clip(0, 1))


def class_weights(classes: np.ndarray, params: Params) -> np.ndarray:
    weights = np.full(len(classes), params.other)
    weights[np.isin(classes, VEHICLES)] = params.vehicle
    weights[np.isin(classes, ANIMALS)] = params.animal
    weights[classes == PERSON] = 1.0
    return weights


def box_weights(rows: np.ndarray, motion: np.ndarray, size: np.ndarray, params: Params):
    """Importance of each detection (rows of frame, x1, y1, x2, y2, confidence, class)."""
    width, height = float(size[0]), float(size[1])
    frame = rows[:, 0].astype(int)
    x1, y1, x2, y2, confidence, classes = rows[:, 1:].T
    area = (x2 - x1) * (y2 - y1) / (width * height)
    weights = confidence * class_weights(classes.astype(int), params)
    weights = weights * area.clip(1e-4, 1) ** params.size_power
    bins = motion.shape[1]
    first = (x1 / width * bins).astype(int).clip(0, bins - 1)
    last = np.maximum(np.ceil(x2 / width * bins).astype(int).clip(1, bins), first + 1)
    total = np.c_[np.zeros(len(motion)), motion.cumsum(axis=1)]
    inside = (total[frame, last] - total[frame, first]) / (last - first)
    against = (inside / (motion.mean(axis=1)[frame] + 1e-6)).clip(0, 3)
    return weights * (1 + params.moving_boost * against)


def window_share(profiles: np.ndarray, centres: np.ndarray, fraction: float) -> np.ndarray:
    """(frames, centres) share of each frame's column profile that falls inside each window."""
    frames, bins = profiles.shape
    total = profiles.sum(axis=1, keepdims=True)
    mass = np.c_[np.zeros(frames), profiles.cumsum(axis=1)] / np.where(total > 1e-6, total, np.inf)

    def at(positions: np.ndarray) -> np.ndarray:
        scaled = np.clip(positions * bins, 0, bins)
        low = np.minimum(scaled.astype(int), bins - 1)
        return mass[:, low] * (1 - (scaled - low)) + mass[:, low + 1] * (scaled - low)

    return at(centres + fraction / 2) - at(centres - fraction / 2)


def add_boxes(
    scores: np.ndarray, rows: np.ndarray, weights: np.ndarray, held: np.ndarray, floor: float
) -> None:
    """Add each frame's weighted mean coverage; `floor` keeps one weak box from counting fully."""
    if not len(rows):
        return
    frame = rows[:, 0].astype(int)
    frames, first = np.unique(frame, return_index=True)  # rows are sorted by frame
    summed = np.add.reduceat(weights[:, None] * held, first, axis=0)
    norm = np.maximum(np.add.reduceat(weights, first), floor)
    scores[frames] += summed / norm[:, None]


def frame_scores(signals: dict, fraction: float, params: Params) -> np.ndarray:
    """(frames, GRID) score of every candidate centre."""
    size = signals["size"]
    width = float(size[0])
    centres = grid(fraction)
    scores = np.tile(params.centre * (1 - 2 * np.abs(centres - 0.5)), (len(signals["change"]), 1))
    scores += params.motion * window_share(signals["motion"], centres, fraction)
    scores += params.saliency * window_share(signals["saliency"], centres, fraction)

    boxes = signals["boxes"]  # frame, x1, y1, x2, y2, confidence, class
    boxes = boxes[boxes[:, 5] >= params.min_confidence]
    held = coverage(
        boxes[:, 1] / width, boxes[:, 3] / width, centres, fraction, params.centre_pull
    )
    add_boxes(scores, boxes, box_weights(boxes, signals["motion"], size, params), held, 0.15)

    faces = signals["faces"]  # frame, x1, y1, x2, y2, score
    held = coverage(
        faces[:, 1] / width, faces[:, 3] / width, centres, fraction, params.centre_pull
    )
    weights = faces[:, 5] * np.sqrt((faces[:, 3] - faces[:, 1]).clip(0) / width)
    inside = coverage(faces[:, 1] / width, faces[:, 3] / width, centres, fraction, 0.0)
    halved = 4 * inside * (1 - inside)  # 1 when the edge runs through the middle of the face
    add_boxes(scores, faces, weights, params.face * held - params.split_face * halved, 0.1)
    return scores


def best_path(scores: np.ndarray, centres: np.ndarray, max_step: float, cost: float) -> np.ndarray:
    """Dynamic programming: maximise score minus cost times distance, with a speed limit."""
    spacing = centres[1] - centres[0]
    reach = max(1, int(max_step / spacing + 1e-9))  # never faster than asked, if possible
    moves = np.arange(-reach, reach + 1)
    states = np.arange(len(centres))
    previous = states[:, None] + moves  # (states, moves)
    valid = (previous >= 0) & (previous < len(centres))
    previous = previous.clip(0, len(centres) - 1)
    penalty = np.where(valid, cost * spacing * np.abs(moves), np.inf)
    total = scores[0].copy()
    back = np.zeros(scores.shape, dtype=np.int32)
    for t in range(1, len(scores)):
        candidates = total[previous] - penalty
        choice = candidates.argmax(axis=1)
        back[t] = previous[states, choice]
        total = candidates[states, choice] + scores[t]
    path = np.empty(len(scores), dtype=int)
    path[-1] = int(total.argmax())
    for t in range(len(scores) - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return centres[path]


def ease(path: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing that keeps flat stretches flat and the ends in place."""
    radius = int(3 * sigma)
    if radius < 1 or len(path) < 3:
        return path
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    padded = np.pad(path, radius, mode="edge")
    return np.convolve(padded, kernel / kernel.sum(), mode="valid")


def plan(signals: dict, aspect: float, params: Params) -> np.ndarray:
    """Crop centre of every frame."""
    fraction = crop_fraction(signals["size"], aspect)
    centres = grid(fraction)
    fps = float(signals["fps"])
    scores = frame_scores(signals, fraction, params)
    starts = shot_starts(signals["change"], params)
    out = np.empty(len(scores))
    for a, b in zip(starts, [*starts[1:], len(scores)], strict=True):
        path = best_path(scores[a:b], centres, params.max_speed / fps, params.move_cost)
        if np.ptp(path) <= params.still_range:
            path = np.full(len(path), np.median(path))
        out[a:b] = ease(path, params.ease_seconds * fps)
    return out


def centre_crop(signals: dict) -> np.ndarray:
    """Baseline B1: never move."""
    return np.full(len(signals["change"]), 0.5)


def follow_detector(signals: dict, aspect: float, params: Params) -> np.ndarray:
    """Baseline B2: every frame, centre the heaviest detection. No smoothing, no memory."""
    size, frames = signals["size"], len(signals["change"])
    fraction = crop_fraction(size, aspect)
    boxes = signals["boxes"]
    boxes = boxes[boxes[:, 5] >= params.min_confidence]
    weights = box_weights(boxes, np.zeros_like(signals["motion"]), size, params)
    out = np.full(frames, 0.5)
    order = np.lexsort((weights, boxes[:, 0]))  # by frame, then lightest first
    for row in boxes[order]:  # the heaviest box of a frame is written last
        out[int(row[0])] = (row[1] + row[3]) / 2 / float(size[0])
    return out.clip(fraction / 2, 1 - fraction / 2)


def crop_boxes(path: np.ndarray, size: np.ndarray, aspect: float) -> np.ndarray:
    """(frames, 4) pixel boxes x1, y1, x2, y2 in the annotation format of RetargetVid."""
    width, height = int(size[0]), int(size[1])
    crop = min(width, int(round(height * aspect)))
    left = np.round(path * width - crop / 2).astype(int).clip(0, width - crop)
    return np.stack([left, np.zeros_like(left), left + crop, np.full_like(left, height)], axis=1)
