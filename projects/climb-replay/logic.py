"""Offline hand proximity. Coordinates are pixels, frame intervals include both ends."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Cue:
    hand: str
    hold: int
    first: int
    last: int


@dataclass(frozen=True)
class Route:
    centers: np.ndarray
    ids: np.ndarray
    x_range: tuple[float, float]


def parse_route(data, width, height):
    """Support The Way Up boxes, or hand locations as a list of pixel pairs."""
    try:
        if isinstance(data, list):
            points = data
            ids = np.arange(1, len(points) + 1)
            enabled = np.ones(len(points), dtype=bool)
        else:
            holds = data["holds"]
            ids = np.arange(len(holds))
            flags = [h["isFoothold"] for h in holds]
            if not all(isinstance(f, bool) for f in flags):
                raise ValueError
            enabled = ~np.asarray(flags, dtype=bool)
            points = [
                [(h["topLeftCorner"][c] + h["bottomRightCorner"][c]) / 2 for c in "xy"]
                for h in holds
            ]
        centers = np.asarray(points, dtype=float)
        if centers.shape != (len(points), 2) or not 1 <= enabled.sum() <= 100:
            raise ValueError
        if not np.all((centers >= 0) & (centers < (width, height))):
            raise ValueError
        if len(np.unique(centers[enabled], axis=0)) != enabled.sum():
            raise ValueError
    except (ValueError, TypeError, KeyError, OverflowError, IndexError) as exc:
        raise ValueError(
            f"Mark 1 to 100 distinct hand holds inside {width} x {height} "
            "using [x, y] pairs or a The Way Up route."
        ) from exc
    return Route(centers[enabled], ids[enabled], (centers[:, 0].min(), centers[:, 0].max()))


def climber(boxes, scores, joints, route, height):
    """Choose the strongest full-size person near the route. Missing joints score zero."""
    if len(boxes):
        if joints is None or joints.shape != (len(boxes), 17, 3):
            raise ValueError("Expected 17 COCO pose joints with x, y and confidence")
        x = (boxes[:, 0] + boxes[:, 2]) / 2
        scale = height / 1280
        left, right = route.x_range
        nearby = (left - 90 * scale < x) & (x < right + 90 * scale)
        strengths = (boxes[:, 3] - boxes[:, 1]) * scores * nearby
        who = int(strengths.argmax())
        if strengths[who] > 65 * scale:
            return joints[who, 7:11].astype(float)
    return np.zeros((4, 3))


def _decode(evidence, ids):
    """Best path with explicit unknown state and a cost for changing holds."""
    n, k = evidence.shape
    costs = np.full((k, k), 3.5 * 1.6)
    costs[0, :] = costs[:, 0] = 3.5
    np.fill_diagonal(costs, 0)
    scores = np.zeros(k)
    best = np.empty((n, k), dtype=int)
    for i, e in enumerate(evidence):
        paths = scores[:, None] - costs
        best[i] = np.argmax(paths, axis=0)
        scores = np.max(paths, axis=0) + e
    labels = np.empty(n, dtype=int)
    state = int(scores.argmax())
    for i in reversed(range(n)):
        labels[i] = ids[state]
        state = best[i, state]
    return labels


def infer(route, arms, height, fps=25):
    return infer_with_review(route, arms, height, fps)[0]


def infer_with_review(route, arms, height, fps):
    """Keep wrist cues and flag any extra frames from elbow-supported recovery."""
    if not len(arms):
        return np.empty((0, 2), dtype=int), np.empty((0, 2), dtype=bool)
    scale = 1280 / height
    centers = route.centers * scale
    wrist = arms[:, 2:, :2] * scale
    conf = arms[:, 2:, 2]
    extension = wrist - arms[:, :2, :2] * scale
    norm = np.maximum(np.linalg.norm(extension, axis=-1), 1)
    reach = np.minimum(0.1, 10 / norm) * (arms[:, :2, 2] >= 0.2)
    estimated = wrist + extension * reach[:, :, None]
    dist = np.linalg.norm(estimated[:, :, None, :] - centers, axis=-1)
    reliability = np.clip(conf / 0.50, 0.12, 1)
    loss = np.minimum(0.92, dist**2 / (2 * 23.0**2))
    evidence = reliability[:, :, None] * (0.65 - loss) - 0.02
    # Both hands can share a hold.
    shared = (
        (dist[:, ::-1, :] < 16)
        & (dist < 50)
        & (np.abs(estimated[:, :, 1, None] - centers[:, 1]) < 20)
    )
    evidence += shared * 0.38
    evidence[conf < 0.05] = -0.05

    def decode(scores):
        emission = np.concatenate((np.zeros_like(scores[:, :, :1]), scores), axis=2)
        ids = np.r_[-1, route.ids]
        return np.stack([_decode(emission[:, i], ids) for i in range(2)], axis=1)

    states = decode(evidence)
    # An occluded wrist can drift from the hold while the elbow stays close.
    # Never replace an existing assignment or use the elbow alone to infer a grip.
    elbow_dist = np.linalg.norm(arms[:, :2, None, :2] * scale - centers, axis=-1)
    supported = (
        (elbow_dist < 46) & (arms[:, :2, 2, None] >= 0.2) & (dist < 52) & (conf[:, :, None] >= 0.05)
    )
    candidates = np.where(states < 0, decode(evidence + 0.25 * supported), -1)
    review = np.zeros_like(states, dtype=bool)
    for cue in segments(candidates):
        span = slice(cue.first, cue.last + 1)
        side = int(cue.hand == "R")
        hold = np.flatnonzero(route.ids == cue.hold)[0]
        # A single weak tail can double the duration of an otherwise good cue.
        # Recover a distinct cue or bridge the same hold on both sides only.
        before = cue.first > 0 and states[cue.first - 1, side] == cue.hold
        after = cue.last + 1 < len(states) and states[cue.last + 1, side] == cue.hold
        if before != after:
            continue
        if cue.last - cue.first + 1 >= fps and supported[span, side, hold].mean() > 0.5:
            states[span, side] = cue.hold
            review[span, side] = True
    return states, review


def segments(states):
    """Return individual hand intervals in time order without merging shared holds."""
    out = []
    for n, hand in enumerate(("L", "R")):
        arr = states[:, n]
        if not len(arr):
            continue
        borders = np.r_[0, np.nonzero(np.diff(arr))[0] + 1, len(arr)]
        for i, j in zip(borders[:-1], borders[1:], strict=True):
            if arr[i] >= 0:
                out.append(Cue(hand, int(arr[i]), int(i), int(j) - 1))
    return sorted(out, key=lambda e: e.first)
