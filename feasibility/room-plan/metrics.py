"""Wall matching and error measures. Plain geometry, tested in test_metrics.py."""

import numpy as np

MAIN = 1.0  # walls at least this long are scored, metres
MAX_ANGLE = 15.0  # degrees between a reference wall and its match
MAX_OFFSET = 0.4  # metres from the reference wall's middle to the matched line
MIN_OVERLAP = 0.5  # share of the reference wall covered by its match


def edges(corners: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Edges of a closed polygon."""
    return list(zip(corners, np.roll(corners, -1, axis=0), strict=True))


def area(corners: np.ndarray) -> float:
    """Area of a simple polygon."""
    nxt = np.roll(corners, -1, axis=0)
    return float(0.5 * abs((corners[:, 0] * nxt[:, 1] - nxt[:, 0] * corners[:, 1]).sum()))


def match(reference: np.ndarray, estimate: np.ndarray) -> tuple[list[tuple[int, int]], int]:
    """Pair main reference walls with estimated edges one to one, largest overlap first.

    Both polygons must be in the same frame. Returns the pairs and the number of main walls.
    """
    candidates, main = [], 0
    for i, (p, q) in enumerate(edges(reference)):
        length = np.linalg.norm(q - p)
        if length < MAIN:
            continue
        main += 1
        along = (q - p) / length
        middle = (p + q) / 2
        for j, (a, b) in enumerate(edges(estimate)):
            size = np.linalg.norm(b - a)
            if size < 1e-6:
                continue
            direction = (b - a) / size
            if abs(direction @ along) < np.cos(np.radians(MAX_ANGLE)):
                continue
            offset = (middle - a) - ((middle - a) @ direction) * direction
            ends = sorted([(a - p) @ along, (b - p) @ along])
            overlap = min(ends[1], length) - max(ends[0], 0.0)
            if np.linalg.norm(offset) <= MAX_OFFSET and overlap >= MIN_OVERLAP * length:
                candidates.append((overlap, -float(np.linalg.norm(offset)), i, j))
    pairs, used_ref, used_est = [], set(), set()
    for _, _, i, j in sorted(candidates, reverse=True):
        if i not in used_ref and j not in used_est:
            pairs.append((i, j))
            used_ref.add(i)
            used_est.add(j)
    return sorted(pairs), main


def relative(estimate, truth) -> np.ndarray:
    """Absolute relative error."""
    return np.abs(np.asarray(estimate, float) - truth) / truth


def summarise(
    truth: np.ndarray, estimate: np.ndarray, area_truth: float, area_estimate: float, fit: float
) -> dict:
    """Errors of matched walls and floor area.

    raw: as predicted. shape: after the one scale factor `fit` that best lays the whole 3D cloud
    onto the scan. known: after scaling by one true length, the longest matched wall, which is
    then left out of the score.
    """
    result = {
        "raw": relative(estimate, truth),
        "shape": relative(fit * estimate, truth),
        "area_raw": float(relative(area_estimate, area_truth)),
        "area_shape": float(relative(fit**2 * area_estimate, area_truth)),
        "known": np.array([]),
        "known_every_choice": np.array([]),
        "area_known": float("nan"),
    }
    if len(truth):
        given = int(np.argmax(truth))
        factor = truth[given] / estimate[given]
        rest = np.arange(len(truth)) != given
        result["known"] = relative(factor * estimate[rest], truth[rest])
        result["area_known"] = float(relative(factor**2 * area_estimate, area_truth))
        choices = [
            relative(truth[g] / estimate[g] * np.delete(estimate, g), np.delete(truth, g))
            for g in range(len(truth))
        ]
        result["known_every_choice"] = np.concatenate(choices)
    return result
