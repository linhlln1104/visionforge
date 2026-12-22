"""Geometry of a section of a unit cube. No camera, detector or weights required."""

import itertools

import numpy as np

POINTS = np.array(list(itertools.product([0.0, 1.0], repeat=3)))
EDGES = [(i, j) for i in range(8) for j in range(i) if (i ^ j) in (1, 2, 4)]


def cut(level, normal=(1, 1, 1)):
    """Intersect the unit cube with n dot p = level. Return cyclic 3D and planar vertices."""
    n = np.array(normal, dtype=float)
    if n.shape != (3,) or not np.isfinite(n).all() or not np.linalg.norm(n):
        raise ValueError("A plane needs a nonzero normal.")
    if not np.isfinite(level):
        raise ValueError("Plane level must be finite.")
    signed = POINTS @ n - level
    hits = list(POINTS[np.abs(signed) < 1e-10])
    for i, j in EDGES:
        if signed[i] * signed[j] < 0:
            t = signed[i] / (signed[i] - signed[j])
            hits.append(POINTS[i] + t * (POINTS[j] - POINTS[i]))
    p = np.unique(np.round(hits, 10).reshape(-1, 3), axis=0)
    if not len(p):
        return p, np.empty((0, 2))
    n /= np.linalg.norm(n)
    u = np.cross(n, np.eye(3)[np.abs(n).argmin()])
    u /= np.linalg.norm(u)
    uv = (p - p.mean(axis=0)) @ np.stack((u, np.cross(n, u)), axis=1)
    order = np.arctan2(uv[:, 1], uv[:, 0]).argsort()
    return p[order], uv[order]


def area(planar):
    """Shoelace area in square cube-edge units."""
    x, y = planar.T
    return float(abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2)


def sweep(seconds, period):
    """Move from d=0.45 to 2.55 and back. Align the centre with the two quarter points."""
    return float(1.5 - 1.05 * np.cos(2 * np.pi * seconds / period))


def status(anchored, delta):
    if not anchored:
        return "lost"
    return "unstable" if delta is not None and delta > 30 else "tracked"
