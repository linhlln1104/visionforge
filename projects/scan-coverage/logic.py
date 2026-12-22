"""Measure angular spacing on a manually identified orbit of a static subject."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Orbit:
    positions: list[tuple[int, float]]
    start: float
    gap: float
    centre: np.ndarray
    basis: np.ndarray


class UnreliableOrbit(ValueError):
    """Insufficient evidence to report an angular gap."""


def selections(count, ring, added):
    """Photo IDs start at one. The first image anchors both reconstructions."""
    ids = set(range(1, count + 1))
    if len(ring) != len(set(ring)) or len(added) != len(set(added)):
        raise ValueError("Duplicate photo IDs")
    if not set(ring) <= ids or not set(added) <= ids or not added:
        raise ValueError("Choose valid one-based ring and additional photo IDs")
    before = ids - set(added)
    if 1 not in before.intersection(ring) or len(before.intersection(ring)) < 4:
        raise ValueError("Keep photo 1 and at least three more ring views in both sets")
    return before, ids


def largest_gap(degrees):
    ordered = np.sort(np.asarray(degrees) % 360)
    differences = np.diff(np.r_[ordered, ordered[0] + 360])
    i = np.argmax(differences)
    return float(ordered[i]), float(differences[i])


def measure(cameras, ring, track_count, central_count):
    """Each row gives the photo ID, camera centre and unit forward vector."""
    if central_count < 50 or central_count * 2 < track_count:
        raise UnreliableOrbit("Too few tracks on the central subject")
    cameras = sorted(cameras)
    ids = [row[0] for row in cameras]
    if not set(ring) <= set(ids) or len(set(ring)) < 4 or 1 not in ring:
        raise UnreliableOrbit("Missing required ring views")
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate camera ID")
    rows = np.asarray(cameras, dtype=float)
    c = rows[:, 1:4]
    f = rows[:, 4:]
    if (
        rows.shape[1] != 7
        or not np.isfinite(rows).all()
        or not np.allclose(np.linalg.norm(f, axis=1), 1, atol=1e-5)
    ):
        raise ValueError("Invalid camera pose")
    # Least-squares intersection of all viewing lines. Only the ring defines the plane.
    a = np.eye(3) - f[:, :, None] * f[:, None, :]
    if np.linalg.cond(a.sum(0)) > 1e8:
        raise UnreliableOrbit("Viewing rays are nearly parallel")
    centre = np.linalg.solve(a.sum(0), (a @ c[:, :, None]).sum(0)).ravel()
    low = np.isin(ids, list(ring))
    _, s, v = np.linalg.svd(c[low] - c[low].mean(0), full_matrices=False)
    if s[1] <= max(1e-6 * s[0], s[2] * 1.5):
        raise UnreliableOrbit("Ring plane is ambiguous")
    z = v[-1]
    if z @ (c.mean(0) - centre) < 0:
        z = -z
    x = c[ids.index(1)] - centre
    x -= (x @ z) * z
    if np.linalg.norm(x) < 1e-6 * s[0]:
        raise UnreliableOrbit("Anchor lies on the rotation axis")
    x /= np.linalg.norm(x)
    basis = np.column_stack([x, np.cross(z, x), z])
    t = (c[low] - centre) @ basis
    if np.min(np.linalg.norm(t[:, :2], axis=1)) < 1e-6 * s[0]:
        raise UnreliableOrbit("Camera lies on the rotation axis")
    az = np.rad2deg(np.arctan2(t[:, 1], t[:, 0])) % 360
    az[np.isclose(az, 360, rtol=0, atol=1e-8)] = 0
    start, gap = largest_gap(az)
    return Orbit(
        [(int(i), float(a)) for i, a in zip(rows[low, 0], az, strict=True)],
        start,
        gap,
        centre,
        basis,
    )
