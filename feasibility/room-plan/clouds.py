"""Point-cloud helpers shared by the reference and the scoring: loading and registration."""

from functools import cache

import numpy as np
from rooms import DATA
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

PLY_TYPES = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4"}
CELL = 0.05  # metres per cell of the coarse search


def read_mesh(path) -> np.ndarray:
    """Vertex positions of a binary little-endian PLY."""
    raw = path.read_bytes()
    body = raw.index(b"end_header\n") + 11
    count, element, fields = 0, None, []
    for line in raw[:body].decode().splitlines():
        words = line.split()
        if words[:1] == ["element"]:
            element = words[1]
            count = int(words[2]) if element == "vertex" else count
        elif words[:1] == ["property"] and element == "vertex":
            fields.append((words[2], PLY_TYPES[words[1]]))
    vertices = np.frombuffer(raw, np.dtype(fields), count, body)
    return np.stack([vertices["x"], vertices["y"], vertices["z"]], 1).astype(float)


def voxel(points: np.ndarray, size: float) -> np.ndarray:
    """One point per occupied voxel."""
    _, keep = np.unique(np.floor(points / size).astype(np.int64), axis=0, return_index=True)
    return points[np.sort(keep)]


@cache
def laser(visit: str) -> np.ndarray:
    """All FARO points of a venue, floor of the scanned storey at z = 0, 2 cm voxels."""
    clouds, scanners = [], []
    for path in sorted((DATA / visit).glob("scan_*.npz")):
        with np.load(path) as data:
            clouds.append(data["xyz"])
            scanners.append(data["origin"])
    xyz = np.concatenate(clouds)
    anchor = np.mean(scanners, axis=0)
    xyz = xyz - [anchor[0], anchor[1], 0]
    xyz[:, 2] -= floor_height(xyz, anchor[2])
    return voxel(xyz, 0.02)


def floor_height(xyz: np.ndarray, scanner_z: float) -> float:
    """Strongest horizontal layer between 2.2 m and 0.7 m below the scanner."""
    z = xyz[:, 2]
    band = z[(z > scanner_z - 2.2) & (z < scanner_z - 0.7)]
    counts, edges = np.histogram(band, np.arange(band.min(), band.max() + 0.02, 0.01))
    best = np.argmax(counts)
    return float(edges[best] + 0.005)


def lowest_layer(z: np.ndarray) -> float:
    """Lowest well-populated horizontal layer of a single-room cloud (its floor)."""
    counts, edges = np.histogram(z, np.arange(np.percentile(z, 0.1), np.percentile(z, 60), 0.02))
    strong = np.flatnonzero(counts > 0.25 * counts.max())
    first = strong[0]
    best = first + np.argmax(counts[first : first + 8])
    return float(edges[best] + 0.01)


def occupancy(xy: np.ndarray, low: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Binary grid of the cells that hold a point."""
    index = np.floor((xy - low) / CELL).astype(int)
    index = index[((index >= 0) & (index < shape)).all(1)]
    grid = np.zeros(shape, np.float32)
    grid[index[:, 0], index[:, 1]] = 1
    return grid


def rotation_z(angle: float) -> np.ndarray:
    """Rotation about the vertical axis."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def umeyama(source: np.ndarray, target: np.ndarray, with_scale: bool):
    """Least-squares similarity (scale, rotation, translation) from source to target."""
    ms, mt = source.mean(0), target.mean(0)
    s, t = source - ms, target - mt
    u, d, vt = np.linalg.svd(t.T @ s / len(s))
    sign = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    rotation = u @ sign @ vt
    scale = np.trace(np.diag(d) @ sign) / s.var(0).sum() if with_scale else 1.0
    return float(scale), rotation, mt - scale * rotation @ ms


def register(source: np.ndarray, target: np.ndarray, scales=(1.0,)) -> dict:
    """Similarity that lays a z-up, floor-at-zero cloud onto the laser cloud.

    A yaw, scale and shift search on top-view grids of wall-height points is followed by trimmed
    ICP. The scale stays fixed when only one candidate is given.
    """
    rng = np.random.default_rng(0)

    def band(cloud: np.ndarray) -> np.ndarray:
        return cloud[(cloud[:, 2] > 0.3) & (cloud[:, 2] < 2.2)]

    wall = band(target)
    low = wall[:, :2].min(0) - 1
    shape = tuple(np.ceil((wall[:, :2].max(0) + 1 - low) / CELL).astype(int))
    reference = fftconvolve(occupancy(wall[:, :2], low, shape), np.ones((3, 3)), mode="same")
    reference = np.minimum(reference, 1) - 0.05
    moving = band(source)
    moving = moving[rng.choice(len(moving), min(len(moving), 30000), replace=False)]
    centre = np.median(moving, axis=0) * [1, 1, 0]
    best = (-np.inf,)
    for scale in scales:
        scaled = (moving - centre) * scale
        for angle in np.radians(np.arange(0, 360, 2)):
            turned = scaled @ rotation_z(angle).T
            corner = turned[:, :2].min(0)
            size = tuple(np.ceil((turned[:, :2].max(0) - corner) / CELL).astype(int) + 1)
            template = occupancy(turned[:, :2], corner, size)
            score = fftconvolve(reference, template[::-1, ::-1], mode="full")
            peak = np.unravel_index(np.argmax(score), score.shape)
            value = score[peak] / template.sum()
            if value > best[0]:
                cell = np.array(peak) - np.array(size) + 1
                shift = low + cell * CELL - corner
                best = (value, scale, angle, shift)
    _, scale, angle, shift = best
    rotation = rotation_z(angle)
    translation = np.array([*shift, 0]) - scale * rotation @ centre

    tree = cKDTree(target)
    sample = source[rng.choice(len(source), min(len(source), 20000), replace=False)]
    free = len(scales) > 1
    for limit in np.r_[np.linspace(0.3, 0.06, 30), np.full(20, 0.06)]:
        moved = scale * sample @ rotation.T + translation
        distance, index = tree.query(moved, distance_upper_bound=limit)
        close = np.isfinite(distance)
        close &= distance <= np.quantile(distance[close], 0.8)
        scale_new, rotation, translation = umeyama(sample[close], target[index[close]], free)
        scale = scale_new if free else scale
    distance, _ = tree.query(scale * sample @ rotation.T + translation)
    return {
        "scale": float(scale),
        "rotation": rotation,
        "translation": translation,
        "median_distance": float(np.median(distance)),
        "within_10cm": float((distance < 0.1).mean()),
    }


def transform(points: np.ndarray, pose: dict) -> np.ndarray:
    """Apply a similarity returned by register."""
    return pose["scale"] * points @ pose["rotation"].T + pose["translation"]
