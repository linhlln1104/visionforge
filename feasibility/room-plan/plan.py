"""Floor plan from a cached MapAnything run: gravity, floor, wall lines, closed polygon.

Classical geometry only. Nothing here reads the laser scan or the mesh.
"""

from dataclasses import dataclass
from functools import cache, cached_property

import cv2
import numpy as np

CELL = 0.03  # metres per cell of the evidence grid


@dataclass(frozen=True)
class Params:
    """Settings tuned on the development rooms, then frozen."""

    keep_confidence: float = 0.6  # fraction of valid points kept, most confident first
    wall_from: float = 0.5  # lowest height used for wall lines, metres above the floor
    min_wall_area: float = 0.6  # square metres of vertical surface needed for a wall line
    line_gap: float = 0.25  # closer wall lines are merged, metres
    inside: float = 0.3  # covered fraction for a cell of the line grid to be inside the room
    min_edge: float = 0.35  # shorter jogs are removed, metres
    open_width: float = 1.3  # seen areas joined by a narrower neck (a doorway) are cut apart
    trim: float = 0.5  # percentile trimmed by the baseline rectangle


@dataclass(eq=False)
class Cloud:
    """Points and unit normals in a z-up frame with the floor at 0 and walls along x and y."""

    points: np.ndarray
    normals: np.ndarray
    colours: np.ndarray
    cameras: np.ndarray
    view: np.ndarray
    ceiling: float

    @cached_property
    def seen(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Grid origin, far corner and the evidence grid; they depend on the cloud only."""
        xy, cameras = self.points[:, :2], self.cameras[:, :2]
        low = np.minimum(np.percentile(xy, 0.5, axis=0), cameras.min(0)) - 0.1
        high = np.maximum(np.percentile(xy, 99.5, axis=0), cameras.max(0)) + 0.1
        shape = tuple(np.ceil((high - low) / CELL).astype(int))
        return low, high, evidence(self, low, shape)


def normals_of(grid: np.ndarray, mask: np.ndarray, camera: np.ndarray):
    """Normals of one point map, turned towards its camera, and where they are trustworthy."""
    dx = grid[1:-1, 2:] - grid[1:-1, :-2]
    dy = grid[2:, 1:-1] - grid[:-2, 1:-1]
    normal = np.cross(dx, dy)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-9
    towards = camera - grid[1:-1, 1:-1]
    normal *= np.sign((normal * towards).sum(-1, keepdims=True))
    good = mask[1:-1, 1:-1] & mask[1:-1, 2:] & mask[1:-1, :-2] & mask[2:, 1:-1] & mask[:-2, 1:-1]
    return normal, good


def gravity(normals: np.ndarray, poses: np.ndarray) -> np.ndarray:
    """Up direction: from upright cameras, refined on floor, ceiling and wall normals."""
    up = -poses[:, :3, 1].mean(0)
    up /= np.linalg.norm(up)
    for degrees in (30, 20, 12, 8, 8, 8):
        dot = normals @ up
        flat = normals[np.abs(dot) > np.cos(np.radians(degrees))]
        walls = normals[np.abs(dot) < np.sin(np.radians(degrees))]
        scatter = walls.T @ walls / len(walls) - flat.T @ flat / len(flat)
        refined = np.linalg.eigh(scatter)[1][:, 0]
        up = refined * np.sign(refined @ up)
    return up


def layer(z: np.ndarray, top: bool) -> float:
    """Outermost well-populated horizontal layer: the floor, or with top=True the ceiling."""
    values = -z if top else z
    edges = np.arange(values.min(), values.max() + 0.04, 0.02)
    counts, edges = np.histogram(values, edges)
    counts = np.convolve(counts, np.ones(3) / 3, mode="same")
    first = np.flatnonzero(counts > 0.2 * counts.max())[0]
    best = first + np.argmax(counts[first : first + 8])
    height = float(edges[best] + 0.01)
    return -height if top else height


def load_cloud(path, params: Params) -> Cloud:
    """Read a cached run and bring it into the floor frame."""
    with np.load(path) as data:
        grids = data["points"].astype(np.float32)
        masks = data["mask"]
        confidence = data["confidence"].astype(np.float32)
        rgb = data["rgb"]
        poses = data["poses"]
    masks = masks & (confidence >= np.quantile(confidence[masks], 1 - params.keep_confidence))
    points, normals, colours, views = [], [], [], []
    for index, (grid, mask) in enumerate(zip(grids, masks, strict=True)):
        normal, good = normals_of(grid, mask, poses[index, :3, 3])
        points.append(grid[1:-1, 1:-1][good])
        normals.append(normal[good])
        colours.append(rgb[index, 1:-1, 1:-1][good])
        views.append(np.full(good.sum(), index, np.int16))
    points, normals = np.concatenate(points), np.concatenate(normals)
    colours, views = np.concatenate(colours), np.concatenate(views)

    up = gravity(normals[::7], poses)
    side = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0])
    side /= np.linalg.norm(side)
    basis = np.stack([side, np.cross(up, side), up])
    points, normals = points @ basis.T, normals @ basis.T
    cameras = poses[:, :3, 3] @ basis.T

    vertical = np.abs(normals[:, 2]) < 0.3
    angle = np.arctan2(normals[vertical, 1], normals[vertical, 0])
    yaw = np.angle(np.exp(4j * angle).mean()) / 4  # dominant wall direction, modulo 90 degrees
    turn = np.array([[np.cos(yaw), np.sin(yaw), 0], [-np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    points, normals, cameras = points @ turn.T, normals @ turn.T, cameras @ turn.T

    facing_up = points[normals[:, 2] > 0.9, 2]
    floor = layer(facing_up if len(facing_up) > 1000 else points[:, 2], top=False)
    points[:, 2] -= floor
    cameras[:, 2] -= floor
    facing_down = points[(normals[:, 2] < -0.9) & (points[:, 2] > 1.8), 2]
    ceiling = (
        layer(facing_down, top=True)
        if len(facing_down) > 1000
        else float(np.percentile(points[:, 2], 99))
    )
    return Cloud(points, normals, colours, cameras, views, ceiling)


def evidence(cloud: Cloud, low: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Top-view grid of cells seen to be inside: floor, ceiling and camera-to-surface rays."""
    grid = np.zeros(shape, np.uint8)
    z = cloud.points[:, 2]
    horizontal = (np.abs(cloud.normals[:, 2]) > 0.9) & ((z < 0.1) | (z > cloud.ceiling - 0.15))
    cells = np.floor((cloud.points[horizontal, :2] - low) / CELL).astype(int)
    cells = cells[((cells >= 0) & (cells < shape)).all(1)]
    grid[cells[:, 0], cells[:, 1]] = 1
    for index, camera in enumerate(cloud.cameras):
        mine = np.flatnonzero((cloud.view == index) & (z > 0.3))[::40]
        ends = np.floor((cloud.points[mine, :2] - low) / CELL).astype(int)
        start = np.floor((camera[:2] - low) / CELL).astype(int)
        # Rays stop just short of the surface so that they do not leak past it.
        ends = np.round(start + (ends - start) * 0.97).astype(int)
        for end in ends:
            cv2.line(grid, (int(start[1]), int(start[0])), (int(end[1]), int(end[0])), 1, 1)
    return cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def main_room(seen: np.ndarray, cameras: np.ndarray, width: float) -> np.ndarray:
    """Cut the seen area at necks narrower than width and keep the part the camera was in most.

    cameras are (row, column) cells of the grid.
    """
    if width <= 0:
        return seen
    size = int(round(width / CELL)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    opened = cv2.morphologyEx(seen, cv2.MORPH_OPEN, kernel)
    count, labels = cv2.connectedComponents(opened)
    if count < 2:
        return seen
    inside = cameras[((cameras >= 0) & (cameras < seen.shape)).all(1)]
    votes = np.bincount(labels[inside[:, 0], inside[:, 1]], minlength=count)[1:]
    areas = np.bincount(labels.ravel(), minlength=count)[1:]
    best = np.lexsort((areas, votes))[-1] + 1
    return (labels == best).astype(np.uint8)


@cache
def wall_area(cloud: Cloud, axis: int, wall_from: float):
    """Surface facing one axis, binned along it: points used, first bin and area per bin."""
    z = cloud.points[:, 2]
    keep = (np.abs(cloud.normals[:, axis]) > 0.9) & (z > wall_from) & (z < cloud.ceiling)
    points = cloud.points[keep]
    if len(points) < 100:
        return points, 0, np.zeros(0)
    across = points[:, 1 - axis]
    voxels = np.stack([points[:, axis] // 0.04, across // 0.08, points[:, 2] // 0.08], 1)
    voxels = np.unique(voxels.astype(np.int64), axis=0)
    first = voxels[:, 0].min()
    counts = np.bincount(voxels[:, 0] - first).astype(float)
    return points, first, np.convolve(counts, np.ones(3), mode="same") * 0.08 * 0.08


def wall_lines(cloud: Cloud, axis: int, params: Params) -> list[float]:
    """Coordinates along one axis that hold enough vertical surface facing that axis."""
    points, first, area = wall_area(cloud, axis, params.wall_from)
    lines: list[float] = []
    for bin_index in np.argsort(-area, kind="stable"):
        if area[bin_index] < params.min_wall_area:
            break
        position = (first + bin_index + 0.5) * 0.04
        if all(abs(position - other) >= params.line_gap for other in lines):
            near = points[np.abs(points[:, axis] - position) < 0.05, axis]
            lines.append(float(np.median(near)) if len(near) else float(position))
    return sorted(lines)


def cross2(a: np.ndarray, b: np.ndarray) -> float:
    """z component of the cross product of two plane vectors."""
    return float(a[0] * b[1] - a[1] * b[0])


def simplify(corners: np.ndarray, min_edge: float) -> np.ndarray:
    """Remove short jogs and collinear vertices from a rectilinear polygon."""
    corners = corners.astype(float).copy()
    while True:
        count = len(corners)
        for i in range(count):
            a, b, c = corners[i - 1], corners[i], corners[(i + 1) % count]
            if np.allclose(a, b) or abs(cross2(b - a, c - b)) < 1e-9:
                corners = np.delete(corners, i, axis=0)
                break
        else:
            lengths = np.linalg.norm(np.roll(corners, -1, 0) - corners, axis=1)
            short = int(np.argmin(lengths))
            if lengths[short] >= min_edge or count <= 4:
                return corners
            i, j = short, (short + 1) % count
            previous, following = (i - 1) % count, (j + 1) % count
            axis = int(np.argmax(np.abs(corners[j] - corners[i])))
            # The two edges beside the jog are parallel; move the shorter onto the longer.
            if lengths[previous] >= lengths[j]:
                corners[[j, following], axis] = corners[i, axis]
            else:
                corners[[previous, i], axis] = corners[j, axis]


def polygon(cloud: Cloud, params: Params) -> np.ndarray:
    """Closed rectilinear room outline as (N, 2) corners in metres."""
    low, high, seen = cloud.seen
    cameras = np.floor((cloud.cameras[:, :2] - low) / CELL).astype(int)
    seen = main_room(seen, cameras, params.open_width)
    shape = seen.shape
    used = np.argwhere(seen)
    near, far = (low + used.min(0) * CELL, low + used.max(0) * CELL) if len(used) else (low, high)
    edges = []
    for axis in (0, 1):
        outer = [near[axis], far[axis]]
        lines = wall_lines(cloud, axis, params)
        lines = [v for v in lines if outer[0] - 0.3 < v < outer[1] + 0.3]
        lines += [v for v in outer if all(abs(v - line) >= params.line_gap for line in lines)]
        edges.append(sorted(lines))
    xs, ys = edges
    index = [
        np.clip(np.round((np.array(v) - low[a]) / CELL).astype(int), 0, shape[a])
        for a, v in enumerate(edges)
    ]
    cells = np.zeros((len(xs) - 1, len(ys) - 1), bool)
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            block = seen[index[0][i] : index[0][i + 1], index[1][j] : index[1][j + 1]]
            cells[i, j] = block.size > 0 and block.mean() >= params.inside

    # Draw the inside cells on a doubled lattice so that the outline follows the wall lines.
    lattice = np.zeros((2 * cells.shape[0] + 1, 2 * cells.shape[1] + 1), np.uint8)
    for i, j in zip(*np.nonzero(cells), strict=True):
        lattice[2 * i : 2 * i + 3, 2 * j : 2 * j + 3] = 1
    fine = np.kron(lattice, np.ones((3, 3), np.uint8))
    contours = cv2.findContours(fine, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return rectangle(cloud, params)
    area_of = lambda c: cv2.contourArea(to_metres(c, xs, ys).astype(np.float32))  # noqa: E731
    best = max(contours, key=area_of)
    return simplify(to_metres(best, xs, ys), params.min_edge)


def to_metres(contour: np.ndarray, xs: list[float], ys: list[float]) -> np.ndarray:
    """Map contour pixels of the tripled lattice back to wall-line coordinates."""
    pixels = contour.reshape(-1, 2)
    i = np.clip((pixels[:, 1] + 1) // 6, 0, len(xs) - 1)
    j = np.clip((pixels[:, 0] + 1) // 6, 0, len(ys) - 1)
    return np.stack([np.array(xs)[i], np.array(ys)[j]], 1)


def rectangle(cloud: Cloud, params: Params) -> np.ndarray:
    """Baseline: smallest oriented rectangle around the cloud, outliers trimmed per side."""
    xy = cloud.points[::5, :2]
    best = (np.inf,)
    for angle in np.radians(np.arange(0, 90, 1)):
        turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        low, high = np.percentile(xy @ turn, [params.trim, 100 - params.trim], axis=0)
        area = np.prod(high - low)
        if area < best[0]:
            best = (area, low, high, turn)
    _, low, high, turn = best
    box = np.array([low, [high[0], low[1]], high, [low[0], high[1]]])
    return box @ turn.T
