"""Reference walls, taken from the FARO laser scans only.

python reference.py draw [visit ...]   top view of each scanned room, to trace the walls on
python reference.py check [visit ...]  draw the traced and snapped walls over the scan

Corners are traced by eye into reference.json, in a frame turned so that the walls run along x
and y. Each traced edge is then snapped to a line fitted to the laser points next to it. The
ARKit mesh is used only to find which part of the scanned home the video walked through.
"""

import json
import sys
from functools import cache

import cv2
import numpy as np
from clouds import laser, lowest_layer, read_mesh, register, transform
from plan import cross2
from rooms import CACHE, DATA, HERE, ROOMS

SCALE = 150  # pixels per metre
SNAP = 0.06  # laser points this close to a traced edge are fitted, metres
SHEETS = CACHE / "reference"


def wall_yaw(points: np.ndarray) -> float:
    """Angle that makes wall-height points stack into the sharpest x and y histograms."""
    xy = points[(points[:, 2] > 1.2) & (points[:, 2] < 2.2), :2]

    def sharpness(angle: float) -> float:
        turned = xy @ turn(angle)
        return sum(
            float((np.histogram(turned[:, a],
                                np.arange(-15, 15, 0.02))[0].astype(float) ** 2).sum())
            for a in (0, 1)
        )

    coarse = max(np.radians(np.arange(0, 90, 1)), key=sharpness)
    return float(max(coarse + np.radians(np.arange(-1, 1.01, 0.1)), key=sharpness))


def turn(angle: float) -> np.ndarray:
    """2x2 matrix that turns row vectors by -angle."""
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


@cache
def scene(visit: str) -> dict:
    """Laser points around the filmed room, the ARKit mesh registered onto them and the yaw."""
    room = next(r for r in ROOMS if r.visit == visit)
    cloud = laser(room.visit)
    mesh = read_mesh(DATA / visit / "mesh.ply")[::5]
    mesh[:, 2] -= lowest_layer(mesh[:, 2])
    pose = register(mesh, cloud)
    mesh = transform(mesh, pose)
    low, high = np.percentile(mesh[:, :2], [0.2, 99.8], axis=0)
    near = cloud[((cloud[:, :2] > low - 0.8) & (cloud[:, :2] < high + 0.8)).all(1)]
    ceiling_band = near[near[:, 2] > 2.0, 2]
    counts, edges = np.histogram(ceiling_band, np.arange(2.0, 4.0, 0.02))
    ceiling = float(edges[np.argmax(counts)] + 0.01)
    yaw = wall_yaw(near)
    near = near[(near[:, 2] > -0.1) & (near[:, 2] < ceiling + 0.1)]
    return {
        "points": np.c_[near[:, :2] @ turn(yaw), near[:, 2]],
        "mesh": np.c_[mesh[:, :2] @ turn(yaw), mesh[:, 2]],
        "ceiling": ceiling,
        "registration": pose,
    }


def sheet(visit: str) -> tuple[np.ndarray, np.ndarray]:
    """Top view: dark where a cell is filled over many heights, blue where the mesh walked."""
    data = scene(visit)
    points = data["points"]
    low = data["mesh"][:, :2].min(0) - 0.7
    high = data["mesh"][:, :2].max(0) + 0.7
    size = np.ceil((high - low) * SCALE / 2).astype(int)  # 2-pixel cells
    keep = (points[:, 2] > 0.4) & (points[:, 2] < data["ceiling"] - 0.05)
    cells = np.floor((points[keep, :2] - low) * SCALE / 2).astype(int)
    inside = ((cells >= 0) & (cells < size)).all(1)
    voxels = np.unique(np.c_[cells[inside], points[keep, 2][inside] // 0.1].astype(int), axis=0)
    height = np.zeros(size[::-1], np.float32)
    np.add.at(height, (voxels[:, 1], voxels[:, 0]), 1)
    grey = 255 - np.clip(height / 12, 0, 1) * 255
    image = cv2.cvtColor(grey.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    walked = np.floor((data["mesh"][:, :2] - low) * SCALE / 2).astype(int)
    walked = walked[((walked >= 0) & (walked < size)).all(1)]
    blank = image[walked[:, 1], walked[:, 0]].mean(1) > 235
    image[walked[blank, 1], walked[blank, 0]] = (255, 225, 190)
    image = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    for axis in (0, 1):
        for value in np.arange(np.ceil(low[axis] * 2) / 2, high[axis], 0.5):
            p = int((value - low[axis]) * SCALE)
            start, stop = ((p, 0), (p, 12)) if axis == 0 else ((0, p), (12, p))
            cv2.line(image, start, stop, (0, 0, 200), 1)
            where = (p - 12, 24) if axis == 0 else (14, p + 4)
            cv2.putText(image, f"{value:g}", where, 0, 0.4, (0, 0, 200), 1)
    return image, low


def snap(points: np.ndarray, ceiling: float, traced: np.ndarray) -> np.ndarray:
    """Fit a line to the laser points along each traced edge and intersect neighbouring lines."""
    wall = points[(points[:, 2] > 1.0) & (points[:, 2] < ceiling - 0.08), :2]
    lines = []
    for p, q in zip(traced, np.roll(traced, -1, axis=0), strict=True):
        length = np.linalg.norm(q - p)
        along = (q - p) / length
        across = np.array([-along[1], along[0]])
        t, d = (wall - p) @ along, (wall - p) @ across
        margin = min(0.08, length / 4)
        near = (t > margin) & (t < length - margin) & (np.abs(d) < SNAP)
        if near.sum() < 50:
            lines.append((p, along))
            continue
        offset = np.median(d[near])
        near &= np.abs(d - offset) < 0.025
        centre = wall[near].mean(0)
        direction = np.linalg.svd(wall[near] - centre, full_matrices=False)[2][0]
        direction *= np.sign(direction @ along)
        # A short or cluttered edge keeps the traced direction.
        tilted = abs(cross2(direction, along)) > np.sin(np.radians(3))
        lines.append((centre, along if tilted or length < 0.6 else direction))
    corners = []
    for index, point in enumerate(traced):
        (p, u), (q, v) = lines[index - 1], lines[index]
        cross = cross2(u, v)
        if abs(cross) < 0.3:
            corners.append(point)
            continue
        t = cross2(q - p, v) / cross
        corners.append(p + t * u)
    return np.array(corners)


@cache
def reference(visit: str) -> dict:
    """Snapped corners, wall lengths, floor area and ceiling height of one room."""
    traced = np.array(json.loads((HERE / "reference.json").read_text())[visit], float)
    data = scene(visit)
    corners = snap(data["points"], data["ceiling"], traced)
    nxt = np.roll(corners, -1, axis=0)
    area = 0.5 * abs((corners[:, 0] * nxt[:, 1] - nxt[:, 0] * corners[:, 1]).sum())
    return {
        "corners": corners,
        "traced": traced,
        "lengths": np.linalg.norm(nxt - corners, axis=1),
        "area": float(area),
        "ceiling": data["ceiling"],
    }


def to_pixels(corners: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Metres in the wall frame to sheet pixels."""
    return np.round((corners - low) * SCALE).astype(np.int32)


def main() -> None:
    """Draw annotation sheets or check images."""
    command, visits = sys.argv[1], sys.argv[2:] or [r.visit for r in ROOMS]
    SHEETS.mkdir(parents=True, exist_ok=True)
    for visit in visits:
        image, low = sheet(visit)
        data = scene(visit)
        pose = data["registration"]
        fit = f"mesh->laser {pose['median_distance'] * 100:.1f} cm median, "
        fit += f"{pose['within_10cm']:.0%} within 10 cm"
        print(visit, fit, f"ceiling {data['ceiling']:.2f} m")
        if command == "check":
            ref = reference(visit)
            cv2.polylines(image, [to_pixels(ref["traced"], low)], True, (0, 180, 255), 1)
            cv2.polylines(image, [to_pixels(ref["corners"], low)], True, (0, 0, 255), 2)
            pixels = to_pixels(ref["corners"], low)
            for i, length in enumerate(ref["lengths"]):
                middle = (pixels[i] + pixels[(i + 1) % len(pixels)]) // 2
                cv2.putText(image, f"{length:.2f}", tuple(map(int, middle)), 0, 0.45,
                            (180, 0, 0), 1)
            print(" lengths", np.round(ref["lengths"], 2).tolist(), f"area {ref['area']:.2f} m2")
        cv2.imwrite(str(SHEETS / f"{visit}_{command}.png"), image)


if __name__ == "__main__":
    main()
