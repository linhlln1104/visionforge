"""Feasibility only. Run from the repository root with a local 00.zip or 01.zip."""

import argparse
import csv
import hashlib
import itertools
import json
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np

from core.video import VideoWriter

FILES = {
    "00": "4a0bb6a36ba1fc19cf3521191fad9fd8",
    "01": "d2547af476e0bb7408de072b573468e6",
}
POINTS = np.array(list(itertools.product([0.0, 1.0], repeat=3)))
EDGES = [(i, j) for i in range(8) for j in range(i) if (i ^ j) in (1, 2, 4)]
FACE = np.array([[-0.5, 0.5, 0], [0.5, 0.5, 0], [0.5, -0.5, 0], [-0.5, -0.5, 0]])
MINT = (190, 233, 62)
GOLD = (71, 185, 255)
LIGHT = (239, 243, 243)
MUTED = (179, 181, 152)


def cut(level, normal=(1, 1, 1)):
    """Intersect the unit cube with n dot p = level. Return cyclic 3D and planar vertices."""
    n = np.asarray(normal, dtype=float)
    if not np.linalg.norm(n):
        raise ValueError("A plane needs a nonzero normal.")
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


def geometry_checks():
    cases = [(-0.1, 0), (0, 1), (0.5, 3), (1, 3), (1.5, 6), (2, 3), (2.5, 3), (3, 1)]
    for level, expected in cases:
        world, planar = cut(level)
        assert len(world) == expected and np.allclose(world.sum(axis=1), level)
        if level == 1.5:
            assert np.isclose(cv2.contourArea(planar.astype("float32")), 3 * np.sqrt(3) / 4)
    assert len(cut(1, (0, 0, 1))[0]) == 4
    assert len(cut(0, (1, 0, 1))[0]) == 2
    print("10 geometric cases passed")


def corners(detector, gray):
    boxes, ids, _ = detector.detectMarkers(gray)
    if ids is not None:
        matches = [box[0] for box, label in zip(boxes, ids.ravel(), strict=True) if label == 37]
        if len(matches) == 1:
            return matches[0]
    return None


def change(a, b):
    if a is None or b is None:
        return None
    value = (np.trace(cv2.Rodrigues(a)[0].T @ cv2.Rodrigues(b)[0]) - 1) / 2
    return round(float(np.rad2deg(np.arccos(np.clip(value, -1, 1)))), 3)


def pose(pts, camera, previous):
    """Keep the closer orientation only when both IPPE solutions fit nearly equally."""
    if pts is None:
        return None, None
    _, rotations, positions, err = cv2.solvePnPGeneric(
        FACE, pts.astype(float), camera, None, flags=cv2.SOLVEPNP_IPPE_SQUARE
    )
    fits = [
        (r, t, float(e[0]))
        for r, t, e in zip(rotations, positions, err, strict=True)
        if np.isfinite(e[0]) and t[2, 0] > 0
    ]
    if not fits:
        return None, None
    fits.sort(key=lambda x: x[2])
    best = fits[0]
    if previous is not None:
        near = [item for item in fits if item[2] <= best[2] + 0.45]
        best = min(near, key=lambda item: change(previous, item[0]))
    return fits[0][0], best[:2]


def poly(img, points, color, fill):
    v = np.rint(points).astype(np.int32)
    layer = img.copy()
    cv2.fillConvexPoly(layer, v, color, cv2.LINE_AA)
    cv2.addWeighted(layer, fill, img, 1 - fill, 0, img)
    cv2.polylines(img, [v], True, color, 2, cv2.LINE_AA)
    for point in v:
        cv2.circle(img, point, 4, LIGHT, -1, cv2.LINE_AA)


def preview(image, pts, view, camera, series, frame, level):
    section, planar = cut(level)
    canvas = np.full((500, 1120, 3), (37, 27, 15), np.uint8)

    def label(x, y, s, scale=0.51, color=LIGHT, weight=1):
        cv2.putText(canvas, s, (x, y), 0, scale, color, weight, cv2.LINE_AA)

    label(20, 36, "PAPER GEOMETRY", 0.72, MINT, 2)
    label(340, 36, "01    MARKER 37   /   DETAIL", 0.54, MINT)
    label(804, 36, "02    CROSS SECTION", 0.54, MINT)
    canvas[60:222, 20:308] = cv2.resize(image, (288, 162), interpolation=cv2.INTER_AREA)
    label(20, 261, f"G+ArUco   /   {series}   /   #{frame:04d}", 0.57)
    label(20, 304, "Virtual cube, approximate pose", 0.48, MUTED)
    label(20, 331, "Plane sweep at replay speed", 0.48, MUTED)
    label(20, 402, "Source   Romero-Ramirez et al.", 0.47)
    label(20, 427, "Zenodo 21027919   /   CC BY 4.0", 0.46, MUTED)
    label(804, 94, f"{len(section)} sides", 0.84, GOLD, 2)
    poly(canvas, planar * 148 + (949, 248), GOLD, 0.25)
    label(804, 404, f"x + y + z = {level:.2f}", 0.65)
    cv2.line(canvas, (806, 435), (1086, 435), MUTED, 2)
    cv2.circle(canvas, (806 + round(280 * level / 3), 435), 7, GOLD, -1)
    if view is None:
        label(395, 221, "ANCHOR LOST", 0.88, GOLD, 2)
        label(395, 258, "No cube shown on this frame")
        return canvas
    center = pts.mean(axis=0)
    radius = np.linalg.norm(pts - center, axis=1).mean() * 3.1
    h, w = image.shape[:2]
    small = np.array([288 / w, 162 / h])
    p = np.rint(center * small + (20, 60)).astype(int)
    cv2.circle(canvas, p, 12, MINT, 2, cv2.LINE_AA)
    s = 202 / radius
    matrix = np.column_stack((s * np.eye(2), 202 - s * center))
    detail = cv2.warpAffine(image, matrix, (404, 404))
    world = (np.vstack([POINTS, section]) - (0.5, 0.5, 0)) * 1.8
    xy = cv2.projectPoints(world, *view, camera, None)[0].reshape(-1, 2)
    v = np.rint((xy - center) * s + 202).astype(int)
    for i, j in EDGES:
        cv2.line(detail, v[i], v[j], (60, 45, 20), 4, cv2.LINE_AA)
        cv2.line(detail, v[i], v[j], MINT, 2, cv2.LINE_AA)
    poly(detail, v[8:], GOLD, 0.65)
    canvas[60:464, 340:744] = detail
    return canvas


def run(path, out, video):
    series = path.stem
    with path.open("rb") as f:
        checksum = hashlib.file_digest(f, lambda: hashlib.md5(usedforsecurity=False)).hexdigest()
    if checksum != FILES[series]:
        raise ValueError("Unexpected archive checksum")
    cv2.setNumThreads(3)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    raw_detector = cv2.aruco.ArucoDetector(dictionary)
    previous = raw_previous = None
    rows = []
    out.mkdir(parents=True, exist_ok=True)
    writer = VideoWriter(out / f"{series}.mp4", fps=25, crf=22) if video else nullcontext()
    started = perf_counter()
    with ZipFile(path) as archive, writer as movie:
        names = sorted(k for k in archive.namelist() if k.endswith(".jpg"))
        for index, name in enumerate(names):
            image = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            height, width = gray.shape
            camera = np.array([[width, 0, width / 2], [0, width, height / 2], [0, 0, 1]])
            baseline = corners(raw_detector, gray)
            start = perf_counter()
            quad = corners(detector, gray)
            raw, view = pose(quad, camera, previous)
            chosen = view[0] if view is not None else None
            elapsed_ms = (perf_counter() - start) * 1000
            level = 1.5 - 1.05 * np.cos(2 * np.pi * index / 160)
            if movie:
                movie.write(preview(image, quad, view, camera, series, index + 1, level))
            # Read the matching annotation only after detection, pose and rendering.
            gt = json.loads(archive.read(name[:-3] + "json"))["markers"]
            target = [m for m in gt if m["dict"] == "DICT_5X5_50" and m["id"] == 37]
            ref = np.array(target[0]["corners"]) if target else None

            def error(points, truth):
                if points is not None and truth is not None:
                    return np.linalg.norm(points - truth, axis=1)
                return np.array([])

            err = error(quad, ref)
            before = error(baseline, ref)
            rows.append(
                dict(
                    frame=index + 1,
                    reference=int(bool(target)),
                    detected=int(quad is not None),
                    anchor=int(view is not None),
                    raw_mean_px=round(float(before.mean()), 4) if before.size else None,
                    mean_px=round(float(err.mean()), 4) if err.size else None,
                    max_px=round(float(err.max()), 4) if err.size else None,
                    raw_delta_deg=change(raw_previous, raw),
                    chosen_delta_deg=change(previous, chosen),
                    sides=len(cut(level)[0]),
                    detect_pose_ms=round(elapsed_ms, 3),
                )
            )
            if index in (0, 39, 40, 80, 120) or (view is None and previous is not None):
                name_out = f"{series}-{index + 1:04d}.jpg"
                cv2.imwrite(
                    str(out / name_out),
                    preview(image, quad, view, camera, series, index + 1, level),
                )
            previous = chosen
            raw_previous = raw
    with (out / f"{series}.csv").open("w", newline="", encoding="utf8") as f:
        table = csv.DictWriter(f, list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    print(series, len(rows), "frames", round(perf_counter() - started, 2), "s including export")
    for k in ["reference", "detected", "anchor"]:
        print(k, sum(r[k] for r in rows))
    for k in [
        "raw_mean_px",
        "mean_px",
        "max_px",
        "raw_delta_deg",
        "chosen_delta_deg",
        "detect_pose_ms",
    ]:
        vals = [r[k] for r in rows if r[k] is not None]
        if vals:
            print(
                k,
                len(vals),
                "mean / p95 / max",
                np.round([np.mean(vals), np.percentile(vals, 95), max(vals)], 4),
                "over 30",
                sum(v > 30 for v in vals),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs/pilot-53/paper-geometry/trial"))
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    geometry_checks()
    run(args.archive, args.out, args.video)
