"""Single-view component check on a fixed subset of DeepDarts. See README for provenance."""

import argparse
import csv
import hashlib
from math import dist
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import requests
from engine import Engine
from logic import decide, new_tip, score

from core.paths import ASSETS_DIR
from core.runner import write_table

IMAGES = (
    "https://huggingface.co/datasets/bhabha-kapil/Dartboard-Detection-Dataset/"
    "resolve/cf46bad289226936a23bc50f5f5d8c5354afb34d/images/"
)
MANIFEST = ASSETS_DIR / "dart-replay/deepdarts.csv"


def load_image(folder, name, digest):
    path = folder / name
    if not path.exists():
        response = requests.get(IMAGES + name, timeout=30)
        response.raise_for_status()
        data = response.content
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected image bytes for {name}")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (800, 800):
        raise ValueError(f"Invalid crop for {name}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return image


def reference_tip(points):
    """Map the published tip with the four manually labelled outer-ring crossings."""
    angles = np.deg2rad([-9, 171, -99, 81])
    targets = np.column_stack([np.sin(angles), -np.cos(angles)]) * 170
    transform = cv2.getPerspectiveTransform(points[:4].astype("f"), targets.astype("f"))
    return cv2.perspectiveTransform(points[None, 4:], transform)[0, 0]


def check(engine, image, points):
    # Exactly one dart per image. No previous image, no other camera and no tip hints.
    board = engine.board(image)
    tip = new_tip([], engine.tips(board, image))
    decision = decide([tip])
    pixel = None
    if tip is not None:
        pixel = cv2.perspectiveTransform(np.array([[tip]], float), np.linalg.inv(board))[0, 0]
    reference = reference_tip(points)
    bed, clearance = score(reference)
    return dict(
        calibrated=board is not None,
        suggestion=decision.suggestion,
        reason=decision.reason if board is not None else "offline",
        reference_bed=bed,
        tip_x_px=round(pixel[0], 2) if pixel is not None else None,
        tip_y_px=round(pixel[1], 2) if pixel is not None else None,
        reference_wire_mm=round(clearance, 2),
        tip_error_mm=round(dist(tip, reference), 2) if tip is not None else None,
        outcome=(
            "held"
            if not decision.suggestion
            else "same"
            if decision.suggestion == bed
            else "different"
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/dart-replay/external"))
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    args = parser.parse_args()
    with MANIFEST.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))[1:]
    if len(rows) != 40 or len({row[1] for row in rows}) != 40:
        parser.error("Expected all 40 distinct images.")
    images = [load_image(args.output_dir / "deepdarts", name, sha) for name, sha, *_ in rows]
    start = perf_counter()
    engine = Engine(args.device, install=True)
    results, previews = [], []
    for image, (name, _, *coords) in zip(images, rows, strict=True):
        points = np.array(coords, dtype=float).reshape(5, 2)
        results.append(dict(image=name, **check(engine, image, points)))
        result = results[-1]
        # Render after inference. Keep the source JPEG untouched.
        preview = image.copy()
        cv2.circle(preview, tuple(np.rint(points[4] * 800).astype(int)), 18, (255, 0, 255), 5)
        if result["tip_x_px"] is not None:
            tip = (round(result["tip_x_px"]), round(result["tip_y_px"]))
            cv2.circle(preview, tip, 12, (0, 255, 0), 5)
        tile = cv2.resize(preview, (320, 320))
        label = (
            f"{len(results)}. Ref {result['reference_bed']}  Model {result['suggestion'] or '-'}"
        )
        cv2.rectangle(tile, (0, 0), (320, 24), (0, 0, 0), -1)
        cv2.putText(
            tile, label, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA
        )
        previews.append(tile)
    for idx, subset in enumerate(("d1", "d2")):
        sheet = np.vstack(
            [np.hstack(previews[i : i + 5]) for i in range(20 * idx, 20 * idx + 20, 5)]
        )
        cv2.imwrite(str(args.output_dir / f"{subset}.jpg"), sheet)
    print(engine.info, f"{perf_counter() - start:.2f}s from model startup")
    for subset in ("d1", "d2"):
        group = [r for r in results if r["image"].startswith(subset)]
        print(
            subset,
            {k: sum(r["outcome"] == k for r in group) for k in ("same", "different", "held")},
        )
    print(write_table(args.output_dir / "single_view.csv", results))


if __name__ == "__main__":
    main()
