"""Score a complete sequence 01 run. No reference data enters the pipeline."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def reference(corners, legacy_crop=False):
    """Convert original photo pixel centres to the corresponding encoded pixel centres."""
    if legacy_crop:
        return np.asarray(corners) - [960, 540]
    return (np.asarray(corners) + 0.5) * (2 / 3) - 0.5


def evaluate(table, archive, legacy_crop=False):
    with table.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 401:
        raise ValueError("Expected all 401 frames from the bundled sample.")
    errors, deltas = [], []
    misses, outside, found = [], [], []
    size = [1920, 1080] if legacy_crop else [2560, 1440]
    with ZipFile(archive) as src:
        names = sorted(n for n in src.namelist() if n.endswith(".jpg"))
        for index, (row, name) in enumerate(zip(rows, names, strict=True), 1):
            if int(row["frame"]) != index:
                raise ValueError("Frame order differs from the source.")
            markers = json.loads(src.read(name[:-3] + "json"))["markers"]
            (target,) = [m for m in markers if m["dict"] == "DICT_5X5_50" and m["id"] == 37]
            ref = reference(target["corners"], legacy_crop)
            if (ref < 0).any() or (ref >= size).any():
                outside.append(index)
            if row["status"] == "lost":
                misses.append(index)
                continue
            pts = np.array([[float(row[f"x{i}"]), float(row[f"y{i}"])] for i in range(4)])
            errors.append(np.linalg.norm(pts - ref, axis=1))
            # Preserve the published order in the metrics. Diagnose corner-order conflicts.
            rotated = [np.linalg.norm(pts - np.roll(ref, k, axis=0), axis=1) for k in range(4)]
            shift = int(np.argmin(np.mean(rotated, axis=1)))
            if shift:
                print(
                    f"Frame {index}, cyclic shift of {shift} corners would give "
                    f"max error {rotated[shift].max():.3f} encoded px."
                )
            found.append(index)
            if row["delta_deg"]:
                deltas.append(float(row["delta_deg"]))
    print(f"{len(errors)}/{len(rows)} anchored. Missing frames", misses)
    print("Marker extends outside image", outside)
    if errors:
        print("Largest corner error at frame", found[np.argmax(errors) // 4])
    for key, data in [
        ("Corner error (encoded px)", errors),
        ("Corner error (4K px)", np.asarray(errors) * (1 if legacy_crop else 1.5)),
        ("Adjacent pose change (deg)", deltas),
    ]:
        if len(data):
            print(
                key,
                np.size(data),
                "mean, p95, max",
                np.round([np.mean(data), np.percentile(data, 95), np.max(data)], 4),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--legacy-crop", action="store_true", help="Score an old 1920 × 1080 centre-crop CSV."
    )
    args = parser.parse_args()
    evaluate(args.table, args.archive, args.legacy_crop)
