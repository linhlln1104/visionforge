"""Compare the two readers on the sample and optional separate JPEGs from Zenodo."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from pipeline import ASSETS, WaterConfig

from core.config import load_config
from core.paths import REPO_ROOT
from core.runner import write_table


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def report(rows, method):
    absolute = [
        abs(float(row[method]) - float(row["manual_cm"]))
        for row in rows
        if row[method] not in (None, "")
    ]
    print(
        f"{method}: {len(absolute)}/{len(rows)} read, {len(rows) - len(absolute)} blank, "
        f"{sum(e <= 2 for e in absolute)} within 2 cm, {sum(e > 5 for e in absolute)} over 5 cm"
    )
    if absolute:
        print(
            f"MAE {np.mean(absolute):.2f}, median {np.median(absolute):.2f}, "
            f"max {max(absolute):.2f} cm"
        )


def score(output, stem, rows):
    """Only here are the manual levels joined by image name."""
    manual = {r["image"]: float(r["manual_cm"]) for r in read(ASSETS / f"{stem}.csv")}
    if len(rows) != len(manual):
        raise ValueError("Score the complete sequence.")
    for r in rows:
        r["manual_cm"] = manual[r["image"]]
        for key, error in (("estimated_cm", "error_cm"), ("contrast_only_cm", "old_error_cm")):
            v = r[key]
            r[error] = round(float(v) - r["manual_cm"], 4) if v not in (None, "") else None
    print(stem)
    report(rows, "contrast_only_cm")
    report(rows, "estimated_cm")
    for group in ("strong", "review"):
        print(group, end=" ")
        report([r for r in rows if r["confidence"] == group], "estimated_cm")
    write_table(
        output / ({"manual": "sample", "other_images": "other"}.get(stem, stem) + "_errors.csv"),
        rows,
    )


def compare(output):
    rows = []
    for f, r in zip(
        read(ASSETS / "sample_times.csv"), read(output / "sample_readings.csv"), strict=True
    ):
        if f["frame"] != r["frame"] or f["captured_at"] != r["captured_at"]:
            raise ValueError("The results do not cover the full bundled sample.")
        rows.append(
            dict(
                frame=f["frame"],
                image=f["image"],
                estimated_cm=r["level_cm"],
                contrast_only_cm=r["contrast_only_cm"],
                status=r["status"],
                confidence=r["confidence"],
                reason=r["reason"],
            )
        )
    score(output, "manual", rows)


def other_images(folder, output, stem):
    """The contrast cross-check is the previous estimator with the original 0.65 cutoff."""
    files = {p.name: p for p in folder.rglob("*.jpg")}
    config = load_config(Path(__file__).with_name("config.yaml"), WaterConfig)
    reader = config.reader(768, 720)
    rows = []
    for name in [item["image"] for item in read(ASSETS / f"{stem}.csv")]:
        if name not in files:
            raise FileNotFoundError(f"Extract the original JPEGs. Missing {name}")
        frame = cv2.imread(str(files[name]))
        result = reader.read(frame[1000:1720, 1640:2408])
        rows.append(
            dict(
                image=name,
                estimated_cm=result.cm,
                contrast_only_cm=result.contrast_cm,
                status=result.status,
                confidence=result.confidence,
                reason=result.reason or result.status,
            )
        )
    score(output, stem, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=REPO_ROOT / "outputs" / "water-level-monitor"
    )
    parser.add_argument("--images", type=Path, help="folder with the 67 pilot JPEGs")
    parser.add_argument("--held-out", type=Path, help="folder with the 102 new Zenodo JPEGs")
    args = parser.parse_args()
    compare(args.output_dir)
    if args.images:
        other_images(args.images, args.output_dir, "other_images")
    if args.held_out:
        other_images(args.held_out, args.output_dir, "held_out")
