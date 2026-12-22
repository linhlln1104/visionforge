"""Score every method against the six annotators from cached signals. No model is run.

    python score.py --split test   # clips 601-700, the README table
    python score.py --split dev    # clips 001-100
    python score.py --split all    # both, comparable with the published RetargetVid numbers
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from metrics import (
    against_people,
    bootstrap_interval,
    fit_length,
    holds,
    jitter,
    load_references,
    parse_crops,
    people_agreement,
)
from reframe import (
    GRID,
    Params,
    centre_crop,
    crop_boxes,
    crop_fraction,
    follow_detector,
    frame_scores,
    grid,
    load,
    plan,
    shot_starts,
)

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
ASPECT = 1 / 3  # the only portrait ratio RetargetVid annotates
SPLITS = {"dev": range(1, 101), "test": range(601, 701), "all": [*range(1, 101), *range(601, 701)]}
METHODS = ["centre", "follow", "unsmoothed", "method", "first_freeze", "smartvidcrop"]


def method_boxes(signals: dict, clip: int, params: Params) -> dict[str, np.ndarray]:
    """Crop boxes of every method for one clip."""
    size = signals["size"]
    scores = frame_scores(signals, crop_fraction(size, ASPECT), params)
    paths = {
        "centre": centre_crop(signals),
        "follow": follow_detector(signals, ASPECT, params),
        "unsmoothed": grid(crop_fraction(size, ASPECT))[scores.argmax(axis=1) % GRID],
        "method": plan(signals, ASPECT, params),
        # The planner as first frozen, before the price for splitting a face (see README).
        "first_freeze": plan(signals, ASPECT, replace(params, split_face=0.0)),
    }
    boxes = {name: crop_boxes(path, size, ASPECT) for name, path in paths.items()}
    published = CACHE / "retarget" / "smartvidcrop" / f"{clip:03d}_1-3.txt"
    boxes["smartvidcrop"] = parse_crops(published.read_text())
    return boxes


def whole_subject(crops: np.ndarray, subjects: np.ndarray, references: np.ndarray) -> tuple:
    """Frames that keep the main subject whole, leaving one annotator out at a time.

    The subject of a sampled frame is the largest detected box that at least 4 of the other
    5 annotators keep whole. Returns (method hits, left-out person hits, eligible), each
    averaged over the six turns.
    """
    tolerance = 0.01 * 640
    method_hits = person_hits = eligible = 0
    for frame in np.unique(subjects[:, 0]).astype(int):
        if frame >= references.shape[1]:
            continue
        boxes = subjects[subjects[:, 0] == frame, 1:]
        held = holds(references[:, frame, None, :], boxes[:, 0], boxes[:, 2], tolerance)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        for person in range(6):
            agreed = held.sum(axis=0) - held[person] >= 4
            if not agreed.any():
                continue
            subject = np.flatnonzero(agreed)[area[agreed].argmax()]
            eligible += 1
            person_hits += bool(held[person, subject])
            method_hits += bool(
                holds(crops[frame], boxes[subject, 0], boxes[subject, 2], tolerance)
            )
    return method_hits / 6, person_hits / 6, eligible / 6


def score_clip(clip: int, params: Params) -> tuple[list[dict], list[dict]]:
    """Per-method rows and per-shot rows of one clip."""
    signals = load(CACHE / "signals" / f"{clip:03d}.npz")
    references = load_references(CACHE / "retarget" / "ann", clip)
    subjects = np.load(CACHE / "subjects" / f"{clip:03d}.npy")
    frames = references.shape[1]
    width = float(signals["size"][0])
    starts = shot_starts(signals["change"], params)
    starts = [s for s in starts if s < frames]
    boxes = method_boxes(signals, clip, params)
    rows, per_method = [], {}
    agreement = people_agreement(references)
    for name, crops in boxes.items():
        crops = fit_length(crops, frames)
        values = against_people(crops, references)
        per_method[name] = values
        speed, peak, acceleration = jitter((crops[:, 0] + crops[:, 2]) / 2 / width, starts)
        hits, person_hits, eligible = whole_subject(crops, subjects, references)
        rows.append(
            {
                "clip": f"{clip:03d}",
                "method": name,
                "iou": values.mean(),
                "people": agreement,
                "whole": hits,
                "whole_people": person_hits,
                "whole_of": eligible,
                "speed": speed,
                "speed_p95": peak,
                "acceleration": acceleration,
            }
        )
    shots = []
    for a, b in zip(starts, [*starts[1:], frames], strict=True):
        shots.append(
            {
                "clip": f"{clip:03d}",
                "first": a,
                "frames": b - a,
                "method": per_method["method"][a:b].mean(),
                "centre": per_method["centre"][a:b].mean(),
                "follow": per_method["follow"][a:b].mean(),
            }
        )
    return rows, shots


def summarise(rows: list[dict], shots: list[dict]) -> dict:
    """The numbers quoted in the README."""
    column = {
        name: {
            key: np.array([r[key] for r in rows if r["method"] == name])
            for key in ("iou", "whole", "whole_people", "whole_of", "speed", "speed_p95")
            + ("acceleration", "people")
        }
        for name in METHODS
    }
    people = float(column["method"]["people"].mean())
    summary: dict = {"clips": len(column["method"]["iou"]), "people": people, "methods": {}}
    for name, values in column.items():
        difference = column["method"]["iou"] - values["iou"]
        summary["methods"][name] = {
            "iou": float(values["iou"].mean()),
            "iou_sd": float(values["iou"].std()),
            "of_people": float(values["iou"].mean() / people),
            "method_minus_this": float(difference.mean()),
            "interval": bootstrap_interval(difference),
            "clips_method_better": int((difference > 1e-9).sum()),
            "clips_method_worse": int((difference < -1e-9).sum()),
            "whole": float(values["whole"].sum()),
            "whole_of": float(values["whole_of"].sum()),
            "speed": float(values["speed"].mean()),
            "speed_p95": float(values["speed_p95"].mean()),
            "acceleration": float(values["acceleration"].mean()),
        }
    summary["people_whole"] = float(column["method"]["whole_people"].sum())
    method, follow = column["method"], column["follow"]
    summary["clips_more_jitter_than_follow"] = int(
        (
            (method["speed"] > follow["speed"] + 1e-9)
            | (method["acceleration"] > follow["acceleration"] + 1e-9)
        ).sum()
    )
    summary["shots"] = len(shots)
    summary["shots_worse_than_centre"] = int(sum(s["method"] < s["centre"] - 1e-9 for s in shots))
    summary["shots_worse_by_0.1"] = int(sum(s["method"] < s["centre"] - 0.1 for s in shots))
    summary["shots_better_than_centre"] = int(sum(s["method"] > s["centre"] + 1e-9 for s in shots))
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: f"{v:.4f}" if isinstance(v, float | np.floating) else v for k, v in row.items()}
            )


def table(summary: dict) -> str:
    lines = [
        "| Cách | IoU | So với người | Giữ trọn chủ thể | Vận tốc | Gia tốc "
        "| Phương pháp trừ cách này (95%) |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, m in summary["methods"].items():
        low, high = m["interval"]
        gap = "" if name == "method" else f"{m['method_minus_this']:+.3f} [{low:+.3f}, {high:+.3f}]"
        lines.append(
            f"| {name} | {m['iou']:.3f} | {100 * m['of_people']:.1f}% "
            f"| {m['whole']:.0f}/{m['whole_of']:.0f} ({100 * m['whole'] / m['whole_of']:.1f}%) "
            f"| {m['speed']:.3f} | {m['acceleration']:.4f} | {gap} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="test")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # the Windows console default cannot print the table
    params = Params()
    rows, shots = [], []
    for clip in SPLITS[args.split]:
        clip_rows, clip_shots = score_clip(clip, params)
        rows += clip_rows
        shots += clip_shots
    summary = summarise(rows, shots)
    summary["params"] = asdict(params)
    write_csv(HERE / f"clips_{args.split}.csv", rows)
    write_csv(HERE / f"shots_{args.split}.csv", shots)
    (HERE / f"summary_{args.split}.json").write_text(
        json.dumps(summary, indent=1) + "\n", newline="\n"
    )
    print(table(summary))
    print(
        f"people vs people {summary['people']:.3f}; people keep the subject whole "
        f"{summary['people_whole']:.0f}; shots {summary['shots']}, worse than centre "
        f"{summary['shots_worse_than_centre']} (by over 0.1: {summary['shots_worse_by_0.1']}); "
        f"clips with more jitter than follow {summary['clips_more_jitter_than_follow']}"
    )


if __name__ == "__main__":
    main()
