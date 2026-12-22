"""Labelling sheets with numbers instead of names, and the comparison of two label passes.

``python sheets.py SET OUT [--demos D ...] [--sample N] [--seed S]`` draws the alerts in a
shuffled order: seven moments from -3 s to +4 s around the alert, with its box. The numbers are
linked back to the alerts only in OUT/key.csv, so a second pass does not show the first label.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np
from collect import frames_of, read_csv
from generate import sources
from pictures import CUTS_S, boxes_at, cut, region, resize

HERE = Path(__file__).resolve().parent
OFFSETS = {"helmet-check": (-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6)}
DEFAULT_OFFSETS = (-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 4.0)
PADDING = {"ppe-compliance": 0.3, "helmet-check": 0.6}
TILE = 270
PER_SHEET = 6


def pick(alerts: list[dict], count: int, seed: int, labelled: Path) -> list[dict]:
    """All alerts shuffled, or ``count`` of them taken in turn from each kind and label."""
    rng = random.Random(seed)
    alerts = rng.sample(alerts, len(alerts))
    if not count:
        return alerts
    labels = {r["id"]: r["label"] for r in read_csv(labelled)}
    groups: dict[tuple, list[dict]] = {}
    for entry in alerts:
        groups.setdefault((entry["kind"], labels[entry["id"]]), []).append(entry)
    chosen: list[dict] = []
    while len(chosen) < count:
        for group in groups.values():
            chosen += [group.pop()] if group else []
    return rng.sample(chosen[:count], count)


def strip(entry: dict, number: int, frames: dict[int, np.ndarray], indices: list[int],
          boxes: list[tuple]) -> np.ndarray:
    tiles = []
    union = (min(b[0] for b in boxes), min(b[1] for b in boxes),
             max(b[2] for b in boxes), max(b[3] for b in boxes))
    area = region(union, PADDING.get(entry["demo"], 1.0), frames[indices[0]].shape)
    for index, box in zip(indices, boxes, strict=True):
        frame = frames[index].copy()
        x0, y0, x1, y1 = (int(v) for v in box)
        cv2.rectangle(frame, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), (255, 255, 0),
                      max(1, frame.shape[1] // 640))
        picture = resize(cut(frame, area), TILE)
        tile = np.zeros((TILE, TILE, 3), np.uint8)
        tile[: picture.shape[0], : picture.shape[1]] = picture
        seconds = (index - int(entry["frame"])) / float(entry["fps"])
        cv2.putText(tile, f"{seconds:+.1f}", (4, TILE - 6), 0, 0.5, (0, 255, 255), 1)
        tiles.append(tile)
    head = np.zeros((22, TILE * len(tiles), 3), np.uint8)
    cv2.putText(head, f"#{number:03d}  {entry['kind']}", (4, 16), 0, 0.55, (255, 255, 255), 1)
    return np.vstack([head, np.hstack(tiles)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("set", choices=["dev", "fresh"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--demos", nargs="+", help="only the alerts of these demos")
    parser.add_argument("--skip", type=Path, help="CSV of alerts already labelled")
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    fresh = args.set == "fresh"
    alerts = [a for a in read_csv(HERE / ("alerts_fresh.csv" if fresh else "alerts.csv"))
              if not args.demos or a["demo"] in args.demos]
    if args.skip:
        known = {r["id"] for r in read_csv(args.skip)}
        alerts = [a for a in alerts if a["id"] not in known]
    alerts = pick(alerts, args.sample, args.seed,
                  HERE / ("labels_fresh.csv" if fresh else "labels.csv"))
    args.out.mkdir(parents=True, exist_ok=True)
    strips = {}
    for demo, clip in sorted({(a["demo"], a["clip"]) for a in alerts}):
        source = sources(demo, fresh)[clip]
        capture = cv2.VideoCapture(str(source))
        count = 0
        while capture.grab():
            count += 1
        capture.release()
        mine = [(n, a) for n, a in enumerate(alerts, 1) if (a["demo"], a["clip"]) == (demo, clip)]
        wanted = {}
        for number, entry in mine:
            frame, fps = int(entry["frame"]), float(entry["fps"])
            cuts = [] if fresh else [round(s * fps) for s in CUTS_S.get((demo, clip), ())]
            first = max([0, *(c for c in cuts if c <= frame)])
            last = min([count - 1, *(c - 1 for c in cuts if c > frame)])
            wanted[number] = [min(last, max(first, frame + round(s * fps)))
                              for s in OFFSETS.get(demo, DEFAULT_OFFSETS)]
        frames = frames_of(source, {i for indices in wanted.values() for i in indices})
        for number, entry in mine:
            strips[number] = strip(entry, number, frames, wanted[number],
                                   boxes_at(entry, wanted[number], fresh))
    for start in range(0, len(alerts), PER_SHEET):
        rows = [strips[n] for n in range(start + 1, min(start + PER_SHEET, len(alerts)) + 1)]
        cv2.imwrite(str(args.out / f"sheet{start // PER_SHEET:02d}.jpg"), np.vstack(rows),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
    with (args.out / "key.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["number", "id"])
        writer.writerows((n, a["id"]) for n, a in enumerate(alerts, 1))
    print(f"{len(alerts)} alerts in {args.out}")


if __name__ == "__main__":
    main()
