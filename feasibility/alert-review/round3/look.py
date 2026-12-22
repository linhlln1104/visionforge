"""Labelling sheets: numbered, shuffled alerts, without clip names or publisher labels.

``python look.py OUT --kind fall|ppe [--sample N] [--seed S]``. A fall is shown at seven moments
from -3 s to +4 s; a hard hat or vest alert as the whole frame, then the marked person large at
the alert and small half a second before and after it. OUT/key.csv links numbers to alerts.
``--sample`` takes a draw balanced over the first pass's kinds and labels, for the second pass.
"""

# ruff: noqa: I001 - clips comes first: it adds the pilot's folder to the path
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from clips import HERE
from alerts import sources

from collect import frames_of, read_csv
from pictures import cut, region, resize
from sheets import DEFAULT_OFFSETS, pick

CYAN = (255, 255, 0)
LAYOUT = {"fall": (DEFAULT_OFFSETS, 5), "ppe": ((0.0, 0.0, -0.5, 0.5), 3)}


def panel(image: np.ndarray, width: int, height: int, text: str) -> np.ndarray:
    scale = min(width / image.shape[1], height / image.shape[0])
    picture = resize(image, int(scale * max(image.shape[:2])))
    tile = np.zeros((height, width, 3), np.uint8)
    tile[: picture.shape[0], : picture.shape[1]] = picture[:height, :width]
    cv2.putText(tile, text, (4, height - 6), 0, 0.5, (0, 255, 255), 1)
    return tile


def strip(entry: dict, number: int, frames: list[np.ndarray], offsets: tuple[float, ...]
          ) -> np.ndarray:
    box = tuple(float(entry[k]) for k in ("x0", "y0", "x1", "y1"))
    fall = entry["kind"] == "fall"
    area = region(box, 1.0 if fall else 0.2, frames[0].shape)
    tiles = []
    for k, (frame, offset) in enumerate(zip(frames, offsets, strict=True)):
        frame = frame.copy()
        x0, y0, x1, y1 = (int(v) for v in box)
        cv2.rectangle(frame, (x0 - 1, y0 - 1), (x1 + 1, y1 + 1), CYAN,
                      max(1, frame.shape[1] // 640))
        if fall:
            tiles.append(panel(cut(frame, area), 280, 280, f"{offset:+.1f}"))
        elif k == 0:
            tiles.append(panel(frame, 800, 480, "frame"))
        else:
            tiles.append(panel(cut(frame, area), 480 if k == 1 else 320, 480, f"{offset:+.1f}"))
    row = np.hstack(tiles)
    head = np.zeros((22, row.shape[1], 3), np.uint8)
    cv2.putText(head, f"#{number:03d}  {entry['kind']}", (4, 16), 0, 0.55, (255, 255, 255), 1)
    return np.vstack([head, row])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--kind", choices=LAYOUT, required=True)
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    alerts = [a for a in read_csv(HERE / "alerts.csv") if a["id"].startswith(args.kind)]
    alerts = pick(alerts, args.sample, args.seed, HERE / "labels.csv")
    offsets, per_sheet = LAYOUT[args.kind]
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for number, entry in enumerate(alerts, 1):
        source = sources(entry["demo"])[entry["clip"]]
        capture = cv2.VideoCapture(str(source))
        last = -1
        while capture.grab():
            last += 1
        wanted = [min(last, max(0, int(entry["frame"]) + round(s * float(entry["fps"]))))
                  for s in offsets]
        frames = frames_of(source, set(wanted))
        rows.append(strip(entry, number, [frames[i] for i in wanted], offsets))
    for start in range(0, len(rows), per_sheet):
        cv2.imwrite(str(args.out / f"sheet{start // per_sheet:02d}.jpg"),
                    np.vstack(rows[start:start + per_sheet]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    with (args.out / "key.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["number", "id"])
        writer.writerows((n, a["id"]) for n, a in enumerate(alerts, 1))
    print(f"{len(alerts)} alerts in {args.out}")


if __name__ == "__main__":
    main()
