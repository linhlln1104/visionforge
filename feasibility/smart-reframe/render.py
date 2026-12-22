"""Turn one landscape video into a vertical one, or a side-by-side before/after.

    python render.py input.mp4 vertical.mp4
    python render.py input.mp4 compare.mp4 --compare --device 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from reframe import Params, crop_boxes, load, plan, shot_starts
from signals import CACHE, Models, analyse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core.video import VideoWriter  # noqa: E402

PANEL_HEIGHT = 360


def signals_of(video: Path, device: str) -> dict[str, np.ndarray]:
    """Cached signals of a video, running the models only the first time."""
    cached = CACHE / "demo" / f"{video.parent.name}_{video.stem}.npz"
    if not cached.is_file():
        cached.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cached, **analyse(video, Models(device)))
    return load(cached)


def side_by_side(frame: np.ndarray, box: np.ndarray, label: str) -> np.ndarray:
    """Left: the source with the window outlined. Right: what the window holds."""
    x1, _, x2, _ = box
    scale = PANEL_HEIGHT / frame.shape[0]
    dimmed = (frame * 0.4).astype(np.uint8)
    dimmed[:, x1:x2] = frame[:, x1:x2]
    cv2.rectangle(dimmed, (x1, 1), (x2 - 1, frame.shape[0] - 2), (0, 220, 255), 3)
    left = cv2.resize(dimmed, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    right = cv2.resize(frame[:, x1:x2], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gap = np.zeros((left.shape[0], 8, 3), np.uint8)
    out = np.hstack([left, gap, right])
    font = cv2.FONT_HERSHEY_SIMPLEX
    (wide, high), _ = cv2.getTextSize(label, font, 0.6, 1)
    cv2.rectangle(out, (4, 6), (12 + wide, 16 + high), (0, 0, 0), -1)
    cv2.putText(out, label, (8, 11 + high), font, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--aspect", type=float, default=9 / 16, help="output width / height")
    args = parser.parse_args()
    signals = signals_of(args.video, args.device)
    params = Params()
    path = plan(signals, args.aspect, params)
    boxes = crop_boxes(path, signals["size"], args.aspect)
    starts = shot_starts(signals["change"], params)
    capture = cv2.VideoCapture(str(args.video))
    with VideoWriter(args.out, float(signals["fps"]), crf=26) as writer:
        for index, box in enumerate(boxes):
            ok, frame = capture.read()
            if not ok:
                break
            if args.compare:
                shot = int(np.searchsorted(starts, index, side="right"))
                writer.write(side_by_side(frame, box, f"shot {shot}  frame {index}"))
            else:
                writer.write(frame[:, box[0] : box[2]])
    capture.release()
    print(f"{args.out}: {len(boxes)} frames, shots at {starts}")


if __name__ == "__main__":
    main()
