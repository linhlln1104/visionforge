"""Subject boxes used only for scoring, from a bigger detector than the method's.

Every 10th frame, `yolo26m-seg` (from the repository's weights/) finds people, vehicles and
animals. `score.py` keeps the boxes that people's crops actually hold.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
WEIGHTS = HERE.parents[1] / "weights" / "yolo26m-seg.pt"
EVERY = 10
SUBJECT_CLASSES = [0, *range(1, 9), *range(14, 24)]
CLIPS = [*range(1, 101), *range(601, 701)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    detector = YOLO(str(WEIGHTS))
    out = CACHE / "subjects"
    out.mkdir(parents=True, exist_ok=True)
    for clip in CLIPS:
        video, target = CACHE / "videos" / f"{clip:03d}.avi", out / f"{clip:03d}.npy"
        if target.is_file() or not video.is_file():
            continue
        capture = cv2.VideoCapture(str(video))
        rows, index = [], 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % EVERY == 0:
                result = detector.predict(
                    frame,
                    imgsz=640,
                    conf=0.4,
                    classes=SUBJECT_CLASSES,
                    device=args.device,
                    verbose=False,
                )[0]
                boxes = result.boxes.xyxy.cpu().numpy()
                rows.append(np.c_[np.full(len(boxes), index), boxes])
            index += 1
        capture.release()
        np.save(target, np.concatenate(rows).astype(np.float32))
        print(f"{clip:03d}: {index} frames", flush=True)


if __name__ == "__main__":
    main()
