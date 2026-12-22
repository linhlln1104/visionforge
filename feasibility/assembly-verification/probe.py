"""Locked pilot. No labels consumed during inference. Use from the repo venv."""
import csv
import hashlib
import time
from pathlib import Path

import cv2
import torch
from fetch import CLIPS, MODEL, ROOT
from ultralytics import YOLO

OUT = Path(__file__).resolve().parent
SHA256 = "ed1a3000fd1cc72c86af95551afa3a6479c8dcb84e4cb47f5e6e011c14287c18"
FIELDS = ("clip", "frame", "t", "state", "confidence", "x", "y", "x2", "y2")
# Model: highest-confidence state at >= .35, 640, 2 Hz. Validation: see score.py.
# Stable state = 3 votes out of last 5 samples, incl. latest. Assembly only.
# First stable evidence per correct assembly step, tolerance +/-5 s.
# End: recent (last 10 s) stable state 11110111111 => candidate, else review.


def samples(path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened() or abs(capture.get(cv2.CAP_PROP_FPS) - 10) > 0.001:
        raise ValueError(f"Expected IndustReal 10 Hz file {path}")
    idx = 0
    try:
        while capture.grab():
            if idx % 5 == 0:
                success, image = capture.retrieve()
                if not success:
                    raise RuntimeError(idx)
                yield idx, image
            idx += 1
        if idx != int(capture.get(cv2.CAP_PROP_FRAME_COUNT)):
            raise RuntimeError(f"Truncated file {path}")
    finally:
        capture.release()


def detect(model, clip, device, writer):
    start = time.perf_counter()
    seq = iter(samples(ROOT / f"{clip}.mp4"))
    from itertools import islice

    n = 0
    while batch := list(islice(seq, 12 if device != "cpu" else 3)):
        results = model.predict([im for _, im in batch], imgsz=640, verbose=False,
                                conf=0.35, device=device)
        for (idx, _), result in zip(batch, results, strict=True):
            boxes = result.boxes.data.cpu().tolist()
            top = max(boxes, key=lambda b: b[4], default=[0, 0, 0, 0, 0, 0])
            state = result.names[int(top[5])] if top[4] else "-"
            writer.writerow([clip, idx, idx / 10, state, round(top[4], 4),
                             *(round(x) for x in top[:4])])
            n += 1
    print(clip, n, "samples", round(time.perf_counter() - start, 2), "s", flush=True)


if __name__ == "__main__":
    checkpoint = ROOT / MODEL
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected checkpoint")
    model = YOLO(checkpoint)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(device, flush=True)
    with (OUT / "detections.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        for clip in CLIPS:
            detect(model, clip, device, writer)
            handle.flush()
