"""Store keypoints from video only. No climb annotations enter this stage."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import torch
import ultralytics
from fetch import CLIPS, DATA
from ultralytics import YOLO


def extract(model, person, device):
    source = DATA / person / f"{CLIPS[person]}.mp4"
    cap = cv2.VideoCapture(str(source))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or cap.get(cv2.CAP_PROP_FPS) != 25 or count <= 0:
        raise ValueError("Need the 25fps version")
    rows = []
    start = time.perf_counter()
    while len(rows) < count:
        batch = []
        for _ in range(min(16 if device != "cpu" else 2, count - len(rows))):
            ok, frame = cap.read()
            assert ok and frame.shape[:2] == (1280, 720)
            batch.append(frame)
        for r in model.predict(batch, device=device, conf=0.20, imgsz=1280, verbose=False):
            rows.append(
                [
                    {"bbox": b, "joints": j}
                    for b, j in zip(r.boxes.data.tolist(), r.keypoints.data.tolist(), strict=True)
                ]
            )
    elapsed = time.perf_counter() - start
    cap.release()
    out = {
        "fps": 25,
        "count": count,
        "seconds": elapsed,
        "device": str(device),
        "ultralytics": ultralytics.__version__,
        "rows": rows,
    }
    (DATA / person / "pose.json").write_text(json.dumps(out), encoding="utf8")
    print(person, count, elapsed, count / elapsed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("people", nargs="+", choices=list(CLIPS))
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    weights = Path(__file__).resolve().parents[2] / "weights/yolo26n-pose.pt"
    model = YOLO(str(weights))
    print(hashlib.sha256(weights.read_bytes()).hexdigest(), flush=True)
    for p in args.people:
        extract(model, p, args.device)
