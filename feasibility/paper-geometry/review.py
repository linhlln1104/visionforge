"""Show errors from 01. Reference corners are used only to crop the audit sheet."""

import csv
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

folder = Path(sys.argv[2])
with (folder / "01.csv").open() as f:
    rows = list(csv.DictReader(f))
with ZipFile(sys.argv[1]) as archive:
    crops = []
    for i in (303, 304, 305, 322, 323, 324, 335, 336, 337, 136, 137, 138):
        key = f"01/{i:04d}"
        img = cv2.imdecode(np.frombuffer(archive.read(key + ".jpg"), np.uint8), 1)
        record = json.loads(archive.read(key + ".json"))
        target = next(m for m in record["markers"] if m["id"] == 37 and m["dict"] == "DICT_5X5_50")
        pts = np.float32(target["corners"])
        center = pts.mean(axis=0)
        side = max(50, int(np.linalg.norm(pts - center, axis=1).mean() * 3))
        crop = cv2.getRectSubPix(img, (side, side), tuple(center))
        frame = np.full((246, 220, 3), (36, 23, 15), np.uint8)
        frame[26:] = cv2.resize(crop, (220, 220))
        state = "found" if int(rows[i - 1]["anchor"]) else "lost"
        cv2.putText(frame, f"#{i}   {state}", (4, 17), 0, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
        crops.append(frame)
    cv2.imwrite(
        str(folder / "detail.jpg"),
        np.vstack([np.hstack(crops[i : i + 3]) for i in range(0, len(crops), 3)]),
    )
video = cv2.VideoCapture(str(folder / "01.mp4"))
parts = []
for i in range(1, 139):
    success, frame = video.read()
    if not success:
        raise OSError("Cannot read frame from 01.mp4")
    if i >= 136:
        part = frame[:465, 340:744].copy()
        part[:59] = (36, 23, 15)
        cv2.putText(
            part,
            f"#{i}   /   {rows[i - 1]['chosen_delta_deg']} deg",
            (16, 38),
            0,
            0.72,
            (190, 233, 62),
            1,
            cv2.LINE_AA,
        )
        parts.append(part)
video.release()
cv2.imwrite(str(folder / "jump.jpg"), np.hstack(parts))
