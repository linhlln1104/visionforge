"""Contact sheet of the three reusable clips, good and bad frames, into sheet.jpg.

Run `render.py` on the clips first (README): it caches the signals this script reads.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from reframe import Params, crop_boxes, plan
from render import side_by_side, signals_of

HERE = Path(__file__).resolve().parent
DEMO = HERE / "cache" / "demo"
# clip folder, frame, split_face (None keeps the final value), caption
TILES = [
    ("one-person", 100, None, "1 person: whole"),
    ("one-person", 425, None, "1 person, shot 2: whole"),
    ("two-people", 704, 0.0, "2 people, first freeze: both faces cut"),
    ("two-people", 704, None, "2 people, final: one face whole"),
    ("two-people", 450, None, "2 people, final: woman still cut"),
    ("two-people", 855, None, "2 people: follows the back of a head"),
    ("sport", 230, None, "rugby: stays with the ball carriers"),
    ("sport", 299, None, "rugby: players left of the ruck lost"),
]


def tile(name: str, frame_index: int, split_face: float | None, caption: str) -> np.ndarray:
    video = DEMO / name / "clip.mp4"
    signals = signals_of(video, "cpu")
    params = Params() if split_face is None else replace(Params(), split_face=split_face)
    box = crop_boxes(plan(signals, 9 / 16, params), signals["size"], 9 / 16)[frame_index]
    capture = cv2.VideoCapture(str(video))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = capture.read()
    capture.release()
    assert ok, f"{video} has no frame {frame_index}"
    return side_by_side(frame, box, caption)


def main() -> None:
    tiles = [cv2.copyMakeBorder(tile(*spec), 3, 3, 3, 3, cv2.BORDER_CONSTANT) for spec in TILES]
    rows = [np.hstack(tiles[i : i + 2]) for i in range(0, len(tiles), 2)]
    cv2.imwrite(str(HERE / "sheet.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
