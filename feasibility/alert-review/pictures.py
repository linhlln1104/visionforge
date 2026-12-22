"""The pictures a model is shown for one alert: marked frame, crop, short sequence, snapshot.

``python pictures.py`` (``--fresh`` for the test set of round 2) writes them for every
alert to cache/pictures/<id>/ as PNG files. Only the source video, the alert's box and its time
are used; labels are never read.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from collect import frames_of, read_csv
from generate import CACHE, RUNS, sources
from score import HELMET_CUTS_S, PPE_CUT_S

HERE = Path(__file__).resolve().parent
OUT = CACHE / "pictures"
MARK = (255, 255, 0)  # cyan in BGR: a neutral pointer, not the detector's alarm colour
LONG_SIDE = 1280
SEQUENCE_S = {"helmet-check": (-0.24, -0.12, 0.0, 0.12)}
DEFAULT_SEQUENCE_S = (-2.0, -1.0, 0.0, 1.0)
LATER_S = 2.0  # a fall is looked at once more this long after the alert
# scene cuts of the joined samples, in seconds: a sequence never crosses one
CUTS_S = {("ppe-compliance", "sample"): (PPE_CUT_S,), ("helmet-check", "sample"): HELMET_CUTS_S}

Box = tuple[float, float, float, float]


def resize(image: np.ndarray, long_side: int) -> np.ndarray:
    """Scale so the longer side is ``long_side`` (small CCTV frames are enlarged)."""
    scale = long_side / max(image.shape[:2])
    method = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=method)


def mark(image: np.ndarray, box: Box) -> np.ndarray:
    """``image`` enlarged to the common size with a thin box just outside ``box``."""
    scale = LONG_SIDE / max(image.shape[:2])
    out = resize(image, LONG_SIDE)
    x0, y0, x1, y1 = (int(round(v * scale)) for v in box)
    cv2.rectangle(out, (x0 - 4, y0 - 4), (x1 + 4, y1 + 4), MARK, 2, cv2.LINE_AA)
    return out


def region(box: Box, pad: float, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """``box`` widened by ``pad`` box-sizes on each side (at least 64 px), inside the frame."""
    x0, y0, x1, y1 = box
    px, py = max(pad * (x1 - x0), (64 - (x1 - x0)) / 2), max(pad * (y1 - y0),
                                                             (64 - (y1 - y0)) / 2)
    height, width = shape[:2]
    return (max(0, int(x0 - px)), max(0, int(y0 - py)),
            min(width, int(x1 + px) + 1), min(height, int(y1 + py) + 1))


def cut(image: np.ndarray, area: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = area
    return image[y0:y1, x0:x1]


def boxes_at(entry: dict, indices: list[int], fresh: bool = False) -> list[Box]:
    """The subject's box at each frame: a moving bike is followed, the rest stay put."""
    box = tuple(float(entry[k]) for k in ("x0", "y0", "x1", "y1"))
    if entry["demo"] != "helmet-check":
        return [box] * len(indices)
    folder = RUNS[fresh] / entry["demo"] / f"{entry['clip']}__{entry['setting']}"
    rows = read_csv(next(folder.glob("*_readings.csv")))
    fps = float(entry["fps"])

    def overlap(row: dict) -> float:
        a = [float(row[k]) for k in ("x0", "y0", "x1", "y1")]
        w, h = min(a[2], box[2]) - max(a[0], box[0]), min(a[3], box[3]) - max(a[1], box[1])
        return max(0.0, w) * max(0.0, h)

    seen_t = int(entry["frame"]) / fps
    bike = max((r for r in rows if abs(float(r["t_s"]) - seen_t) < 0.1), key=overlap)["bike"]
    track = [(float(r["t_s"]) * fps, tuple(float(r[k]) for k in ("x0", "y0", "x1", "y1")))
             for r in rows if r["bike"] == bike]
    return [box if i == int(entry["frame"]) else min(track, key=lambda t: abs(t[0] - i))[1]
            for i in indices]


def write(folder: Path, name: str, image: np.ndarray) -> None:
    cv2.imwrite(str(folder / f"{name}.png"), image)


def pictures(entry: dict, frames: dict[int, np.ndarray], indices: list[int],
             later: int, fresh: bool) -> None:
    """Write full, crop, seq0-3, overlay and, for a fall, late (.png) for one alert."""
    folder = OUT / entry["id"]
    folder.mkdir(parents=True, exist_ok=True)
    boxes = boxes_at(entry, indices, fresh)
    at = indices.index(int(entry["frame"]))  # the alert's own moment (offset 0)
    image, box = frames[indices[at]], boxes[at]
    write(folder, "full", mark(image, box))
    if entry["kind"] == "fall":
        write(folder, "late", mark(frames[later], box))
    write(folder, "crop", resize(cut(image, region(box, 0.35, image.shape)), 672))
    union = (min(b[0] for b in boxes), min(b[1] for b in boxes),
             max(b[2] for b in boxes), max(b[3] for b in boxes))
    area = region(union, 1.0, image.shape)
    for k, (index, frame_box) in enumerate(zip(indices, boxes, strict=True)):
        frame = frames[index].copy()
        if k == at:
            x0, y0, x1, y1 = (int(round(v)) for v in frame_box)
            cv2.rectangle(frame, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), MARK, 1, cv2.LINE_AA)
        write(folder, f"seq{k}", resize(cut(frame, area), 672))
    write(folder, "overlay", resize(cv2.imread(str(CACHE / entry["snapshot"])), LONG_SIDE))


def moments(entry: dict, last: int) -> list[int]:
    """Frame numbers of the four moments around the alert and of the later look, kept inside the
    alert's scene."""
    offsets = (*SEQUENCE_S.get(entry["demo"], DEFAULT_SEQUENCE_S), LATER_S)
    frame, fps = int(entry["frame"]), float(entry["fps"])
    cuts = [round(s * fps) for s in CUTS_S.get((entry["demo"], entry["clip"]), ())]
    first = max([0, *(c for c in cuts if c <= frame)])
    end = min([last, *(c - 1 for c in cuts if c > frame)])
    return [min(end, max(first, frame + round(s * fps))) for s in offsets]


def main() -> None:
    fresh = "--fresh" in sys.argv[1:]
    alerts = read_csv(HERE / ("alerts_fresh.csv" if fresh else "alerts.csv"))
    for demo, clip in sorted({(a["demo"], a["clip"]) for a in alerts}):
        source = sources(demo, fresh)[clip]
        mine = [a for a in alerts if (a["demo"], a["clip"]) == (demo, clip)]
        capture = cv2.VideoCapture(str(source))
        count = 0
        while capture.grab():
            count += 1
        capture.release()
        wanted = {a["id"]: moments(a, count - 1) for a in mine}
        frames = frames_of(source, {i for indices in wanted.values() for i in indices})
        for entry in mine:
            *indices, later = wanted[entry["id"]]
            pictures(entry, frames, indices, later, fresh)
    print(f"pictures for {len(alerts)} alerts in {OUT}")


if __name__ == "__main__":
    main()
