"""Rebuild the bundled teaching images and the sample montage from the VisA dataset.

The sample video is a **montage**, not footage of a real line: VisA "candle" photos (one tray
of four tea lights each) slide right to left across a drawn grey belt at constant speed. This
script makes it reproducible from the public dataset:

    # VisA (CC BY 4.0, Amazon): https://github.com/amazon-science/spot-diff
    # the candle category is in the first ~400 MB of VisA_20220922.tar; unpack it so that
    # <visa>/candle/image_anno.csv and <visa>/candle/Data/Images/... exist
    python projects/defect-inspection/make_sample.py --visa path/to/VisA

It writes:

* ``assets/defect-inspection/good/good_NN.jpg`` - the 50 good trays the default run learns
  from, scaled to the size a tray has in the video (660 x 600);
* ``assets/defect-inspection/sample.mp4`` - 14 other good trays and the first image of each of
  VisA's 7 single-type candle defects, 21 trays, through ``core.media`` (silent H.264);
* ``projects/defect-inspection/sample_parts.json`` - what each tray is and when it is centred.

Teaching, montage and the still-image test set of ``evaluate.py`` never share an image: all
three come from one seeded permutation of the 1000 good photos (:func:`split`).
"""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from core.media import clip_video
from core.paths import ASSETS_DIR
from core.video import VideoWriter

HERE = Path(__file__).resolve().parent
OUT_ASSETS = ASSETS_DIR / "defect-inspection"
TRUTH = HERE / "sample_parts.json"

PART_H = 600            # a tray is 600 px high in the video (VisA photos are 1284 x 1168)
FRAME_W, FRAME_H = 1280, 720
FPS = 25
SPEED = 600             # px per second, right to left
GAP = 90                # belt between two trays, px
BELT_BGR = (110, 112, 115)
SEED = 0
N_TEACH, N_MONTAGE_GOOD, N_TEST_GOOD = 50, 14, 100


def read_annotations(visa: Path, category: str = "candle") -> list[dict]:
    with (visa / category / "image_anno.csv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def split(visa: Path, category: str = "candle") -> dict:
    """Disjoint sets of image paths (relative to ``visa``), the same on every machine.

    ``teach``: the bundled good images; ``montage_good``: good trays of the sample video;
    ``test_good``: good stills for ``evaluate.py``; ``montage_defect``: the first image of each
    single-type defect, in VisA's order; ``defects``: every defective image.
    """
    rows = read_annotations(visa, category)
    normals = sorted(r["image"] for r in rows if r["label"] == "normal")
    order = np.random.default_rng(SEED).permutation(len(normals))
    picked = [normals[i] for i in order]
    defects = [r for r in rows if r["label"] != "normal"]
    first_of_type: dict[str, str] = {}
    for row in defects:
        if "," not in row["label"]:
            first_of_type.setdefault(row["label"], row["image"])
    return {
        "teach": picked[:N_TEACH],
        "montage_good": picked[N_TEACH:N_TEACH + N_MONTAGE_GOOD],
        "test_good": picked[N_TEACH + N_MONTAGE_GOOD:N_TEACH + N_MONTAGE_GOOD + N_TEST_GOOD],
        "montage_defect": list(first_of_type.values()),
        "defects": [r["image"] for r in defects],
        "labels": {r["image"]: r["label"] for r in rows},
    }


def load_part(visa: Path, relative: str) -> np.ndarray:
    image = cv2.imread(str(visa / relative))
    if image is None:
        raise FileNotFoundError(visa / relative)
    width = round(image.shape[1] * PART_H / image.shape[0])
    return cv2.resize(image, (width, PART_H), interpolation=cv2.INTER_AREA)


def write_teach_images(visa: Path, names: list[str]) -> None:
    folder = OUT_ASSETS / "good"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.jpg"):
        old.unlink()
    for index, name in enumerate(names):
        cv2.imwrite(str(folder / f"good_{index:02d}.jpg"), load_part(visa, name),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])


def montage_order(goods: list[str], defects: list[str]) -> list[str]:
    """Goods in order, defects spread evenly through them (never among the first three)."""
    parts = list(goods)
    slots = np.linspace(3, len(goods) + len(defects) - 2, len(defects)).round().astype(int)
    for slot, defect in zip(slots, defects, strict=True):
        parts.insert(int(slot), defect)
    return parts


def render(visa: Path, parts: list[str], target: Path) -> list[dict]:
    images = [load_part(visa, name) for name in parts]
    part_w = images[0].shape[1]
    pitch = part_w + GAP
    top = (FRAME_H - PART_H) // 2
    belt = np.full((FRAME_H, FRAME_W + 40, 3), BELT_BGR, np.uint8)
    for x in range(0, belt.shape[1], 40):                   # slats that move with the belt
        belt[:, x:x + 3] = np.array(BELT_BGR) - 12
    belt[:top - 8] = 30                                     # machine frame above and below
    belt[top + PART_H + 8:] = 30
    centre_x = FRAME_W / 2
    last_x = FRAME_W + (len(parts) - 1) * pitch             # left edge of the last tray at t=0
    frames = int((last_x + part_w) / SPEED * FPS) + 1
    with VideoWriter(target, fps=FPS, crf=12) as writer:
        for index in range(frames):
            t = index / FPS
            shift = int(SPEED * t) % 40
            frame = belt[:, shift:shift + FRAME_W].copy()
            for i, image in enumerate(images):
                x = int(round(FRAME_W + i * pitch - SPEED * t))
                if x >= FRAME_W or x + part_w <= 0:
                    continue
                a, b = max(0, x), min(FRAME_W, x + part_w)
                frame[top:top + PART_H, a:b] = image[:, a - x:b - x]
            writer.write(frame)
    truth = []
    for i, name in enumerate(parts):
        t_centre = (FRAME_W + part_w / 2 + i * pitch - centre_x) / SPEED
        truth.append({"part": i + 1, "source": name, "centred_s": round(t_centre, 2),
                      "centred_frame": round(t_centre * FPS)})
    return truth


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--visa", type=Path, required=True,
                        help="folder that holds candle/image_anno.csv")
    parser.add_argument("--no-teach", action="store_true", help="leave the good/ images alone")
    args = parser.parse_args()
    visa = args.visa.resolve()
    sets = split(visa)
    if not args.no_teach:
        write_teach_images(visa, sets["teach"])
    parts = montage_order(sets["montage_good"], sets["montage_defect"])
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.mp4"
        truth = render(visa, parts, raw)
        clip_video(raw, OUT_ASSETS / "sample.mp4", height=None)
    for row in truth:
        label = sets["labels"][row["source"]]
        row["label"] = "good" if label == "normal" else "defect"
        row["defect"] = None if label == "normal" else label
    with TRUTH.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump({"fps": FPS, "speed_px_s": SPEED, "parts": truth}, handle, indent=1)
        handle.write("\n")
    defects = sum(row["label"] == "defect" for row in truth)
    print(f"{len(truth)} trays ({defects} defective), {OUT_ASSETS / 'sample.mp4'}")


if __name__ == "__main__":
    main()
