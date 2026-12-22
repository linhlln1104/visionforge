"""Render visual checks from frozen predictions. Never feeds annotations into estimation."""

import csv

import cv2
import numpy as np
from source import CACHE, HERE

CYAN = (245, 222, 15)
GOLD = (0, 187, 255)
WHITE = (240, 240, 245)
DARK = (32, 25, 17)


def label(img, text, pos, colour=WHITE, scale=0.46):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def tile(row):
    name = row["image"]
    dx, dy = int(row["dx"]), int(row["dy"])
    frame = cv2.imread(str(CACHE / name))
    strip = frame[1370:1850, 1860:2140]
    # Nighttime copies are brightened for review only.
    if name[7:9] == "00":
        strip = cv2.convertScaleAbs(strip, alpha=2.5)
    ref = float(row["ref_cm"])
    pred = float(row["pred_cm"]) if row["pred_cm"] else None
    for value, colour, left in [(pred, CYAN, True), (ref, GOLD, False)]:
        if value is None:
            continue
        y = int(round(1598 + (153 - value) * 9.1 + dy)) - 1370
        x = int(184 - (y + 290) * 0.038 + dx - 10)
        cv2.line(strip, (7 if left else 274, y), (x - 24 if left else x + 24, y), colour, 3)
    img = np.full((350, 180, 3), DARK, np.uint8)
    img[31:319, 6:174] = cv2.resize(strip, (168, 288), interpolation=cv2.INTER_AREA)
    label(img, f"{name[5:7]}/{name[3:5]}  {name[7:9]}:{name[9:11]}", (12, 21))
    label(img, f"{pred:.1f}" if pred is not None else "N/A", (9, 340), CYAN, 0.55)
    label(img, f"{ref:.1f}", (108, 340), GOLD, 0.55)
    return img


def compose(rows, cols, path):
    blocks = [tile(row) for row in rows]
    blocks += [np.full_like(blocks[0], DARK)] * (-len(blocks) % cols)
    head = np.full((67, 180 * cols, 3), DARK, np.uint8)
    label(head, "WATER LEVEL   /   OPENCV     +     FIXED GAUGE", (10, 24), WHITE, 0.64)
    label(head, "Estimated (cm)", (10, 53), CYAN, 0.52)
    label(head, "Manual (cm)", (165, 53), GOLD, 0.52)
    label(head, "Fang & Duan, 2024    /    Zenodo 10812125    /    CC BY 4.0", (310, 53))
    out = np.vstack([head] + [np.hstack(blocks[i : i + cols]) for i in range(0, len(blocks), cols)])
    cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, 93])


def make_timelapse(rows):
    """Sixteen real 15-minute frames from one day. Plot the predictions and references."""
    import imageio_ffmpeg

    seq = [r for r in rows if r["image"][1:7] == "230610" and r["image"][7:9] != "00"]
    writer = imageio_ffmpeg.write_frames(
        str(HERE / "timelapse.mp4"),
        (960, 608),
        fps=2,
        codec="libx264",
        pix_fmt_in="bgr24",
        pix_fmt_out="yuv420p",
        quality=8,
    )
    writer.send(None)
    try:
        for i, row in enumerate(seq):
            scene = np.full((608, 960, 3), DARK, np.uint8)
            name = row["image"]
            t = f"{name[7:9]}:{name[9:11]}"
            label(scene, "WATER LEVEL     /     10 JUN 2023", (20, 33), WHITE, 0.74)
            label(scene, f"Time lapse   {t}   /   15 min per frame", (495, 33), WHITE, 0.6)
            frame = cv2.imread(str(CACHE / name))[1180:1692, 1790:2230]
            for k, colour, left in [("pred_cm", CYAN, True), ("ref_cm", GOLD, False)]:
                v = float(row[k])
                y = round(1598 + (153 - v) * 9.1 + int(row["dy"])) - 1180
                cv2.line(frame, (12 if left else 426, y), (188 if left else 248, y), colour, 3)
                caption = "Estimated" if left else "Manual"
                label(scene, caption, (495 if left else 748, 105), colour, 0.64)
                label(scene, f"{v:.1f} cm", (495 if left else 748, 156), colour, 0.98)
            scene[54:566, 20:460] = frame
            for h in range(154, 164, 2):
                y = 508 - 36 * (h - 154)
                cv2.line(scene, (538, y), (923, y), (75, 65, 58), 1)
                label(scene, str(h), (492, y + 5), WHITE, 0.56)
            for j in (0, 5, 10, 15):
                n = seq[j]["image"]
                label(scene, n[7:9] + ":" + n[9:11], (519 + 25 * j, 539), WHITE, 0.53)
            for key, colour in [("ref_cm", GOLD), ("pred_cm", CYAN)]:
                points = [
                    (538 + 25 * j, round(508 - 36 * (float(r[key]) - 154)))
                    for j, r in enumerate(seq[: i + 1])
                ]
                cv2.polylines(
                    scene, [np.array(points, dtype=np.int32)], False, colour, 2, cv2.LINE_AA
                )
                cv2.circle(scene, points[-1], 5, colour, -1)
            label(
                scene,
                "Fang & Duan, 2024 / Zenodo 10812125 / CC BY 4.0 / Cropped & annotated",
                (20, 592),
            )
            writer.send(scene)
    finally:
        writer.close()


if __name__ == "__main__":
    with (HERE / "scores.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    for i in range(0, len(rows), 35):
        compose(rows[i : i + 35], 7, HERE / f"review-{i // 35 + 1}.jpg")
    choices = ["23060612", "23060600", "23070212", "23061500", "23061912", "23062412"]
    compose(
        [next(r for r in rows if r["image"][1:9] == d) for d in choices], 6, HERE / "preview.jpg"
    )
    make_timelapse(rows)
