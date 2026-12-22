"""Test rejection on damaged copies of two SmartDoc sample clips, never for tuning."""

import csv
from pathlib import Path

import cv2
import numpy as np
import probe

HERE = Path(__file__).resolve().parent
MODES = ("cut", "motion", "glare")


def damage(frame, quad, mode, cut):
    """Synthesize damage only. Neither labels nor the mode reach the detector."""
    if mode == "cut":
        # One fixed pan per video. At least a quarter of the page at mid-height is lost.
        out = np.zeros_like(frame)
        out[:, :-cut] = frame[:, cut:]
        return out
    if mode == "motion":
        return cv2.blur(frame, (31, 1))
    # Small saturated patch across the upper text. Fade edges to avoid a sharp contour.
    tl, tr, br, bl = quad
    c = 0.36 * (tl + tr) + 0.14 * (bl + br)
    rx = int(0.22 * np.linalg.norm(tr - tl))
    ry = int(0.11 * np.linalg.norm(bl - tl))
    x, y = np.rint(c).astype(int)
    out = frame.copy()
    x0, x1 = max(0, x - rx), min(out.shape[1], x + rx + 1)
    y0, y1 = max(0, y - ry), min(out.shape[0], y + ry + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    alpha = np.clip(4 * (1 - ((xx - x) / rx) ** 2 - ((yy - y) / ry) ** 2), 0, 1)
    roi = out[y0:y1, x0:x1]
    roi[:] = roi + (255 - roi) * alpha[..., None]
    return out


def tile(img, caption, accepted):
    thumb = cv2.resize(img, (555, 312), interpolation=cv2.INTER_AREA)
    tile = cv2.copyMakeBorder(thumb, 41, 3, 3, 3, cv2.BORDER_CONSTANT, value=(47, 37, 18))
    ink = (121, 181, 255) if accepted else (185, 231, 102)
    cv2.putText(tile, caption, (16, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.54, ink, 1, cv2.LINE_AA)
    return tile


def check(clip):
    truth = probe.labels(clip)
    if not truth or any(q is None for q in truth.values()):
        raise ValueError("Expected a visible page in every original frame")
    cut = round(
        max((q[0, 0] + q[3, 0]) * 0.375 + (q[1, 0] + q[2, 0]) * 0.125 for q in truth.values())
    )
    cap = cv2.VideoCapture(str(probe.CACHE / (clip + ".avi")))
    series = {mode: [] for mode in MODES}
    for index in range(1, len(truth) + 1):
        ok, bgr = cap.read()
        if not ok:
            raise ValueError(f"Missing {clip} frame {index}")
        for mode in MODES:
            frame = damage(bgr, truth[index], mode, cut)
            series[mode].append(probe.observe(frame, index))
    cap.release()
    rows, tiles = [], []
    for mode, obs in series.items():
        best = probe.choose(obs)
        show = best.index if best else len(obs) // 2
        cap = cv2.VideoCapture(str(probe.CACHE / (clip + ".avi")))
        cap.set(cv2.CAP_PROP_POS_FRAMES, show - 1)
        ok, bgr = cap.read()
        cap.release()
        if not ok:
            raise ValueError(f"Missing {clip} example")
        frame = damage(bgr, truth[show], mode, cut)
        if best:
            cv2.polylines(frame, [best.quad.astype(np.int32)], True, (64, 137, 255), 5)
        doc = Path(clip).name
        result = "ACCEPT" if best else "REJECT"
        caption = f"{doc}  /  {mode}  /  {result}  /  frame {show}"
        rows.append([doc, mode, len(obs), result, best.index if best else "", show])
        tiles.append(tile(frame, caption, bool(best)))
    return rows, np.vstack(tiles)


if __name__ == "__main__":
    columns = []
    with (HERE / "rejection.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(["document", "synthetic", "frames", "decision", "chosen", "shown"])
        for name in probe.SAMPLE:
            rows, column = check(name)
            columns.append(column)
            writer.writerows(rows)
    if not cv2.imwrite(str(HERE / "rejection.jpg"), np.hstack(columns)):
        raise OSError("Could not save the review sheet")
