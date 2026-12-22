"""Draw comparison only after prediction, keeping the references visually separate."""

import cv2
import numpy as np
from fetch import CLIPS, DATA
from trial import LABELS, OUT, infer, setup, truth

from core.video import VideoWriter

WHITE = (243, 249, 244)
BG = (38, 28, 17)
PANEL = (60, 45, 29)
SUB = (204, 194, 167)
COLORS = ((223, 209, 71), (95, 171, 255))
WARN = (115, 136, 255)
REF = (148, 234, 179)


def label(image, x, y, value, size=0.66, color=WHITE, thickness=1):
    cv2.putText(
        image, str(value), (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv2.LINE_AA
    )


def review(p, start, stop, top, stills, writer=None):
    meta, centers, enabled, body = setup(p)
    states = infer(centers, enabled, body)
    pred = states["sequence"]
    refs = np.full_like(pred, -1)
    for event in truth(p, meta["count"])[0]:
        refs[event.first : event.last + 1, LABELS.index(event.hand)] = event.hold
    video = cv2.VideoCapture(str(DATA / p / (CLIPS[p] + ".mp4")))
    video.set(1, start)
    for i in range(start, stop + 1):
        ok, frame = video.read()
        assert ok
        out = np.full((672, 1088, 3), BG, np.uint8)
        left = max(0, min(352, int(centers[:, 0].mean() - 184)))
        img = cv2.resize(
            frame[top : top + 420, left : left + 368], (589, 672), interpolation=cv2.INTER_CUBIC
        )

        def xy(pt, left=left):
            return tuple(np.rint((np.array(pt) - [left, top]) * 1.6).astype(int))

        for k, center in enumerate(centers):
            if not enabled[k]:
                continue
            x, y = xy(center)
            if not (12 < y < 650 and 10 < x < 570):
                continue
            if k in refs[i]:
                cv2.circle(img, (x, y), 30, BG, 4, cv2.LINE_AA)
                cv2.circle(img, (x, y), 30, REF, 2, cv2.LINE_AA)
            for j, angle in enumerate((90, -90)):
                if pred[i, j] == k:
                    cv2.ellipse(img, (x, y), (36, 36), 0, angle, angle + 180, BG, 9, cv2.LINE_AA)
                    cv2.ellipse(
                        img, (x, y), (36, 36), 0, angle, angle + 180, COLORS[j], 6, cv2.LINE_AA
                    )
            tx = x + 44 if x >= 290 else x - 78
            cv2.rectangle(img, (tx - 5, y - 15), (tx + 27, y + 11), BG, -1)
            label(img, tx, y + 5, k, 0.53, WHITE if k in refs[i] else SUB)
        for j, col in enumerate(COLORS):
            x, y, c = body[i, j + 9]
            if c >= 0.20:
                point = xy((x, y))
                cv2.circle(img, point, 7, BG, -1, cv2.LINE_AA)
                cv2.circle(img, point, 5, col, -1, cv2.LINE_AA)
        out[:, :589] = img
        label(out, 617, 45, "CLIMB REPLAY", 0.89, WHITE, 2)
        label(out, 617, 82, f"{p}   /   {CLIPS[p]}   /   #{i}    {i / 25:.2f} s", 0.63, SUB)
        label(out, 617, 137, "HOLD ID", 0.47, SUB)
        for j, title in enumerate(("LEFT", "RIGHT")):
            label(out, 876 + 93 * j, 137, title, 0.54, COLORS[j], 2)
        for n, (title, arr) in enumerate(
            (
                ("Sequence", pred),
                ("Reference", refs),
                ("Nearest wrist", states["nearest"]),
                ("11-frame vote", states["majority"]),
            )
        ):
            y = 184 + n * 57
            if n % 2 == 0:
                cv2.rectangle(out, (610, y - 33), (1067, y + 15), PANEL, -1)
            label(out, 623, y, title, 0.66, REF if n == 1 else WHITE)
            for j in range(2):
                value = arr[i, j]
                label(
                    out,
                    884 + 93 * j,
                    y,
                    "-" if value < 0 else value,
                    0.76,
                    WHITE if value == refs[i, j] else WARN,
                    2,
                )
        label(out, 617, 412, "Sequence  /  reference", 0.60, SUB)
        lo, hi = (
            (start, stop) if writer is not None else (max(0, i - 100), min(len(pred) - 1, i + 100))
        )

        def pos(index, lo=lo, hi=hi):
            return int(681 + 372 * (index - lo) / (hi - lo + 1))

        for side in range(2):
            y = 447 + side * 68
            label(out, 619, y + 22, ("Left", "Right")[side], 0.5, COLORS[side])
            for a, (arr, col) in enumerate(((pred, COLORS[side]), (refs, REF))):
                vals = arr[lo : hi + 1, side]
                edge = np.r_[0, np.flatnonzero(np.diff(vals)) + 1, len(vals)]
                yy = y + a * 24
                cv2.rectangle(out, (681, yy - 9), (1053, yy + 10), PANEL, -1)
                for lft, end in zip(edge[:-1], edge[1:], strict=True):
                    if vals[lft] < 0:
                        continue
                    x1, x2 = pos(lo + lft), pos(lo + end)
                    cv2.rectangle(out, (x1, yy - 9), (x2 - 2, yy + 10), col, -1)
                    if x2 - x1 > 24:
                        label(out, x1 + 3, yy + 6, vals[lft], 0.48, BG)
        cv2.line(out, (pos(i), 429), (pos(i), 557), WHITE, 2)
        label(out, 618, 599, "Arc = estimated    Ring = reference", 0.6, WHITE)
        label(out, 618, 632, "Dot = wrist    Dash = no hold assigned", 0.53, SUB)
        if i in stills:
            assert cv2.imwrite(str(OUT / stills[i]), out, [cv2.IMWRITE_JPEG_QUALITY, 89])
        if writer is not None:
            writer.write(out)
    video.release()


if __name__ == "__main__":
    with VideoWriter(OUT / "review.mp4", fps=25, crf=21) as video:
        review("p3", 75, 199, 580, {88: "early.jpg", 108: "shared.jpg"}, video)
    review("p8", 115, 115, 325, {115: "split.jpg"})
    review("p9", 355, 355, 453, {355: "missed.jpg"})
    review("p9", 1386, 1386, 0, {1386: "brief.jpg"})
