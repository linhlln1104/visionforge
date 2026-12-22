"""Render the frozen measurements in the initial grid, without gap filling."""

import csv

import cv2 as cv
import imageio_ffmpeg as ffmpeg
import numpy as np
from pilot import CACHE, HOME, frames

WHITE = (236, 245, 246)
MINT = (183, 230, 84)
SUB = (185, 175, 164)
GAP = (95, 92, 88)
W, H = 1104, 684


def text(img, msg, x, y, size=0.57, color=WHITE):
    cv.putText(img, msg, (x, y), cv.FONT_HERSHEY_SIMPLEX, size, color, 1, cv.LINE_AA)


def colors(x):
    return cv.applyColorMap(np.uint8(np.clip(x * 255 / 24, 0, 255)), cv.COLORMAP_TURBO)


def view(code, table, idx, frame, p, local):
    row = table[idx - 1]
    good = bool(row["gauge_percent"])
    can = np.full((H, W, 3), (30, 24, 18), np.uint8)
    text(can, "AA5086   /   TENSILE TEST  " + code[-2:], 22, 34, 0.72)
    text(can, f"PNG {idx:04d}  /  {len(table):04d}", 883, 34, 0.58, SUB)
    top = cv.rotate(frame, cv.ROTATE_90_COUNTERCLOCKWISE)
    scale = min(1056 / top.shape[1], 256 / top.shape[0])
    width, height = round(top.shape[1] * scale), round(top.shape[0] * scale)
    x, y = (W - width) // 2, 52 + (256 - height) // 2
    can[y : y + height, x : x + width] = cv.cvtColor(
        cv.resize(top, (width, height), interpolation=cv.INTER_AREA), cv.COLOR_GRAY2BGR
    )
    p = p.reshape(25, 9, 2)
    if good:
        overlay = can.copy()
        paint = colors(np.nan_to_num(local))
        for j, i in np.argwhere(np.isfinite(local)):
            a, b = p[j + 1, i]
            point = round(x + b * scale), round(y + (frame.shape[1] - 1 - a) * scale)
            cv.circle(overlay, point, 6, tuple(int(c) for c in paint[j, i]), -1, cv.LINE_AA)
        can = cv.addWeighted(overlay, 0.9, can, 0.1, 0)
        for pts in [p[0], p[-1]]:
            loc = np.float32(
                [[x + b * scale, y + (frame.shape[1] - 1 - a) * scale] for a, b in pts]
            )
            cv.polylines(can, [np.rint(loc).astype(np.int32)], False, MINT, 2, cv.LINE_AA)
    v = f"{float(row['gauge_percent']):.2f}%" if good else "WITHHELD"
    text(can, "Median extension    " + v, 24, 343, 0.70, MINT if good else (76, 172, 255))
    text(can, f"{row['valid_cells']} / 207 cells", 460, 343)
    text(can, "Grey = rejected", 854, 343, 0.56, SUB)
    grid = local.T[::-1].copy()
    colors_map = colors(np.nan_to_num(grid))
    colors_map[np.isnan(grid)] = GAP
    # Material coordinates. Use the same grid after loss of tracking.
    for i in range(9):
        for j in range(23):
            left, t = 24 + 46 * j, 364 + 16 * i
            can[t : t + 15, left : left + 45] = colors_map[i, j]
    text(can, "Local extension on initial grid", 24, 537, 0.55, SUB)
    can[518:532, 426:1027] = colors(np.tile(np.linspace(0, 24, 601), (14, 1)))
    text(can, "0%", 383, 531, 0.50)
    text(can, "24%+", 1034, 531, 0.49)
    text(can, "Median extension by image", 24, 574, 0.51, SUB)
    text(can, "0", 15, 663, 0.45, SUB)
    text(can, str(len(table)), 1045, 663, 0.45, SUB)
    cv.line(can, (44, 651), (1034, 651), GAP, 1)

    def coord(n):
        return round(44 + n * 990 / len(table))

    for i, r in enumerate(table):
        if r["gauge_percent"]:
            v = float(r["gauge_percent"])
            cv.circle(can, (coord(i + 1), int(650 - 3 * v)), 1, MINT, -1)
    cv.line(can, (coord(idx), 575), (coord(idx), 655), WHITE, 1)
    text(can, "Reyne & Manach   /   CC BY 4.0   /   VisionForge review", 352, 674, 0.43, SUB)
    return can


def render(code, keyframes, video=False):
    with (HOME / f"{code}.csv").open(encoding="utf8") as stream:
        table = list(csv.DictReader(stream))
    z = np.load(CACHE / f"{code}.npz")
    loc, points = z["local"], z["coords"]
    if video:
        movie = ffmpeg.write_frames(
            str(HOME / "review.mp4"),
            (W, H),
            fps=16,
            codec="libx264",
            macro_block_size=1,
            output_params=["-crf", "23"],
        )
        movie.send(None)
    try:
        for idx, im in frames(code):
            publish = video and idx and (idx % 5 == 0 or idx >= 511)
            if idx in keyframes or publish:
                image = view(code, table, idx, im, points[idx - 1], loc[idx - 1])
                if idx in keyframes:
                    assert cv.imwrite(str(HOME / f"{code}-{idx:04d}.jpg"), image)
                if publish:
                    for _ in range(6 if idx >= 511 else 1):
                        movie.send(cv.cvtColor(image, cv.COLOR_BGR2RGB).tobytes())
    finally:
        if video:
            movie.close()


if __name__ == "__main__":
    render("1e-1mac01", [120])
    render("1e-1mac02", [260, 460, 513, 516], True)
