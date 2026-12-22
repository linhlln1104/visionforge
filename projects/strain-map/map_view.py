"""Show the active grid in image coordinates and in its original material order."""

import cv2 as cv
import numpy as np
from logic import CELLS, COLS, ROWS

DARK = (35, 25, 16)
MINT = (189, 232, 88)
GOLD = (98, 198, 255)
MUTED = (192, 178, 158)
TEXT = (246, 244, 233)
LOST = (89, 83, 75)
LABELS = {"dark_gap": "Dark region", "sparse_grid": "Too few cells", "few_spans": "Too few spans"}
W, H = 1152, 720


def text(image, msg, x, y, size=0.55, color=TEXT, bold=False):
    cv.putText(
        image, msg, (x, y), cv.FONT_HERSHEY_SIMPLEX, size, color, 2 if bold else 1, cv.LINE_AA
    )


def paint(values):
    safe = np.nan_to_num(values)
    shades = cv.applyColorMap(np.uint8(np.clip(safe * 255 / 24, 0, 255)), cv.COLORMAP_TURBO)
    shades[~np.isfinite(values)] = LOST
    return shades


def position(index, total):
    return 78 + round(1037 * index / max(1, total - 1))


def chart(rows):
    view = np.full((H, W, 3), DARK, np.uint8)
    values = [r["gauge_percent"] for r in rows if r["gauge_percent"] is not None]
    lo = min(0, int(np.floor(min(values, default=0))))
    hi = max(1, int(np.ceil(max(values, default=0))))
    text(view, "STRAIN MAP", 24, 38, 0.79, MINT, True)
    text(view, "IN-PLANE EXTENSION", 226, 38, 0.57, MUTED)
    text(view, "Local extension on the initial grid", 24, 403, 0.58)
    text(view, "Grey = rejected", 442, 403, 0.52, MUTED)
    text(view, "0%", 752, 402, 0.48)
    view[390:403, 789:1060] = paint(np.tile(np.linspace(0, 24, 271), (13, 1)))
    text(view, "24%+", 1068, 402, 0.48)
    text(view, "Median extension by frame", 24, 590, 0.56, TEXT)
    text(view, "Gaps are withheld measurements", 828, 590, 0.50, MUTED)
    for label, y in [(hi, 613), (lo, 682)]:
        text(view, f"{label}%", 18, y + 5, 0.5, MUTED)
        cv.line(view, (78, y), (1115, y), LOST)
    text(view, "0", 74, 707, 0.47, MUTED)
    text(view, str(len(rows) - 1), 1080, 707, 0.47, MUTED)
    prev = None
    for row in rows:
        v = row["gauge_percent"]
        if v is None:
            prev = None
            continue
        p = (position(row["frame"], len(rows)), 682 - round((v - lo) * 69 / (hi - lo)))
        cv.line(view, prev or p, p, MINT, 2, cv.LINE_AA)
        prev = p
    return view


def dashboard(frame, index, count, base, points, reading):
    out = base.copy()
    top = cv.rotate(frame, cv.ROTATE_90_COUNTERCLOCKWISE)
    scale = min(1104 / top.shape[1], 264 / top.shape[0])
    w, h = round(top.shape[1] * scale), round(top.shape[0] * scale)
    x, y = (W - w) // 2, 58 + (264 - h) // 2
    out[y : y + h, x : x + w] = cv.cvtColor(
        cv.resize(top, (w, h), interpolation=cv.INTER_AREA), cv.COLOR_GRAY2BGR
    )
    text(out, f"FRAME   {index:04d}  /  {count - 1:04d}", 859, 38, 0.64)
    local = np.full((ROWS - 2, COLS), np.nan) if reading is None else reading.local
    shades = paint(local)
    if reading is None or reading.gauge is not None:
        p = points.reshape(ROWS, COLS, 2)
        screen = np.rint(
            np.stack(
                [x + p[:, :, 1] * scale, y + (frame.shape[1] - 1 - p[:, :, 0]) * scale], axis=-1
            )
        ).astype(np.int32)
        for j, i in np.argwhere(np.isfinite(local)):
            cv.circle(
                out, tuple(screen[j + 1, i]), 6, tuple(map(int, shades[j, i])), -1, cv.LINE_AA
            )
        for edge in (screen[0], screen[-1]):
            cv.polylines(out, [edge], False, MINT, 2, cv.LINE_AA)
    if reading is None:
        text(out, "REFERENCE", 24, 366, 0.85, MINT, True)
        text(out, "Initial gauge limits marked in green", 500, 364, 0.6)
    else:
        if reading.gauge is None:
            text(out, "WITHHELD", 24, 366, 0.84, GOLD, True)
            text(out, LABELS[reading.status], 245, 364, 0.64, GOLD)
        else:
            text(out, f"{reading.gauge:.2f}%", 24, 366, 0.98, MINT, True)
            text(out, "Median extension", 245, 364, 0.64)
        text(out, f"{reading.valid} / {CELLS} cells", 630, 364, 0.64)
        text(out, f"{reading.spans} / 9 spans", 930, 364, 0.64)
    # Rotate the material grid the same way as the specimen above.
    layer = cv.resize(shades.transpose(1, 0, 2)[::-1], (1104, 135), interpolation=cv.INTER_NEAREST)
    layer[::15] = DARK
    layer[:, ::48] = DARK
    out[417:552, 24:1128] = layer
    xp = position(index, count)
    cv.line(out, (xp, 605), (xp, 689), TEXT, 1, cv.LINE_AA)
    return out
