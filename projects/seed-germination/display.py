"""Review a dish beside its independent readings over capture time."""

import cv2
import numpy as np

PAPER = (246, 249, 248)
INK = (47, 45, 21)
MUTED = (103, 100, 73)
TEAL = (101, 110, 3)
MINT = (185, 242, 76)
AMBER = (20, 111, 172)
BORDER = (219, 227, 216)


def text(image, msg, x, y, size=0.55, color=INK, weight=1):
    cv2.putText(image, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)


def plot(image, rows, position=None):
    # One point per image. Gaps are never bridged.
    left, top, right, bottom = 734, 347, 1140, 527
    span = max(1, len(rows) - 1)
    for v in [0, 50, 100]:
        y = bottom - round(v * (bottom - top) / 100)
        cv2.line(image, (left, y), (right, y), BORDER)
        text(image, f"{v}%", 679, y + 5, 0.44, MUTED)
    for j in sorted({0, span // 2, len(rows) - 1}):
        x = left + round((right - left) * j / span)
        text(image, f"{rows[j].hours:g}h", x - 17, bottom + 27, 0.44, MUTED)
    prev = None
    for j, r in enumerate(rows):
        x = left + round((right - left) * j / span)
        if position == j:
            cv2.line(image, (x, top - 6), (x, bottom + 4), INK, 1, cv2.LINE_AA)
        if r.percent is None:
            cv2.drawMarker(image, (x, bottom + 5), AMBER, cv2.MARKER_TILTED_CROSS, 8, 2)
            prev = None
            continue
        point = (x, bottom - round(r.percent * (bottom - top) / 100))
        if prev is not None:
            cv2.line(image, prev, point, TEAL, 2, cv2.LINE_AA)
        cv2.circle(image, point, 3 if r.review else 1, AMBER if r.review else TEAL, -1, cv2.LINE_AA)
        if position == j:
            cv2.circle(image, point, 8, INK, 2, cv2.LINE_AA)
        prev = point


def view(frame, seeds, rows, i, tips=()):
    h, w = frame.shape[:2]
    scale = 624 / max(w, h)
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    panel = np.full((704, 1184, 3), PAPER, np.uint8)
    panel[:, :656] = INK
    tile = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
    for b in seeds:
        a, c = (round(b.left * sw), round(b.top * sh)), (round(b.right * sw), round(b.bottom * sh))
        cv2.rectangle(tile, a, c, INK, 4, cv2.LINE_AA)
        cv2.rectangle(tile, a, c, MINT if b.label == 2 else PAPER, 2, cv2.LINE_AA)
        if b in tips:
            cv2.rectangle(tile, (a[0] - 5, a[1] - 5), (c[0] + 5, c[1] + 5), (58, 175, 255), 3)
    x, y = 16 + (624 - sw) // 2, 16 + (624 - sh) // 2
    panel[y : y + sh, x : x + sw] = tile
    text(panel, f"MAIZE    /    FRAME INDEX {i}", 20, 680, 0.52, PAPER)
    text(panel, "Mint boxes mark visible sprouts", 335, 680, 0.54, MINT)
    row = rows[i]
    text(panel, "GERMINATION    /    ONE DISH", 683, 51, 0.54, TEAL, 2)
    text(panel, f"{row.hours:g} h", 1003, 52, 0.75, INK, 2)
    value = f"{row.percent:g}%" if row.percent is not None else "--"
    text(panel, value, 680, 162, 2.26, INK, 5)
    text(panel, f"{row.sprouted} sprouted   /   {row.found} seeds detected", 685, 211, 0.70, INK, 2)
    cv2.line(panel, (684, 249), (1155, 249), BORDER, 1)
    text(panel, "SHARE BY CAPTURE HOUR", 685, 300, 0.55, TEAL, 2)
    plot(panel, rows, i)
    cv2.rectangle(
        panel, (681, 583), (1157, 676), (218, 237, 250) if row.review else (233, 241, 231), -1
    )
    text(
        panel,
        f"Review  /  {row.review}" if row.review else "No count change flagged",
        695,
        618,
        0.62,
        AMBER if row.review else TEAL,
        2,
    )
    detail = (
        "Amber outline = check only. Count unchanged."
        if tips
        else ("Amber dots mark images to check.")
    )
    text(panel, detail, 695, 651, 0.50, MUTED)
    return panel
