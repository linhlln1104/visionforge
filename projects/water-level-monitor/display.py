"""Annotated footage, a time plot with holes for rejected frames, and a review strip."""

import cv2
import numpy as np
from logic import Reading, Staff

INK = (38, 26, 15)
PANEL = (56, 41, 24)
SEA = (190, 226, 66)
WHITE = (249, 246, 232)
GREY = (196, 173, 145)
AMBER = (70, 181, 250)
CORAL = (112, 109, 255)
GRID = (81, 64, 42)


def text(img, msg, x, y, size=0.55, colour=WHITE, thickness=1):
    cv2.putText(img, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, thickness, cv2.LINE_AA)


def fit(frame, width, height):
    h, w = frame.shape[:2]
    scale = min(width / w, height / h)
    x, y = max(1, round(w * scale)), max(1, round(h * scale))
    out = np.full((height, width, 3), INK, np.uint8)
    left, top = (width - x) // 2, (height - y) // 2
    out[top : top + y, left : left + x] = cv2.resize(frame, (x, y), interpolation=cv2.INTER_AREA)
    return out


def marked(frame, reading: Reading, gauge: Staff, accent=None):
    out = frame.copy()
    if reading.point is None:
        return out
    x, y = reading.point
    accent = accent or (SEA if reading.confidence == "strong" else AMBER)
    # Two pointers leave the waterline visible between them.
    for sign in (-1, 1):
        near = x + sign * (gauge.width // 2 + 6)
        far = near + sign * max(gauge.width, frame.shape[1] // 5)
        for colour, thickness in [(INK, 6), (accent, 3)]:
            cv2.line(out, (near, y), (far, y), colour, thickness, cv2.LINE_AA)
        cv2.circle(out, (near, y), 5, accent, -1, cv2.LINE_AA)
    return out


def tile(marked_frame, staff, row):
    x0, y0 = staff.point(0.3)
    x1, y1 = staff.point(1)
    pad = max(staff.width, (y1 - y0) // 4)
    crop = marked_frame[y0:y1, max(0, min(x0, x1) - pad) : max(x0, x1) + pad]
    t = np.full((280, 180, 3), PANEL, np.uint8)
    t[27:240, 4:176] = fit(crop, 172, 213)
    text(t, f"#{row['frame']}  {row['clock']}", 8, 19, 0.45)
    if row["level_cm"] is None:
        text(t, row["status"], 6, 265, 0.49, CORAL)
    else:
        accent = SEA if row["confidence"] == "strong" else AMBER
        text(t, f"{row['level_cm']:.1f} cm", 8, 265, 0.48, WHITE)
        text(t, row["confidence"].upper(), 96, 265, 0.45, accent)
    return t


def sheet(tiles):
    cols = min(len(tiles), 6)
    blank = np.full_like(tiles[0], INK)
    blocks = tiles + [blank] * (-len(tiles) % cols)
    return np.vstack([np.hstack(blocks[i : i + cols]) for i in range(0, len(blocks), cols)])


def chart(rows, width=1100, height=450):
    """Chart uses the capture clock for a time lapse, playback seconds otherwise."""
    screen = np.full((height, width, 3), PANEL, np.uint8)
    text(screen, "LEVEL  /  cm", 18, 32, 0.52, WHITE)
    text(screen, "Strong", 161, 32, 0.46, SEA)
    text(screen, "Review", 223, 32, 0.46, AMBER)
    text(screen, "Gap", 293, 32, 0.46, CORAL)
    axis = "UTC+8" if rows[0]["captured_at"] else "video time"
    text(screen, axis, width - 115, 32, 0.48, GREY)
    vals = [r["level_cm"] for r in rows if r["level_cm"] is not None]
    if not vals:
        text(screen, "No readable frames", 25, height // 2, 0.65, AMBER)
        return screen
    middle = (min(vals) + max(vals)) / 2
    span = max(4, 1.25 * (max(vals) - min(vals)))
    left, right, bottom, top = 78, width - 31, height - 44, 60
    for level in np.linspace(middle - span / 2, middle + span / 2, 5):
        y = round(bottom - (level - middle + span / 2) / span * (bottom - top))
        cv2.line(screen, (left, y), (right, y), GRID, 1)
        text(screen, f"{level:.1f}", 11, y + 5, 0.47, GREY)
    total = rows[-1]["elapsed_s"] - rows[0]["elapsed_s"]
    previous = None
    for i, row in enumerate(rows):
        x = round(left + (right - left) * (row["elapsed_s"] - rows[0]["elapsed_s"]) / (total or 1))
        if i == 0 or i == len(rows) - 1:
            text(
                screen,
                row["clock"],
                max(left - 25, min(x - 24, right - 57)),
                height - 15,
                0.45,
                GREY,
            )
        if row["level_cm"] is None:
            cv2.line(screen, (x, bottom - 4), (x, bottom + 4), CORAL, 2)
            previous = None
            continue
        y = round(bottom - (row["level_cm"] - middle + span / 2) / span * (bottom - top))
        if previous and row["frame"] == rows[i - 1]["frame"] + 1:
            cv2.line(screen, previous, (x, y), GREY, 1, cv2.LINE_AA)
        previous = (x, y)
        cv2.circle(
            screen,
            (x, y),
            6 if i == len(rows) - 1 else 4,
            SEA if row["confidence"] == "strong" else AMBER,
            -1,
            cv2.LINE_AA,
        )
    return screen


def dashboard(frame, rows, low, high):
    current = rows[-1]
    out = np.full((720, 1280, 3), INK, np.uint8)
    out[:, :768] = fit(frame, 768, 720)
    text(out, "STAFF GAUGE", 798, 53, 0.76, SEA, 2)
    text(out, f"#{current['frame']:04d}", 1142, 53, 0.65, GREY)
    caption = (
        f"02 JUL 2023     {current['clock']}   UTC+8"
        if current["captured_at"]
        else f"Video time    {current['clock']}"
    )
    text(out, caption, 798, 95, 0.65)
    if current["level_cm"] is None:
        text(out, "NO READING", 798, 185, 1.55, CORAL, 3)
        text(out, current["status"], 798, 238, 0.7, CORAL)
    else:
        text(out, f"{current['level_cm']:.1f} cm", 798, 185, 1.9, WHITE, 3)
        accent = SEA if current["confidence"] == "strong" else AMBER
        text(
            out, f"{current['confidence'].upper()}  /  {current['reason']}", 798, 238, 0.67, accent
        )
    out[276:583, 790:1258] = chart(rows[-300:], 468, 307)
    text(out, f"Calibrated band     {low:.1f} - {high:.1f} cm", 798, 638, 0.63, WHITE)
    text(out, "Check the pointers against the water", 798, 680, 0.57, GREY)
    return out
