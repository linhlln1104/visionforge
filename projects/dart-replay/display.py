"""Aligned camera pairs. Mark only what each individual camera proposed."""

import cv2
import numpy as np
from logic import REASONS

DARK = (44, 31, 16)
PANEL = (63, 48, 32)
MINT = (189, 229, 93)
AMBER = (94, 202, 255)
MILK = (255, 250, 237)
MUTED = (202, 184, 162)


def text(frame, msg, xy, scale=0.65, ink=MILK, bold=1):
    cv2.putText(frame, msg, xy, cv2.FONT_HERSHEY_DUPLEX, scale, ink, bold, cv2.LINE_AA)


def crop(frame, center, marked, size=(448, 252)):
    """Return a magnified patch or entire view. Keep the actual tip centre unobscured."""
    w, h = size
    if center is None:
        return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    scale = 2.05 * 1280 / frame.shape[1]
    transform = np.column_stack(
        (scale * np.eye(2), np.array([w / 2, h / 2]) - np.array(center) * scale)
    )
    part = cv2.warpAffine(frame, transform, size, borderValue=DARK)
    if marked:
        for ink, thickness in ((DARK, 6), (MINT, 3)):
            cv2.circle(part, (w // 2, h // 2), 29, ink, thickness, cv2.LINE_AA)
    return part


def view(before, after, row, targets):
    out = np.full((816, 1440, 3), DARK, np.uint8)
    step = row["step"]
    reason = row["reason"]
    in_play = step in (1, 2, 3)
    ink = MINT if row["suggestion"] else AMBER if in_play else MUTED
    text(out, f"DART REPLAY    /    GROUP {row['group']:02d}", (36, 43), 0.72, MINT, 2)
    title = f"Dart {step}" if in_play else "Board setup" if step == 0 else "Dart removal"
    text(out, title, (33, 108), 1.63, MILK, 3)
    text(out, REASONS[reason], (430, 98), 0.75, ink)
    badge = (
        f"CHECK   {row['suggestion']}"
        if row["suggestion"]
        else "ON HOLD"
        if in_play
        else f"{row['calibrated']} / 3 READY"
        if not step
        else "NO SCORE"
    )
    cv2.rectangle(out, (1168, 49), (1404, 117), ink, -1)
    text(out, badge, (1191, 93), 0.81, DARK, 2)
    for i, image in enumerate(after):
        left = 36 + 460 * i
        label = row[f"cam{i}"]
        cv2.rectangle(out, (left, 147), (left + 447, 199), PANEL, -1)
        text(out, f"CAM  {i}", (left + 14, 181), 0.67, MUTED)
        hint = label if label else ("Ready" if not step else "Unclear" if in_play else "-")
        text(out, hint, (left + 301, 182), 0.84, ink, 2)
        if not step:
            out[201:453, left : left + 448] = crop(image, None, False)
            if targets[i] is None:
                text(out, "Check the board", (left + 36, 545), 0.94, AMBER, 2)
            else:
                align = np.array([[0.55, 0, 224], [0, 0.55, 126], [0, 0, 1]])
                out[462:714, left : left + 448] = cv2.warpPerspective(
                    image, align @ targets[i], (448, 252), borderValue=PANEL
                )
                cv2.rectangle(out, (left, 462), (left + 101, 498), DARK, -1)
                text(out, "20 UP", (left + 13, 487), 0.61, MINT)
            continue
        for j, frame in enumerate((before[i], image)):
            y = 201 + j * 261
            out[y : y + 252, left : left + 448] = crop(
                frame, targets[i], j == 1 and label not in ("", "offline")
            )
            cv2.rectangle(out, (left, y), (left + 111, y + 34), DARK, -1)
            text(out, "AFTER" if j else "BEFORE", (left + 13, y + 24), 0.61)
    if row["wire_mm"] is not None:
        text(out, f"{row['wire_mm']:.2f} mm to wire*", (36, 774), 0.68, ink, 2)
    else:
        text(out, "No auto scoring", (36, 774), 0.71, ink, 2)
    note = (
        "Ring = candidate tip    /    *Estimated on a nominal board"
        if in_play
        else "Compare the same three cameras across five stills"
    )
    text(out, note, (327, 774), 0.61, MUTED)
    text(out, f"FRAME  {row['frame']:03d}", (1260, 774), 0.62, MUTED)
    return out
