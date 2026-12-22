"""Source, two equally zoomed crops and their measurements. Only the right crop is shifted."""

from __future__ import annotations

import cv2
import numpy as np
from logic import Box, Fit

MINT = (188, 221, 54)
GOLD = (76, 182, 248)
WHITE = (248, 247, 243)
GRAY = (180, 165, 149)
GRID = (64, 54, 47)
DARK = (26, 20, 15)
AA = cv2.LINE_AA


def label(image, x, y, text, scale=0.54, color=WHITE, thick=1):
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, AA)


def crop(frame, box: Box):
    x0, y0, x1, y1 = box
    return cv2.cvtColor(frame[y0:y1 + 1, x0:x1 + 1], cv2.COLOR_BGR2GRAY)


def fit_inside(width, height, target_width, target_height):
    factor = min(target_width / width, target_height / height)
    return max(1, round(width * factor)), max(1, round(height * factor))


def trace(img, xs, ys, color, thickness=1):
    pts = np.column_stack([xs, ys])
    cv2.polylines(img, [np.rint(pts).astype(np.int32)], False, color, thickness, AA)


def layout(fit: Fit, box: Box):
    img = np.full((720, 1280, 3), DARK, np.uint8)
    x0, y0, x1, y1 = box
    label(img, 32, 50, "Motion magnification", 1.02, WHITE, 2)
    label(img, 32, 80, f"{x1-x0+1} x {y1-y0+1} px window   /   Horizontal motion", 0.56, GRAY)
    if fit.reason:
        label(img, 548, 51, "Measurement withheld", 0.92, GOLD, 2)
        label(img, 548, 80, fit.reason, 0.62)
    else:
        label(img, 548, 50, f"{fit.hz:.3f} Hz", 1.0, MINT, 2)
        label(img, 548, 80, "APPARENT FREQUENCY", 0.47, MINT)
        label(img, 807, 50, f"{fit.peak_px:.3f} px", 1.0, GOLD, 2)
        label(img, 807, 80, "PEAK AMPLITUDE", 0.47, GOLD)
        label(img, 1096, 50, f"{fit.gain:.2f}x", 1.0, WHITE, 2)
        label(img, 1096, 80, "MOTION GAIN", 0.47)
    label(img, 32, 121, "01    SOURCE")
    label(img, 548, 121, "02    INPUT")
    label(img, 914, 121, "03    AMPLIFIED" if not fit.reason else "03    UNCHANGED")
    msg = ("Same zoom in both views. Only the fitted motion is amplified." if not fit.reason
           else "Choose a bright detail with dark margins and several cycles.")
    label(img, 548, 427, msg, 0.54)
    rate_note = f"{fit.rate:.2f} fps on average. Half-rate {fit.rate / 2:.2f} Hz."
    label(img, 548, 457, rate_note if fit.rate else "Sampling rate unavailable.", 0.55, GRAY)
    label(img, 548, 488, "Aliasing can hide faster motion. Check with a faster camera.", 0.54, GOLD)
    label(img, 32, 540, "Position, relative to mean", 0.55, MINT)
    if not fit.reason:
        label(img, 300, 540, "Sinusoidal fit", 0.55, GOLD)
    label(img, 828, 540, "Normalised spectral power", 0.55)
    for y in (558, 605, 652):
        cv2.line(img, (32, y), (766, y), GRID, 1)
        cv2.line(img, (828, y), (1244, y), GRID, 1)
    if np.isfinite(fit.x).all() and fit.span:
        horizontal = 32 + (fit.time - fit.time[0]) / fit.span * 734
        displacement = fit.x - fit.x.mean()
        extent = max(np.max(np.abs(displacement)), np.max(np.abs(fit.wave)), 0.01)
        label(img, 526, 540, f"Range  +/- {extent:.3f} px", 0.48, GRAY)
        trace(img, horizontal, 605 - displacement * (47 / extent), MINT, 2)
        if not fit.reason:
            trace(img, horizontal, 605 - fit.wave * (47 / extent), GOLD)
    label(img, 32, 685, "0 s", 0.49, GRAY)
    label(img, 679, 685, f"{fit.span:.2f} s", 0.49, GRAY)
    if fit.frequency.size:
        fx = np.linspace(828, 1244, len(fit.frequency))
        fy = 652 - 94 * fit.power
        trace(img, fx, fy, MINT, 2)
        if not fit.reason:
            i = np.argmax(fit.power)
            cv2.circle(img, (round(fx[i]), round(fy[i])), 4, GOLD, -1, AA)
        label(img, 828, 685, f"{fit.frequency[0]:g} Hz", 0.49, GRAY)
        label(img, 1150, 685, f"{fit.frequency[-1]:g} Hz", 0.49, GRAY)
    else:
        label(img, 860, 612, "No spectrum available", 0.54, GRAY)
    return img


def details(img, patch, shift):
    """Taper edges to the padding colour on both views. The shift is in source pixels."""
    h, w = patch.shape
    dw, dh = fit_inside(w, h, 330, 256)
    enlarged = cv2.resize(patch, (dw, dh), interpolation=cv2.INTER_CUBIC)
    edge = np.minimum(np.arange(dw), np.arange(dw)[::-1])
    taper = np.minimum(1, edge / max(1, dw * 0.06))
    center = float(np.median(patch))
    enlarged = np.rint(center + taper * (enlarged - center)).astype(np.uint8)
    y = 135 + (256 - dh) // 2
    for left, dx in [(548, 0), (914, shift * dw / w)]:
        x = left + (330 - dw) // 2
        transform = np.float32([[1, 0, dx], [0, 1, 0]])
        view = cv2.warpAffine(enlarged, transform, (dw, dh), borderValue=center)
        img[y:y + dh, x:x + dw] = cv2.convertScaleAbs(view, alpha=1.8)[..., None]
        for start, end in [(y - 4, y + 5), (y + dh + 4, y + dh - 5)]:
            cv2.line(img, (left + 165, start), (left + 165, end), MINT, 2)


def compose(base, frame, box: Box, fit: Fit, i: int):
    out = base.copy()
    h, w = frame.shape[:2]
    dw, dh = fit_inside(w, h, 480, 360)
    x, y = 32 + (480 - dw) // 2, 135 + (360 - dh) // 2
    out[y:y + dh, x:x + dw] = cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_AREA)
    x0, y0, x1, y1 = box
    cv2.rectangle(out, (x + round(x0 * dw / w) - 2, y + round(y0 * dh / h) - 2),
                  (x + round((x1 + 1) * dw / w) + 2, y + round((y1 + 1) * dh / h) + 2),
                  MINT, 2, AA)
    label(out, 389, 121, f"{fit.time[i]:.3f} s", 0.55, MINT)
    cursor = round(32 + 734 * (fit.time[i] - fit.time[0]) / max(fit.span, 1e-9))
    cv2.line(out, (cursor, 555), (cursor, 655), WHITE, 1)
    details(out, crop(frame, box), (fit.gain - 1) * fit.wave[i])
    return out
