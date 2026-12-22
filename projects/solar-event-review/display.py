"""Render the camera view with the meter trace and two-frame review cards."""

import cv2
import numpy as np
from logic import MINUTE, SPAN
from PIL import Image, ImageDraw, ImageFont

BG = "#0B1520"
PANEL = "#132433"
GRID = "#2B414F"
WHITE = "#F0F7FA"
MUTED = "#A8BDCA"
TEAL = "#60E0C6"
CORAL = "#FFA379"
GAP = "#E8B9FF"


def clock(reading):
    """Display only explicitly supplied camera times, including signed day crossings."""
    if reading.camera_timestamp is None:
        return "Camera    Unknown"
    fmt = "%H:%M:%S"
    if reading.camera_timestamp.date() != reading.stamp.date():
        fmt = "%d %b %Y   %H:%M:%S"
    return f"Camera    {reading.camera_timestamp:{fmt}}     ({reading.offset_s:+d} s)"


def label(draw, x, y, text, size=20, color=WHITE, anchor="lm", bold=False):
    draw.text(
        (x, y),
        text,
        fill=color,
        font=ImageFont.load_default(size=size),
        anchor=anchor,
        stroke_width=int(bold),
    )


def board(title, date, height=720):
    image = Image.new("RGB", (1280, height), BG)
    draw = ImageDraw.Draw(image)
    draw.ellipse((34, 32, 58, 56), fill=CORAL)
    label(draw, 77, 44, title, 33, bold=True)
    label(draw, 1244, 44, date, 26, MUTED, "rm")
    return image, draw


def photo(frame):
    """Colour conversion and letterboxing only, with no crop."""
    h, w = frame.shape[:2]
    scale = 600 / max(h, w)
    shape = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(frame, shape, interpolation=cv2.INTER_AREA)
    square = Image.new("RGB", (600, 600), BG)
    square.paste(
        Image.fromarray(resized[:, :, ::-1]), ((600 - shape[0]) // 2, (600 - shape[1]) // 2)
    )
    return square


def trace(readings, drops, gaps):
    """Prepare the full, static trace once. A gap breaks the line."""
    image = Image.new("RGB", (600, 600), PANEL)
    d = ImageDraw.Draw(image)
    first, last = readings[0].stamp, readings[-1].stamp
    scale = max(1, (last - first) / MINUTE)
    ceiling = max(1, max((r.kw or 0) for r in readings) * 1.04)
    left, right, top, bottom = 74, 563, 179, 362
    xs = [round(left + (right - left) * ((r.stamp - first) / MINUTE) / scale) for r in readings]
    ys = [round(bottom - (bottom - top) * ((r.kw or 0) / ceiling)) for r in readings]
    label(d, 27, 140, "METER TRACE    /    kW", 16, MUTED)
    if gaps:
        label(d, right, 140, f"Missing data     {sum(g.minutes for g in gaps)} min", 17, GAP, "rm")
        for gap in gaps:
            start = left + (right - left) * ((gap.start - first) / MINUTE - 0.5) / scale
            end = left + (right - left) * ((gap.end - first) / MINUTE + 0.5) / scale
            a = max(left, min(right - 3, round(start)))
            b = max(a + 3, min(right, round(end)))
            d.rectangle((a, top, b, bottom), fill="#45314F")
            d.rectangle((a, top - 6, b, top - 2), fill=GAP)
    else:
        label(d, right, 140, "Full recording", 17, MUTED, "rm")
    for fraction in (0, 0.5, 1):
        y = bottom - round((bottom - top) * fraction)
        d.line((left, y, right, y), GRID, 1)
        label(d, left - 13, y, f"{ceiling * fraction:.1f}", 16, MUTED, "rm")
    for i, r in enumerate(readings):
        if r.kw is None:
            continue
        if i and readings[i - 1].kw is not None and r.stamp - readings[i - 1].stamp == MINUTE:
            d.line((xs[i - 1], ys[i - 1], xs[i], ys[i]), TEAL, 3)
        d.ellipse((xs[i] - 1, ys[i] - 1, xs[i] + 1, ys[i] + 1), fill=TEAL)
    for drop in drops:
        x, y = xs[drop.peak], ys[drop.peak]
        d.ellipse((x - 6, y - 6, x + 6, y + 6), fill=CORAL, outline=PANEL, width=2)
    for x, t, anchor in [(left, first, "lm"), (right, last, "rm")]:
        label(d, x, 384, t.strftime("%d %b  %H:%M"), 17, MUTED, anchor)
    d.line((26, 413, 574, 413), GRID)
    label(d, 28, 440, "MEASURED DROPS", 17, CORAL)
    label(d, right, 440, f"{len(drops)} in recording", 17, MUTED, "rm")
    if not drops:
        label(d, 28, 509, "No qualifying drops", 23)
        label(d, 28, 552, "Only complete 5-minute intervals are compared.", 18, MUTED)
    return image, xs, ys


def dashboard(frame, i, readings, losses, drops, chart):
    r = readings[i]
    image, d = board("Solar event review", "")
    label(d, 1244, 27, r.stamp.strftime("Meter    %d %b %Y     %H:%M"), 23, WHITE, "rm")
    label(d, 1244, 61, clock(r), 21, MUTED, "rm")
    image.paste(photo(frame), (28, 92))
    base, xs, ys = chart
    panel = base.copy()
    p = ImageDraw.Draw(panel)
    loss = losses[i - SPAN] if i >= SPAN else None
    label(p, 28, 30, "MEASURED POWER", 16, MUTED)
    label(p, 28, 79, f"{r.kw:.2f} kW" if r.kw is not None else "Missing", 42, WHITE, bold=True)
    label(p, 563, 30, "CHANGE SINCE 5 MIN AGO", 16, MUTED, "rm")
    label(
        p,
        563,
        79,
        ("Data gap" if i >= SPAN else "N/A") if loss is None else f"{-loss:+.2f} kW",
        32,
        GAP if loss is None else CORAL if loss > 0 else TEAL,
        "rm",
    )
    x, y = xs[i], ys[i]
    p.line((x, 167, x, 365), WHITE, 2)
    if r.kw is not None:
        p.ellipse((x - 7, y - 7, x + 7, y + 7), fill=WHITE, outline=BG, width=2)
    if drops:
        active = next((k for k, event in enumerate(drops) if event.after >= i), len(drops) - 1)
        start = max(0, min(active - 1, len(drops) - 3))
        for row, event in enumerate(drops[start : start + 3]):
            ypos = 482 + row * 41
            focused = event.peak <= i <= event.after
            color = CORAL if focused else WHITE
            if focused:
                p.rounded_rectangle((16, ypos - 18, 582, ypos + 18), 7, "#413638")
            label(p, 28, ypos, f"{start + row + 1:02d}", 20, color)
            a, b = readings[event.peak].stamp, readings[event.after].stamp
            label(p, 92, ypos, f"{a:%d %b   %H:%M}   -   {b:%H:%M}", 20, color)
            label(p, 563, ypos, f"-{losses[event.peak]:.2f} kW", 21, color, "rm")
    image.paste(panel, (652, 92))
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def comparison(event, number, pair, readings, loss):
    image, d = board(f"Measured drop   /   {number:02d}", f"-{loss:.2f} kW  in  5 min", 800)
    for offset, index in [(28, event.peak), (652, event.after)]:
        r = readings[index]
        image.paste(pair[index], (offset, 82))
        d.rectangle((offset, 682, offset + 599, 780), PANEL)
        label(d, offset + 18, 710, r.stamp.strftime("Meter    %d %b %Y    %H:%M"), 22, MUTED)
        label(d, offset + 575, 710, f"{r.kw:.2f} kW", 27, WHITE, "rm")
        label(d, offset + 18, 752, clock(r), 22, TEAL if r.camera_timestamp else MUTED)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
