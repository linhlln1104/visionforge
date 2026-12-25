"""The logbook of the plant: the power curve over the clock, one record per measured drop with the
sky before and after it, and a cause that only a person can give (``core/logbook.py``).

The program measures how much the power fell. It does not know why, so every drop starts as
"not answered" and waits for a person.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from display import label
from logic import MINUTE, SPAN, Drop, Gap, Reading
from PIL import Image, ImageDraw

from core.logbook import Curve, Entry, LogbookPage, Result, Span, Total, Value, photo, write_logbook

OPEN = "not answered"
CAUSES = (OPEN, "cloud", "plant or meter", "cannot tell")
MISSING = {"Blank kW": "No power value", "Missing timestamp": "Minutes missing"}
SKY = 640
"""Width in pixels of the sky pictures kept while the video runs."""

Sky = Mapping[int, bytes]
"""Frame number -> JPEG, for every minute from the start to the end of every drop."""


def sky_photo(frame: np.ndarray) -> bytes:
    return photo(frame, SKY, quality=88)


def tiles(sky: Sky, readings: Sequence[Reading], frames: Sequence[int], columns: int,
          size: int) -> bytes:
    """The sky of several minutes in one picture, each with its meter time and power."""
    gap, bar, text = 8, 56, 34
    rows = -(-len(frames) // columns)
    sheet = Image.new("RGB", (columns * (size + gap) - gap, rows * (size + bar + gap) - gap),
                      "#0E0A1A")
    draw = ImageDraw.Draw(sheet)
    for place, index in enumerate(frames):
        picture = cv2.imdecode(np.frombuffer(sky[index], np.uint8), cv2.IMREAD_COLOR)
        height, width = picture.shape[:2]
        scale = size / max(height, width)
        small = cv2.resize(picture, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
        x, y = (place % columns) * (size + gap), (place // columns) * (size + bar + gap)
        sheet.paste(Image.fromarray(small[:, :, ::-1]),
                    (x + (size - small.shape[1]) // 2, y + (size - small.shape[0]) // 2))
        reading = readings[index]
        middle = y + size + bar // 2
        label(draw, x + 10, middle, f"{reading.stamp:%H:%M}", text, "#CBC7DF")
        label(draw, x + size - 10, middle, f"{reading.kw:.2f} kW", text, "#F1EEFB", "rm")
    return photo(cv2.cvtColor(np.asarray(sheet), cv2.COLOR_RGB2BGR), sheet.width)


def minutes(count: int) -> str:
    return f"{count} min" if count < 120 else f"{count // 60} h {count % 60} min"


def day(stamp: datetime) -> str:
    return f"{stamp.day} {stamp:%b %Y}"


def return_text(readings: Sequence[Reading], drop: Drop, gaps: Sequence[Gap]) -> str:
    """When the meter showed the power from before the drop again."""
    before, after = readings[drop.peak], readings[drop.after]
    back = next((r for r in readings[drop.after + 1:]
                 if r.kw is not None and r.kw >= before.kw), None)
    until = (back or readings[-1]).stamp
    clock = f"{until:%H:%M}" if until.date() == after.stamp.date() else \
        f"{until:%H:%M} on {day(until)}"
    text = f"not by {clock}, the end of the data" if back is None else \
        f"{clock}, {minutes((until - after.stamp) // MINUTE)} later"
    unseen = any(after.stamp < gap.start < until for gap in gaps)
    return text + (", with minutes missing before" if unseen else "")


def facts(readings: Sequence[Reading], drop: Drop, gaps: Sequence[Gap],
          threshold: float) -> dict[str, str]:
    """What the meter says about one drop, in words."""
    before, after = readings[drop.peak], readings[drop.after]
    window = readings[drop.peak:drop.after + 1]
    reached = next(i for i, reading in enumerate(window) if before.kw - reading.kw >= threshold
                   or i == SPAN)
    steepest = max(range(SPAN), key=lambda i: window[i].kw - window[i + 1].kw)
    offset = after.offset_s
    return {
        "Before": f"{before.kw:.2f} kW at {before.stamp:%H:%M}",
        "After": f"{after.kw:.2f} kW at {after.stamp:%H:%M}",
        "Lost": f"{100 * (before.kw - after.kw) / before.kw:.0f} % of the power",
        f"{threshold:g} kW down after": minutes(reached),
        "Back at that level": return_text(readings, drop, gaps),
        "Steepest minute": f"{window[steepest].kw - window[steepest + 1].kw:.2f} kW, "
                           f"{window[steepest].stamp:%H:%M} to "
                           f"{window[steepest + 1].stamp:%H:%M}",
        "Camera clock": "not known" if offset is None else
                        f"{abs(offset)} s {'ahead of' if offset >= 0 else 'behind'} the meter",
    }


def write_page(out: Path, page: LogbookPage, readings: Sequence[Reading],
               losses: Sequence[float | None], drops: Sequence[Drop], gaps: Sequence[Gap],
               sky: Sky, threshold: float) -> Path:
    first, last = readings[0].stamp, readings[-1].stamp

    def second(stamp: datetime) -> float:
        return (stamp - first).total_seconds()

    power: list[tuple[float, float | None]] = []
    for i, reading in enumerate(readings):
        if i and reading.stamp - readings[i - 1].stamp > MINUTE:
            power.append((second(readings[i - 1].stamp + MINUTE), None))
        power.append((second(reading.stamp), reading.kw))

    days = first.date() != last.date()
    entries = []
    for number, drop in enumerate(drops, 1):
        start, end = readings[drop.peak].stamp, readings[drop.after].stamp
        doubt = "a person has to name the cause"
        if number > 1 and drop.peak <= drops[number - 2].after:
            doubt += f"; it may be one long fall together with drop {number - 1}"
        whole = range(drop.peak, drop.after + 1)
        entries.append(Entry(
            str(number), f"Drop {number}", second(start), second(end),
            value=losses[drop.peak], result=OPEN, doubt=doubt,
            group=day(start) if days else "",
            pictures=[
                ("Before and after", tiles(sky, readings, [drop.peak, drop.after], 2, 600)),
                ("Minute by minute", tiles(sky, readings, whole, 3, 400)),
                (f"Before, {start:%H:%M}", sky[drop.peak]),
                (f"After, {end:%H:%M}", sky[drop.after])],
            facts=facts(readings, drop, gaps, threshold)))
    missing = sum(gap.minutes for gap in gaps)
    return write_logbook(
        out, page, second(last), entries, start=first,
        curves=[Curve("Power", "kW", power, digits=2)],
        spans=[Span(max(0.0, second(gap.start) - 30), min(second(last), second(gap.end) + 30),
                    MISSING[gap.reason]) for gap in gaps],
        value=Value("Power lost", "kW", 2), noun=("drop", "drops"),
        group="Day" if days else "", result_label="Cause", quick=True,
        results=[Result(cause, open=cause == OPEN) for cause in CAUSES],
        totals=[Total("Drops"), Total("Largest drop", "max"),
                Total("Cause not named", result=OPEN),
                Total("Power data missing", fixed=minutes(missing) if missing else "none")])
