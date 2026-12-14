"""The readings over time as a PNG, drawn with OpenCV (no plotting library needed).

One strip per gauge (each with its own value axis - small multiples, never two scales on one
axis): the reading as a line, readings under the gauge's confidence bar as grey dots, each
alarm's raise level dashed and its clear level dotted, and the alarm events shaded. The text
helpers follow ``projects/camera-health/chart.py`` (copied, not imported).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
INK = (25, 25, 25)
MUTED = (102, 102, 102)
GRID = (225, 225, 225)
LOW = (170, 170, 170)
ALARM = (60, 60, 210)
ALARM_FILL = (225, 225, 250)
WIDTH = 1280

# Series hues in fixed order (BGR of the reference palette's slots 1-2: blue, orange, then
# aqua and yellow), as in camera-health's chart.
SERIES_BGR = [(224, 125, 37), (48, 114, 244), (148, 184, 0), (0, 166, 242)]


def _text(image, text: str, origin, *, scale: float = 0.45, colour=INK, bold: bool = False,
          align: str = "left") -> None:
    thickness = 2 if bold else 1
    (width, _), _ = cv2.getTextSize(text, FONT, scale, thickness)
    x, y = origin
    if align == "right":
        x -= width
    elif align == "centre":
        x -= width / 2
    cv2.putText(image, text, (round(x), round(y)), FONT, scale, colour, thickness, cv2.LINE_AA)


def _dashed(image, y: int, x0: int, x1: int, colour, step: int = 10, on: int = 6) -> None:
    for x in range(x0, x1, step):
        cv2.line(image, (x, y), (min(x1, x + on), y), colour, 1, cv2.LINE_AA)


def nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    """Round tick values covering ``lo .. hi``."""
    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / max(1, count)
    magnitude = 10 ** math.floor(math.log10(raw))
    step = next(m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw)
    first = math.ceil(lo / step) * step
    return [first + i * step for i in range(int((hi - first) / step + 1e-9) + 1)]


def draw_chart(gauges: Sequence[dict], events: Sequence[dict], duration_s: float,
               title: str) -> np.ndarray:
    """``gauges``: ``{"name", "unit", "history": [(t, value, confident)], "levels":
    [(alarm, raise_level, clear_level)], "decimals"}``; ``events``: alarm event rows."""
    strip_h, top = 230, 90
    height = top + len(gauges) * (strip_h + 50) + 30
    image = np.full((height, WIDTH, 3), 255, np.uint8)
    left, right = 110, WIDTH - 150
    duration = max(duration_s, 1e-6)

    def x_at(t: float) -> int:
        return round(left + min(max(t, 0.0), duration) / duration * (right - left))

    _text(image, title, (40, 36), scale=0.7, bold=True)
    _text(image, "Line: reading. Grey dots: low-confidence readings (ignored by alarms). Red "
                 "dashed: alarm level; grey dotted: its clear level. Shaded: alarm raised.",
          (40, 62), colour=MUTED)

    for number, gauge in enumerate(gauges):
        colour = SERIES_BGR[number % len(SERIES_BGR)]
        y0 = top + number * (strip_h + 50) + 20
        y1 = y0 + strip_h
        history = gauge["history"]
        values = [v for _, v, _ in history if v is not None]
        levels = [lv for _, lv, _ in gauge["levels"]] + [c for _, _, c in gauge["levels"]]
        lo = min([*values, *levels], default=0.0)
        hi = max([*values, *levels], default=1.0)
        pad = (hi - lo) * 0.08 or 1.0
        lo, hi = lo - pad, hi + pad

        def y_at(v: float, y0=y0, y1=y1, lo=lo, hi=hi) -> int:
            return round(y1 - (v - lo) / (hi - lo) * (y1 - y0))

        unit = f" ({gauge['unit']})" if gauge["unit"] else ""
        _text(image, f"{gauge['name']}{unit}", (left, y0 - 8), scale=0.55, bold=True)
        for event in events:
            if event["gauge"] != gauge["name"]:
                continue
            a = x_at(event["start_s"])
            b = x_at(event["end_s"] if event["end_s"] is not None else duration)
            cv2.rectangle(image, (a, y0), (max(a + 1, b), y1), ALARM_FILL, -1)
        for tick in nice_ticks(lo, hi):
            y = y_at(tick)
            cv2.line(image, (left, y), (right, y), GRID, 1)
            _text(image, f"{tick:g}", (left - 8, y + 5), colour=MUTED, align="right")
        for name, level, clear in gauge["levels"]:
            _dashed(image, y_at(level), left, right, ALARM)
            _text(image, f"{name} {level:g}", (right + 8, y_at(level) + 5), colour=ALARM)
            if clear is not None and clear != level:
                _dashed(image, y_at(clear), left, right, LOW, step=6, on=2)
                _text(image, f"clear {clear:g}", (right + 8, y_at(clear) + 5), colour=MUTED)
        cv2.rectangle(image, (left, y0), (right, y1), (200, 200, 200), 1)
        run: list[tuple[int, int]] = []
        for t, v, ok in history:
            if v is None or not ok:
                if len(run) > 1:
                    cv2.polylines(image, [np.array(run, np.int32)], False, colour, 2,
                                  cv2.LINE_AA)
                run = []
                if v is not None:
                    cv2.circle(image, (x_at(t), y_at(v)), 3, LOW, -1, cv2.LINE_AA)
                continue
            run.append((x_at(t), y_at(v)))
        if len(run) > 1:
            cv2.polylines(image, [np.array(run, np.int32)], False, colour, 2, cv2.LINE_AA)
        for t in nice_ticks(0, duration, 8):
            x = x_at(t)
            cv2.line(image, (x, y1), (x, y1 + 5), MUTED, 1)
            _text(image, f"{t:g}", (x, y1 + 20), colour=MUTED, align="centre")
    _text(image, "video time (s)", ((left + right) / 2, height - 12), colour=MUTED,
          align="centre")
    return image
