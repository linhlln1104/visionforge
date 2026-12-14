"""Drawing: the map with its camera path and vehicles, the layout of the annotated video, the
side-by-side comparison of two mosaics and the per-keyframe inlier chart (OpenCV only)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from logic import MapObject

from core.annotate import FONT

PATH_BGR = (40, 40, 255)        # camera path: red
PARKED_BGR = (0, 230, 255)      # parked vehicles: yellow
MOVING_BGR = (255, 60, 255)     # moving vehicles: magenta
FOOTPRINT_BGR = (255, 255, 0)   # current frame on the map: cyan
FALLBACK_BGR = (60, 60, 255)    # inliers of a pair that fell back: red
WHITE, BLACK, GREY = (255, 255, 255), (0, 0, 0), (150, 150, 150)


def outlined(image: np.ndarray, text: str, origin: tuple[int, int], scale: float,
             colour: tuple[int, int, int] = WHITE, thickness: int = 1) -> None:
    """Text with a dark outline, readable on any background."""
    x, y = int(origin[0]), int(origin[1])
    cv2.putText(image, text, (x, y), FONT, scale, BLACK, thickness + 2, cv2.LINE_AA)
    cv2.putText(image, text, (x, y), FONT, scale, colour, thickness, cv2.LINE_AA)


def draw_path(image: np.ndarray, points: np.ndarray, thickness: int = 2,
              every: int = 10) -> None:
    """Camera path through ``points`` (image pixels): a line, a dot every ``every`` keyframes,
    a ring at the start."""
    if len(points) == 0:
        return
    pts = np.round(points).astype(np.int32)
    if len(pts) > 1:
        cv2.polylines(image, [pts], False, PATH_BGR, thickness, cv2.LINE_AA)
    radius = max(3, thickness + 1)
    for i, (x, y) in enumerate(pts):
        if i % every == 0:
            cv2.circle(image, (int(x), int(y)), radius, PATH_BGR, -1, cv2.LINE_AA)
    cv2.circle(image, tuple(int(v) for v in pts[0]), radius * 2, PATH_BGR, thickness,
               cv2.LINE_AA)


def draw_objects(image: np.ndarray, objects: list[MapObject], to_image, length: float,
                 labels: bool = True, scale: float = 1.0) -> None:
    """Parked vehicles as yellow rings ``P<n>``, moving ones as magenta trails ``M<n>``.

    ``to_image`` maps map coordinates ``(N, 2)`` to pixels of ``image``; ``length`` is the
    median vehicle length in image pixels (sets the ring size).
    """
    radius = max(4, round(0.55 * length))
    text = max(0.35, 0.5 * scale)
    thickness = max(1, round(2 * scale))
    for obj in objects:
        if obj.kind == "moving":
            path = np.round(to_image(obj.path)).astype(np.int32)
            if len(path) > 1:
                cv2.polylines(image, [path], False, MOVING_BGR, thickness, cv2.LINE_AA)
            x, y = path[-1]
            cv2.circle(image, (int(x), int(y)), max(3, radius // 3), MOVING_BGR, -1, cv2.LINE_AA)
            if labels:
                outlined(image, f"M{obj.id}", (x + radius // 2, y), text, MOVING_BGR)
        else:
            (x, y), = np.round(to_image([[obj.x, obj.y]])).astype(int)
            cv2.circle(image, (int(x), int(y)), radius, PARKED_BGR, thickness, cv2.LINE_AA)
            if labels:
                outlined(image, f"P{obj.id}", (x + radius + 2, y + 4), text, PARKED_BGR)


def draw_legend(image: np.ndarray, items: list[tuple[str, tuple[int, int, int]]],
                scale: float = 0.5) -> None:
    """Colour key in the bottom-right corner."""
    thickness = 1
    line = round(cv2.getTextSize("Ag", FONT, scale, thickness)[0][1] * 2.0)
    width = max(cv2.getTextSize(t, FONT, scale, thickness)[0][0] for t, _ in items) + line + 24
    height = line * len(items) + 12
    h, w = image.shape[:2]
    x0, y0 = max(0, w - width - 8), max(0, h - height - 8)
    region = image[y0:y0 + height, x0:x0 + width]
    cv2.addWeighted(np.zeros_like(region), 0.65, region, 0.35, 0, dst=region)
    for i, (label, colour) in enumerate(items):
        y = y0 + 6 + i * line + line // 2
        cv2.circle(image, (x0 + 8 + line // 3, y), max(3, line // 3), colour, -1)
        cv2.putText(image, label, (x0 + 16 + line, y + line // 4), FONT, scale, WHITE, thickness,
                    cv2.LINE_AA)


Box = tuple[int, int, int, int]  # x, y, width, height


@dataclass(frozen=True)
class VideoLayout:
    """Where things go in a frame of the annotated video.

    The map, which is what the demo is about and grows taller than wide on a straight
    flight, takes the right half at full height. The camera view sits top left, the time,
    the counts and the colour key under it.
    """

    size: tuple[int, int]   # width, height of the output frame
    view: Box               # the camera view, scaled to fit
    info: Box               # time, counts, colour key
    map: Box                # the map panel
    unit: float             # 1.0 at 900 px high: line widths and text scale with it


def video_layout(source_height: int, frame_wh: tuple[int, int],
                 max_height: int = 900) -> VideoLayout:
    """A 16:9 layout, 1.25 times as high as the source video (1600x900 for 720p) and never
    more than ``max_height``. ``frame_wh`` is the camera view's size (after a crop)."""
    height = max(180, min(max_height, round(source_height * 1.25)))
    height += height % 2
    width = round(height * 16 / 9)
    width += width % 2
    left = width // 2
    fw, fh = frame_wh
    factor = min(left / fw, height / 2 / fh)
    vw, vh = max(1, round(fw * factor)), max(1, round(fh * factor))
    return VideoLayout(size=(width, height), view=((left - vw) // 2, 0, vw, vh),
                       info=(0, vh, left, height - vh), map=(left, 0, width - left, height),
                       unit=height / 900)


def anchored(slack: int, start: float, gain: float = 10.0) -> int:
    """Offset of a growing map inside a panel with ``slack`` pixels to spare along one axis.

    ``start`` is where the flight began, as a fraction of the map along that axis. A map
    that grows away from its start is pinned to the start's side, so the part already drawn
    stays where it is while new ground appears beyond it; a start near the middle centres
    the map. ``gain`` sets how far from the middle the start must be to pin fully.
    """
    if slack <= 0:
        return 0
    side = min(1.0, max(0.0, 0.5 + gain * (start - 0.5)))
    return round(slack * side)


def draw_info(image: np.ndarray, title: str, rows: list[tuple[str, object]],
              key: list[tuple[str, str, tuple[int, int, int]]], unit: float = 1.0) -> None:
    """Fill ``image`` (the area under the camera view) with a title, the running counts and
    a colour key. A row's value may be ``(value, colour)`` to colour it (white otherwise).
    ``key`` items are ``(label, symbol, colour)``, symbol ``line``, ``box``,
    ``ring`` or ``dot``. Sizes are for a 900 px high video (``unit`` scales them) and chosen
    to stay readable when the video is shrunk to a 700 px wide GIF."""
    image[:] = 24
    h, w = image.shape[:2]
    pad = round(28 * unit)
    big, small = 1.05 * unit, 0.8 * unit
    bold = max(1, round(2 * unit))
    line = round(58 * unit)
    # The block (title, then one line per count or key item) is centred vertically.
    block = round(34 * unit) + line * max(len(rows), len(key))
    top = max(pad, (h - block) // 2)
    y = top + round(30 * unit)
    cv2.putText(image, title, (pad, y), FONT, 1.25 * unit, WHITE, bold, cv2.LINE_AA)
    # Counts on the left: label left-aligned, value right-aligned.
    column = w // 2 + round(30 * unit)
    value_x = column - round(40 * unit)
    for label, value in rows:
        y += line
        cv2.putText(image, label, (pad, y), FONT, big, (210, 210, 210), bold, cv2.LINE_AA)
        text, colour = value if isinstance(value, tuple) else (value, WHITE)
        text = str(text)
        text_w = cv2.getTextSize(text, FONT, big, bold)[0][0]
        cv2.putText(image, text, (value_x - text_w, y), FONT, big, colour, bold, cv2.LINE_AA)
    # Colour key on the right, aligned with the counts.
    y = top + round(30 * unit)
    mark = round(34 * unit)
    for label, symbol, colour in key:
        y += line
        cy = y - round(9 * unit)
        x0, x1 = column, column + mark
        stroke = max(2, round(3 * unit))
        if symbol == "line":
            cv2.line(image, (x0, cy), (x1, cy), colour, stroke, cv2.LINE_AA)
            cv2.circle(image, ((x0 + x1) // 2, cy), stroke + 1, colour, -1, cv2.LINE_AA)
        elif symbol == "box":
            cv2.rectangle(image, (x0 + 2, cy - mark // 3), (x1 - 2, cy + mark // 3), colour,
                          stroke, cv2.LINE_AA)
        elif symbol == "ring":
            cv2.circle(image, ((x0 + x1) // 2, cy), mark // 3, colour, stroke, cv2.LINE_AA)
        else:
            cv2.circle(image, ((x0 + x1) // 2, cy), mark // 4, colour, -1, cv2.LINE_AA)
        cv2.putText(image, label, (x1 + round(12 * unit), y), FONT, small, WHITE, bold,
                    cv2.LINE_AA)


def fit_into(image: np.ndarray, width: int, height: int) -> tuple[np.ndarray, float]:
    """``image`` scaled to fit in ``width`` x ``height`` (aspect kept); returns the scale."""
    h, w = image.shape[:2]
    if w == 0 or h == 0:
        return np.zeros((height, width, 3), np.uint8), 1.0
    factor = min(width / w, height / h)
    size = (max(1, round(w * factor)), max(1, round(h * factor)))
    method = cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR
    return cv2.resize(image, size, interpolation=method), factor


def titled(image: np.ndarray, title: str, subtitle: str = "") -> np.ndarray:
    """``image`` with a dark title bar above it."""
    bar = 56 if subtitle else 34
    out = np.zeros((image.shape[0] + bar, image.shape[1], 3), np.uint8)
    out[bar:] = image
    cv2.putText(out, title, (10, 24), FONT, 0.7, WHITE, 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(out, subtitle, (10, 47), FONT, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    return out


def pad_to_width(image: np.ndarray, width: int) -> np.ndarray:
    """``image`` centred on black at least ``width`` pixels wide (room for a title)."""
    h, w = image.shape[:2]
    if w >= width:
        return image
    out = np.zeros((h, width, 3), np.uint8)
    x = (width - w) // 2
    out[:, x:x + w] = image
    return out


def side_by_side(images: list[np.ndarray], height: int = 900, gap: int = 12) -> np.ndarray:
    """Images scaled to one height and placed left to right on black."""
    scaled = []
    for image in images:
        h, w = image.shape[:2]
        factor = height / h
        scaled.append(cv2.resize(image, (max(1, round(w * factor)), height),
                                 interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR))
    width = sum(i.shape[1] for i in scaled) + gap * (len(scaled) - 1)
    out = np.zeros((height, width, 3), np.uint8)
    x = 0
    for image in scaled:
        out[:, x:x + image.shape[1]] = image
        x += image.shape[1] + gap
    return out


def inlier_chart(times: list[float], series: list[tuple[str, list[int], tuple[int, int, int]]],
                 threshold: int, title: str, size: tuple[int, int] = (1000, 420)) -> np.ndarray:
    """Inliers per keyframe pair over time, on a log scale, with the fallback threshold."""
    width, height = size
    left, right, top, bottom = 70, 20, 44, 50
    chart = np.full((height, width, 3), 255, np.uint8)
    values = [v for _, vs, _ in series for v in vs if v > 0]
    top_value = max([threshold * 2, *values]) if values else threshold * 10
    log_max = math.ceil(math.log10(max(10, top_value)))
    log_min = 0.0  # 1 inlier

    def y_of(value: float) -> int:
        v = math.log10(max(1.0, value))
        return round(top + (height - top - bottom) * (1 - (v - log_min) / (log_max - log_min)))

    t0 = times[0] if times else 0.0
    t1 = times[-1] if times and times[-1] > t0 else t0 + 1.0

    def x_of(t: float) -> int:
        return round(left + (width - left - right) * (t - t0) / (t1 - t0))

    for exponent in range(0, log_max + 1):
        y = y_of(10 ** exponent)
        cv2.line(chart, (left, y), (width - right, y), (225, 225, 225), 1)
        cv2.putText(chart, f"{10 ** exponent}", (8, y + 5), FONT, 0.45, (90, 90, 90), 1,
                    cv2.LINE_AA)
    steps = max(1, round((t1 - t0) / 8))
    for second in range(math.ceil(t0), math.floor(t1) + 1, steps):
        x = x_of(second)
        cv2.line(chart, (x, height - bottom), (x, height - bottom + 5), (90, 90, 90), 1)
        cv2.putText(chart, f"{second}", (x - 8, height - bottom + 22), FONT, 0.45, (90, 90, 90),
                    1, cv2.LINE_AA)
    cv2.putText(chart, "time (s)", (width // 2 - 30, height - 8), FONT, 0.45, (90, 90, 90), 1,
                cv2.LINE_AA)
    cv2.rectangle(chart, (left, top), (width - right, height - bottom), (120, 120, 120), 1)
    y = y_of(threshold)
    for x in range(left, width - right, 12):
        cv2.line(chart, (x, y), (min(x + 6, width - right), y), (60, 60, 200), 1)
    cv2.putText(chart, f"fallback below {threshold}", (width - right - 170, y - 6), FONT, 0.45,
                (60, 60, 200), 1, cv2.LINE_AA)
    for _, vs, colour in series:
        pts = np.array([(x_of(t), y_of(v)) for t, v in zip(times, vs, strict=False)], np.int32)
        if len(pts) > 1:
            cv2.polylines(chart, [pts], False, colour, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(chart, (int(p[0]), int(p[1])), 3, colour, -1, cv2.LINE_AA)
    cv2.putText(chart, title, (left, 28), FONT, 0.6, (30, 30, 30), 2, cv2.LINE_AA)
    x = width - right - 10
    for name, _, colour in reversed(series):
        text_w = cv2.getTextSize(name, FONT, 0.5, 1)[0][0]
        x -= text_w + 30
        cv2.line(chart, (x, 23), (x + 18, 23), colour, 3)
        cv2.putText(chart, name, (x + 24, 28), FONT, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    return chart
