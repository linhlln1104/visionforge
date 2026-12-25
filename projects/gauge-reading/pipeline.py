"""Gauge reading: analog dials -> readings over time -> alarms. No model.

Each gauge of ``config.yaml`` is read on every frame by ``logic.NeedleReader`` (classical
OpenCV and numpy, see ``logic.py``), after an optional camera-shift compensation
(``logic.ShiftTracker``). The pivot of each needle is estimated from its lines
(``logic.PivotEstimator``) and the readings drive the alarms (``logic.Alarm``).

This file holds the config schema, wires those parts together and draws the video: each
dial's tick circle and fitted needle, its reading, the alarm banner and a sparkline per gauge.
With a ``page:`` section it also writes the logbook (``logbook_page.py``).
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from chart import SERIES_BGR, draw_chart
from logbook_page import Album, write_page
from logic import (
    Alarm,
    AlarmEvent,
    Calibration,
    Dial,
    Mark,
    NeedleReader,
    PivotEstimator,
    ReaderSettings,
    Reading,
    ShiftTracker,
    clock_to_image,
)
from pydantic import Field, model_validator

from core.annotate import BLACK, FONT, WHITE
from core.config import ConfigPath, Point2, StrictModel, Units, VideoSource, scale_points
from core.logbook import LogbookPage
from core.runner import write_table
from core.video import VideoInfo

EVENT_COLUMNS = ("gauge", "alarm", "rule", "start_s", "raised_s", "end_s", "duration_s",
                 "peak", "open")
OK_BGR = (60, 150, 40)
ALARM_BGR = (40, 40, 210)
LOW_BGR = (0, 165, 255)
"""Orange: a needle found, but with a confidence under the gauge's ``min_confidence``."""


# --------------------------------------------------------------------------- config


def _check_relative(points, units: str) -> None:
    """Relative coordinates must lie in the frame (as ``core.config`` checks its shapes)."""
    if units == "relative":
        for x, y in points:
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(f"relative coordinates must be within [0, 1], got ({x}, {y});"
                                 " set units: pixel to use pixel coordinates")


class DialConfig(StrictModel):
    """The dial as a line from the centre of its scale to a point on its tick circle.

    Stored as ``start`` / ``end`` so ``python -m core.draw --project gauge-reading`` finds
    it and lets you redraw it by clicking the centre and then a tick end.
    """

    start: Point2
    """Centre of the scale (where the tick marks point to)."""
    end: Point2
    """Any point on the tick circle: the needle is read where it crosses that circle."""
    units: Units = "relative"
    name: str | None = None

    @model_validator(mode="after")
    def _validate(self) -> DialConfig:
        _check_relative((self.start, self.end), self.units)
        if self.start == self.end:
            raise ValueError("dial start (centre) and end (a point on the tick circle) differ")
        return self

    def to_dial(self, width: int, height: int) -> Dial:
        (cx, cy), (ex, ey) = scale_points([self.start, self.end], self.units, width, height)
        return Dial(float(cx), float(cy), float(math.hypot(ex - cx, ey - cy)))


class MarkConfig(StrictModel):
    angle: float = Field(ge=0, lt=360)
    """Clock angle of the mark: degrees clockwise from 12 o'clock, seen from the centre."""
    value: float


class NeedleConfig(StrictModel):
    polarity: Literal["bright", "dark"] = "bright"
    """``bright``: a light needle on a dark face; ``dark``: a dark needle on a light face."""
    channel: Literal["neutral", "luma", "red"] = "neutral"
    """``neutral``: a white / black needle (coloured print is ignored); ``luma``: any
    colour by brightness; ``red``: a red needle on any face."""
    ring: tuple[float, float] = (0.35, 0.65)
    """Radii, as fractions of the dial radius, where the needle angle is searched: inside
    the numerals, outside the hub."""
    fit: tuple[float, float] = (0.3, 0.88)
    """Radii where the needle line is fitted."""
    background_deg: float = Field(12.0, gt=0, le=60)
    search_deg: float = Field(6.0, gt=0, le=30)
    min_contrast: float = Field(12.0, ge=0)

    @model_validator(mode="after")
    def _validate(self) -> NeedleConfig:
        for name in ("ring", "fit"):
            lo, hi = getattr(self, name)
            if not 0 <= lo < hi <= 1.5:
                raise ValueError(f"needle.{name} must be two radius fractions, low < high")
        if self.search_deg >= self.background_deg:
            raise ValueError("needle.search_deg must be smaller than needle.background_deg")
        return self


class AlarmConfig(StrictModel):
    name: str
    above: float | None = None
    below: float | None = None
    clear: float | None = None
    """Level on the safe side that ends the alarm (hysteresis); default: the raise level."""
    hold_seconds: float = Field(0.0, ge=0)
    release_seconds: float = Field(0.0, ge=0)

    def alarm(self, gauge: str) -> Alarm:
        return Alarm(gauge, self.name, above=self.above, below=self.below, clear=self.clear,
                     hold_s=self.hold_seconds, release_s=self.release_seconds)

    @model_validator(mode="after")
    def _validate(self) -> AlarmConfig:
        self.alarm("check")  # raises on a missing level or a clear level on the wrong side
        return self


class GaugeConfig(StrictModel):
    name: str
    unit: str = ""
    dial: DialConfig
    pivot: Point2 | None = None
    """Fix the needle's pivot (same units as the dial): the line is then fitted through it.
    ``null``: a free line fit, and the pivot is estimated from the lines and reported."""
    read: Literal["tick-circle", "direction"] = "tick-circle"
    """``tick-circle``: the value where the needle line crosses the tick circle (what the
    picture shows). ``direction``: the value of the line's direction - right when the needle
    is seen shifted against its scale (a raised needle viewed at an angle, parallax)."""
    needle: NeedleConfig = Field(default_factory=NeedleConfig)
    calibration: list[MarkConfig] = Field(min_length=2)
    direction: Literal["clockwise", "counterclockwise"] = "clockwise"
    """The way the values grow."""
    decimals: int = Field(0, ge=0, le=4)
    min_confidence: float = Field(0.3, ge=0, le=1)
    """Readings below this confidence are logged but drawn orange and ignored by alarms."""
    alarms: list[AlarmConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate(self) -> GaugeConfig:
        self.calibrate()  # raises when the marks are out of order
        if self.pivot is not None:
            _check_relative([self.pivot], self.dial.units)
        return self

    def calibrate(self) -> Calibration:
        return Calibration([Mark(m.angle, m.value) for m in self.calibration], self.direction)

    def settings(self) -> ReaderSettings:
        n = self.needle
        return ReaderSettings(polarity=n.polarity, channel=n.channel, ring=n.ring, fit=n.fit,
                              background_deg=n.background_deg, search_deg=n.search_deg,
                              min_contrast=n.min_contrast)


class OverlayConfig(StrictModel):
    sparkline_seconds: float = Field(10.0, gt=0)
    """How much history each gauge's sparkline shows."""
    needle: bool = True
    """Draw the fitted needle line, the tick circle and the pivot."""


class GaugeReadingConfig(StrictModel):
    """``config.yaml`` schema. Not a ``core.config.ProjectConfig``: there is no model."""

    source: VideoSource
    output_dir: ConfigPath
    max_frames: int | None = Field(None, ge=1)
    show: bool = False
    track_shift: bool = True
    """Follow camera shake by phase correlation around each dial."""
    gauges: list[GaugeConfig] = Field(min_length=1)
    overlay: OverlayConfig = Field(default_factory=OverlayConfig)
    page: LogbookPage | None = None
    """Also write the logbook, ``<stem>_logbook.html`` (``logbook_page.py``)."""
    page_every_seconds: float = Field(60.0, gt=0)
    """One regular reading of every gauge per this many seconds goes into the logbook."""
    page_readings: int = Field(120, ge=1)
    """At most this many regular readings there: with more, every second round is left out."""

    @model_validator(mode="after")
    def _validate(self) -> GaugeReadingConfig:
        names = [g.name for g in self.gauges]
        if len(set(names)) != len(names):
            raise ValueError(f"gauge names must be unique, got {names}")
        return self


# --------------------------------------------------------------------------- one gauge


def _round(value: float, decimals: int) -> float:
    """Rounded, without a negative zero."""
    return round(float(value), decimals) + 0.0


def fmt(value: float | None, decimals: int) -> str:
    return "-" if value is None else f"{_round(value, decimals):.{decimals}f}"


class GaugeState:
    """Everything about one gauge across the video."""

    def __init__(self, config: GaugeConfig, info: VideoInfo, track_shift: bool) -> None:
        self.config = config
        self.dial = config.dial.to_dial(info.width, info.height)
        self.calibration = config.calibrate()
        pivot = None
        if config.pivot is not None:
            (px, py), = scale_points([config.pivot], config.dial.units, info.width, info.height)
            pivot = (float(px), float(py))
        self.reader = NeedleReader(self.dial, self.calibration, config.settings(), pivot)
        self.shift = ShiftTracker(self.dial.box(1.3)) if track_shift else None
        self.pivots = PivotEstimator()
        self.alarms = [a.alarm(config.name) for a in config.alarms]
        self.reading: Reading | None = None
        self.value: float | None = None
        self.history: list[tuple[float, float | None, bool]] = []
        """``(time_s, value, confident)`` per frame."""

    @property
    def name(self) -> str:
        return self.config.name

    def update(self, frame: np.ndarray, t: float) -> dict:
        shift = self.shift.update(frame) if self.shift is not None else (0.0, 0.0)
        r = self.reader.read(frame, shift)
        self.reading = r
        angle = r.clock_deg if self.config.read == "tick-circle" else r.direction_clock_deg
        value = self.calibration.value(angle) if r.found and angle is not None else None
        confident = value is not None and r.confidence >= self.config.min_confidence
        self.value = value
        if r.found and confident:
            x, y, dx, dy = r.line
            self.pivots.add((x - shift[0] - self.dial.cx, y - shift[1] - self.dial.cy),
                            (dx, dy), r.confidence)
        for alarm in self.alarms:
            alarm.update(t, value if confident else None)
        self.history.append((t, value, confident))
        d = self.config.decimals
        return {
            f"{self.name}_value": None if value is None else _round(value, d + 1),
            f"{self.name}_confidence": round(r.confidence, 3),
            f"{self.name}_angle_deg": None if angle is None else round(angle, 2),
            f"{self.name}_shift_x": _round(shift[0], 2),
            f"{self.name}_shift_y": _round(shift[1], 2),
            f"{self.name}_alarm": " ".join(a.name for a in self.alarms if a.active),
        }

    def pivot_offset(self) -> dict:
        estimate = self.pivots.estimate()
        out = {"spread_deg": round(self.pivots.spread_deg(), 1)}
        if estimate is None:
            out["estimate"] = None
            out["note"] = ("not estimated: the needle did not turn through 20 degrees or more "
                           "while read with confidence")
            return out
        out["estimate_px"] = [round(self.dial.cx + estimate[0], 1),
                              round(self.dial.cy + estimate[1], 1)]
        out["offset_from_dial_centre_px"] = [_round(estimate[0], 1), _round(estimate[1], 1)]
        out["distance_px"] = round(math.hypot(*estimate), 1)
        return out

    def stats(self) -> dict:
        values = np.array([v for _, v, ok in self.history if ok], float)
        found = sum(1 for _, v, _ in self.history if v is not None)
        d = self.config.decimals
        return {
            "frames": len(self.history),
            "found": found,
            "confident": int(len(values)),
            "min": None if not len(values) else _round(values.min(), d),
            "max": None if not len(values) else _round(values.max(), d),
            "mean": None if not len(values) else _round(values.mean(), d),
            "std": None if not len(values) else _round(values.std(), d + 1),
        }


# --------------------------------------------------------------------------- drawing


def _text_box(scene, text: str, origin: tuple[int, int], scale: float, colour=WHITE,
              fill=BLACK, thickness: int | None = None, pad: int | None = None,
              opacity: float = 0.75) -> tuple[int, int, int, int]:
    """Text on a translucent box with its top-left at ``origin``; returns the box."""
    thickness = thickness or max(1, round(scale * 2))
    pad = pad if pad is not None else max(3, round(8 * scale))
    (w, h), base = cv2.getTextSize(text, FONT, scale, thickness)
    x0, y0 = origin
    x1, y1 = x0 + w + 2 * pad, y0 + h + base + 2 * pad
    hh, ww = scene.shape[:2]
    rx0, ry0, rx1, ry1 = max(0, x0), max(0, y0), min(ww, x1), min(hh, y1)
    if rx1 > rx0 and ry1 > ry0:
        region = scene[ry0:ry1, rx0:rx1]
        cv2.addWeighted(np.full_like(region, fill), opacity, region, 1 - opacity, 0, dst=region)
    cv2.putText(scene, text, (x0 + pad, y0 + pad + h), FONT, scale, colour, thickness,
                cv2.LINE_AA)
    return x0, y0, x1, y1


def _dashed_hline(scene, y: int, x0: int, x1: int, colour, step: int = 8) -> None:
    for x in range(x0, x1, step):
        cv2.line(scene, (x, y), (min(x1, x + step // 2), y), colour, 1, cv2.LINE_AA)


class Overlay:
    def __init__(self, info: VideoInfo, config: GaugeReadingConfig) -> None:
        self.info, self.config = info, config
        self.k = max(0.5, min(info.width, info.height) / 720)
        """Size of the drawing against a 720p frame."""

    def draw(self, scene: np.ndarray, gauges: list[GaugeState], t: float) -> np.ndarray:
        for number, g in enumerate(gauges):
            self._gauge(scene, g, SERIES_BGR[number % len(SERIES_BGR)])
        self._banner(scene, gauges, t)
        self._sparklines(scene, gauges, t)
        return scene

    def _gauge(self, scene, g: GaugeState, colour) -> None:
        r = g.reading
        shift = r.shift if r is not None else (0.0, 0.0)
        dial = g.dial.shifted(*shift)
        centre = (round(dial.cx), round(dial.cy))
        confident = (r is not None and r.found
                     and r.confidence >= g.config.min_confidence)
        if self.config.overlay.needle:
            cv2.circle(scene, centre, round(dial.radius), (150, 150, 150), 1, cv2.LINE_AA)
            for mark in g.config.calibration:  # the calibration marks as small ticks
                a = clock_to_image(mark.angle)
                p0 = dial.point_at(a, 0.97)
                p1 = dial.point_at(a, 1.05)
                cv2.line(scene, (round(p0[0]), round(p0[1])), (round(p1[0]), round(p1[1])),
                         (0, 220, 255), 2, cv2.LINE_AA)
            cv2.drawMarker(scene, centre, (150, 150, 150), cv2.MARKER_CROSS,
                           max(6, round(dial.radius * 0.06)), 1, cv2.LINE_AA)
            pivot = g.pivots.estimate()
            if pivot is not None:
                p = (round(dial.cx + pivot[0]), round(dial.cy + pivot[1]))
                cv2.circle(scene, p, 3, (255, 0, 255), -1, cv2.LINE_AA)
            if r is not None and r.found:
                line_colour = (80, 220, 80) if confident else LOW_BGR
                a = (round(r.inner[0]), round(r.inner[1]))
                b = (round(r.tip[0]), round(r.tip[1]))
                cv2.line(scene, a, b, BLACK, 4, cv2.LINE_AA)
                cv2.line(scene, a, b, line_colour, 2, cv2.LINE_AA)
                cv2.circle(scene, b, 5, line_colour, 2, cv2.LINE_AA)
        # the reading, above the dial
        s = 0.7 * self.k
        title = g.name.upper()
        alarm = any(a.active for a in g.alarms)
        if g.value is None:
            text = "no needle"
        else:
            text = f"{fmt(g.value, g.config.decimals)} {g.config.unit}".strip()
            if not confident:
                text += " ?"
        (tw, th), _ = cv2.getTextSize(text, FONT, s * 1.3, max(2, round(s * 2.6)))
        (nw, nh), _ = cv2.getTextSize(title, FONT, s * 0.6, 1)
        width = max(tw, nw) + round(20 * s)
        height = th + nh + round(30 * s)
        x0 = int(min(max(4, dial.cx - width / 2), self.info.width - width - 4))
        y0 = int(max(round(60 * s), dial.cy - dial.radius * 1.18 - height))
        region = scene[y0:y0 + height, x0:x0 + width]
        fill = ALARM_BGR if alarm else BLACK
        cv2.addWeighted(np.full_like(region, fill), 0.75, region, 0.25, 0, dst=region)
        cv2.rectangle(scene, (x0, y0), (x0 + width, y0 + height), colour, 2)
        cv2.putText(scene, title, (x0 + round(10 * s), y0 + round(8 * s) + nh), FONT, s * 0.6,
                    (210, 210, 210), 1, cv2.LINE_AA)
        cv2.putText(scene, text, (x0 + round(10 * s), y0 + height - round(10 * s)), FONT,
                    s * 1.3, WHITE if confident else LOW_BGR, max(2, round(s * 2.6)),
                    cv2.LINE_AA)
        if r is not None and r.found:
            conf = f"confidence {r.confidence:.2f}"
            _text_box(scene, conf, (x0, y0 + height + 2), s * 0.6, (210, 210, 210), pad=4)

    def _banner(self, scene, gauges: list[GaugeState], t: float) -> None:
        active = [(g, a) for g in gauges for a in g.alarms if a.active]
        if active:
            g, a = active[0]
            peak = a.event.peak if a.event is not None else None
            text = (f"ALARM {a.name.upper()}: {g.name} {a.rule.split(' (')[0]} {g.config.unit}"
                    f" since {a.event.start_s:.1f} s").replace("  ", " ")
            if peak is not None:
                text += f", peak {fmt(peak, g.config.decimals)}"
            if len(active) > 1:
                text += f" (+{len(active) - 1} more)"
            fill = ALARM_BGR
        else:
            text, fill = "ALL GAUGES NORMAL", OK_BGR
        k = self.k
        x0, y0, x1, y1 = _text_box(scene, text, (0, 0), 0.75 * k, WHITE, fill,
                                   thickness=max(2, round(2 * k)), pad=round(10 * k),
                                   opacity=1.0)
        _text_box(scene, f"video time {t:.2f} s", (x1, y0), 0.55 * k, WHITE,
                  pad=round(10 * k))

    def _sparklines(self, scene, gauges: list[GaugeState], t: float) -> None:
        k = self.k
        span = self.config.overlay.sparkline_seconds
        width, height = round(440 * k), round(82 * k)
        gap = round(8 * k)
        x0 = round(10 * k)
        y_bottom = self.info.height - round(10 * k)
        for number, g in enumerate(reversed(gauges)):
            colour = SERIES_BGR[(len(gauges) - 1 - number) % len(SERIES_BGR)]
            y1 = y_bottom - number * (height + gap)
            y0 = y1 - height
            region = scene[y0:y1, x0:x0 + width]
            cv2.addWeighted(np.zeros_like(region), 0.65, region, 0.35, 0, dst=region)
            values = [v for _, v, ok in g.history if ok]
            levels = [lv for a in g.alarms for lv in (a.above, a.below) if lv is not None]
            lo_v = min([*values, *levels], default=0.0)
            hi_v = max([*values, *levels], default=1.0)
            cal = g.calibration.values
            lo_v, hi_v = min(lo_v, float(cal.min())), max(hi_v, float(cal.max()))
            if hi_v - lo_v < 1e-9:
                hi_v = lo_v + 1.0
            label_w = round(120 * k)
            px0, px1 = x0 + label_w, x0 + width - round(10 * k)
            py0, py1 = y0 + round(10 * k), y1 - round(10 * k)

            def y_at(v: float, py0=py0, py1=py1, lo_v=lo_v, hi_v=hi_v) -> int:
                return round(py1 - (v - lo_v) / (hi_v - lo_v) * (py1 - py0))

            for level in levels:
                _dashed_hline(scene, y_at(level), px0, px1, (60, 60, 230))
            pts, start = [], t - span
            for ts, v, ok in g.history:
                if ts < start:
                    continue
                if v is None or not ok:
                    if len(pts) > 1:
                        cv2.polylines(scene, [np.array(pts, np.int32)], False, colour, 2,
                                      cv2.LINE_AA)
                    pts = []
                    continue
                pts.append((round(px0 + (ts - start) / span * (px1 - px0)), y_at(v)))
            if len(pts) > 1:
                cv2.polylines(scene, [np.array(pts, np.int32)], False, colour, 2, cv2.LINE_AA)
            if pts:
                cv2.circle(scene, pts[-1], 4, WHITE, -1, cv2.LINE_AA)
            cv2.putText(scene, g.name[:13], (x0 + round(8 * k), y0 + round(26 * k)), FONT,
                        0.48 * k, WHITE, max(1, round(k)), cv2.LINE_AA)
            cv2.putText(scene, f"last {span:g} s", (x0 + round(8 * k), y0 + round(50 * k)),
                        FONT, 0.42 * k, (190, 190, 190), 1, cv2.LINE_AA)
            if levels:
                cv2.putText(scene, "- - alarm", (x0 + round(8 * k), y0 + round(72 * k)), FONT,
                            0.42 * k, (90, 90, 240), 1, cv2.LINE_AA)


# --------------------------------------------------------------------------- pipeline


class GaugeReadingPipeline:
    """Implements ``core.runner.FramePipeline`` (with ``finish``); no model."""

    def __init__(self, config: GaugeReadingConfig) -> None:
        self.config = config

    def start(self, info: VideoInfo) -> None:
        self.info = info
        self.gauges = [GaugeState(g, info, self.config.track_shift)
                       for g in self.config.gauges]
        self.overlay = Overlay(info, self.config)
        self.album = None if self.config.page is None else Album(
            self.gauges, info.fps, self.config.page_every_seconds, self.config.page_readings)
        self.rows: list[dict] = []
        self.cost_s: list[float] = []
        self._events: list[AlarmEvent] | None = None
        self.last_t = 0.0

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        t = index / self.info.fps
        self.last_t = t
        started = time.perf_counter()
        row: dict = {"time_s": round(t, 4), "frame": index}
        for g in self.gauges:
            row.update(g.update(frame, t))
        self.cost_s.append(time.perf_counter() - started)
        self.rows.append(row)
        if self.album is not None:
            self.album.add(frame, t)
        return self.overlay.draw(frame.copy(), self.gauges, t)

    # ------------------------------------------------------------------ results

    def events(self) -> list[AlarmEvent]:
        if self._events is None:
            events = [e for g in self.gauges for a in g.alarms for e in a.finish(self.last_t)]
            self._events = sorted(events, key=lambda e: (e.start_s, e.gauge, e.alarm))
        return self._events

    def _decimals(self, gauge: str) -> int:
        return next(g.config.decimals for g in self.gauges if g.name == gauge)

    def event_rows(self) -> list[dict]:
        return [e.row(self._decimals(e.gauge)) for e in self.events()]

    def table(self) -> list[dict]:
        """One row per gauge: what was read and how many alarms were raised."""
        rows = []
        events = self.events()
        for g in self.gauges:
            st = g.stats()
            pivot = g.pivot_offset()
            rows.append({
                "gauge": g.name, "unit": g.config.unit,
                "read": f"{st['confident']}/{st['frames']}",
                "min": st["min"], "max": st["max"], "mean": st["mean"],
                "alarms": sum(1 for e in events if e.gauge == g.name),
                "pivot_offset_px": pivot.get("distance_px", "-"),
            })
        return rows

    def summary(self) -> dict:
        cost_ms = np.array(self.cost_s) * 1000 if self.cost_s else np.zeros(1)
        gauges = {}
        for g in self.gauges:
            shifts = np.array([[row[f"{g.name}_shift_x"], row[f"{g.name}_shift_y"]]
                               for row in self.rows]) if self.rows else np.zeros((1, 2))
            confidences = np.array([row[f"{g.name}_confidence"] for row in self.rows])
            gauges[g.name] = {
                "unit": g.config.unit,
                "read_at": g.config.read,
                "dial_px": {"centre": [round(g.dial.cx, 1), round(g.dial.cy, 1)],
                            "radius": round(g.dial.radius, 1)},
                "calibration": [m.model_dump() for m in g.config.calibration],
                "readings": g.stats(),
                "confidence": {"median": round(float(np.median(confidences)), 3),
                               "min": round(float(confidences.min()), 3)},
                "pivot": g.pivot_offset(),
                "camera_shift_px": {
                    "x": [_round(shifts[:, 0].min(), 1), _round(shifts[:, 0].max(), 1)],
                    "y": [_round(shifts[:, 1].min(), 1), _round(shifts[:, 1].max(), 1)],
                } if self.config.track_shift else None,
                "alarms": [a.model_dump() for a in g.config.alarms],
            }
        return {
            "reader": "classical OpenCV + numpy needle reading, no model",
            "duration_s": round(self.last_t, 3),
            "analysis_ms_per_frame": {"mean": round(float(cost_ms.mean()), 2),
                                      "median": round(float(np.median(cost_ms)), 2),
                                      "p95": round(float(np.percentile(cost_ms, 95)), 2)},
            "gauges": gauges,
            "events": self.event_rows(),
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """The readings (one row per frame), the alarm events, the chart and the logbook."""
        files: dict[str, Path] = {}
        readings = output_dir / f"{stem}_readings.csv"
        write_table(readings, self.rows)
        files["readings"] = readings
        events = output_dir / f"{stem}_events.csv"
        rows = self.event_rows()
        if rows:
            write_table(events, rows)
        else:  # core writes nothing useful for an empty table: give it a header
            with events.open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(",".join(EVENT_COLUMNS) + "\n")
        files["events"] = events
        chart = output_dir / f"{stem}_chart.png"
        cv2.imwrite(str(chart), draw_chart(
            [{"name": g.name, "unit": g.config.unit, "history": g.history,
              "levels": [(a.name, a.above if a.above is not None else a.below, a.clear)
                         for a in g.alarms],
              "decimals": g.config.decimals} for g in self.gauges],
            self.event_rows(), max(self.last_t, 1e-6), f"Gauge readings of {stem}"))
        files["chart"] = chart
        if self.album is not None:
            files["logbook"] = write_page(
                output_dir / f"{stem}_logbook.html", self.config.page, self.album,
                self.events(), self.last_t + 1 / self.info.fps,
                output_dir / f"{stem}_annotated.mp4")
        return files
