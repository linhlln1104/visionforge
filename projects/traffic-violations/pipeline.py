"""Traffic violations: signal heads read from pixels + vehicles detected and tracked -> three
rules (red light, wrong way, no stopping), each violation a ``core.events`` event.

The decisions are in ``logic.py``; this file holds the config schema, wires the model, the
tracker and the rules together, and decides what the video, the tables and the events show.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import supervision as sv
from logic import (
    LEVEL,
    NoStoppingZone,
    Schedule,
    SignalTracker,
    WrongWayMonitor,
    bottom_centres,
    crop_box,
    inside,
    read_head,
    red_light_verdict,
)
from pydantic import Field, field_validator, model_validator

from core.annotate import (
    BLACK,
    WHITE,
    SceneAnnotator,
    draw_line,
    draw_polygon,
    draw_tag,
    text_scale,
    track_labels,
)
from core.config import LineConfig, PolygonConfig, ProjectConfig, StrictModel, Units, scale_points
from core.counting import LineCounter
from core.events import Event, EventSource
from core.models import Segmenter, build_segmenter
from core.runner import write_table
from core.tracking import Tracker
from core.video import VideoInfo

STATE_BGR = {"red": (40, 40, 235), "amber": (0, 170, 255), "green": (60, 200, 60),
             "unknown": (170, 170, 170)}
MAGENTA = (220, 60, 220)
ORANGE = (0, 140, 255)
# Box colour (index into annotation.palette) per vehicle state.
NORMAL, RED_LIGHT, WRONG_WAY, STOPPED = 0, 1, 2, 3


def wide_size(width: int, height: int) -> tuple[int, int]:
    """The size text and lines are scaled for: a frame cut wide around a road (the sample is
    1280 x 400) keeps the sizes of the 16:9 frame of the same width it was cut from."""
    return width, max(height, round(width * 9 / 16))


def label_scale(scene: np.ndarray) -> float:
    """``core.annotate.text_scale`` as for ``wide_size`` of the frame."""
    width, height = wide_size(scene.shape[1], scene.shape[0])
    return text_scale(np.broadcast_to(np.uint8(0), (height, width)))


# --------------------------------------------------------------------------- config


class HeadConfig(StrictModel):
    """One signal head: a box drawn tightly around its housing (``core.draw`` redraws it)."""

    name: str
    boxes: list[tuple[float, float, float, float]] = Field(min_length=1, max_length=1)
    """``[[x0, y0, x1, y1]]``: one box, as fractions of the frame (or pixels with
    ``units: pixel``)."""
    units: Units = "relative"
    layout: Literal["vertical", "horizontal"] = "vertical"
    """Vertical heads have red on top; horizontal ones red on the left."""
    controls: str = ""
    """Which approach this head is for, in words (a person has to decide this)."""

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = self.boxes[0]
        (a, b), (c, d) = np.rint(scale_points([(x0, y0), (x1, y1)], self.units, width,
                                              height)).astype(int)
        return int(min(a, c)), int(min(b, d)), int(max(a, c)) + 1, int(max(b, d)) + 1


class SignalConfig(StrictModel):
    """How a head is read (``logic.read_head``) and how its state is confirmed."""

    min_margin: float = Field(25.0, ge=0)
    min_width: int = Field(11, ge=1)
    confirm_s: float = Field(0.1, ge=0)
    unknown_after_s: float = Field(1.0, ge=0)
    max_age_s: float = Field(0.2, ge=0)
    unreadable_s: float = Field(3.0, gt=0)


class RedLightRule(StrictModel):
    """A stop line and the head that controls it."""

    name: str
    head: str
    line: LineConfig
    direction: Literal["in", "out", "any"] = "any"
    """Which crossings are checked ("in" = moving to the left of start -> end)."""
    grace_s: float = Field(0.5, ge=0)
    """A crossing in the first ``grace_s`` of red is not a violation."""
    test: bool = False
    """A test rule: its events are marked ``test_rule`` and say TEST; not real violations."""


class WrongWayRule(StrictModel):
    name: str
    lane: PolygonConfig
    allowed: tuple[float, float]
    """Direction of travel allowed in the lane, in the image (x right, y down)."""
    min_seconds: float = Field(1.0, gt=0)
    window_s: float = Field(0.5, gt=0)
    min_speed: float = Field(0.015, ge=0)
    """Slower than this (share of the frame width per second) is not "moving"."""
    max_cosine: float = Field(-0.5, ge=-1, le=1)

    @field_validator("allowed")
    @classmethod
    def _not_zero(cls, value: tuple[float, float]) -> tuple[float, float]:
        if value[0] == 0 and value[1] == 0:
            raise ValueError("allowed must be a direction, not (0, 0)")
        return value


class NoStoppingRule(StrictModel):
    name: str
    zone: PolygonConfig
    stop_seconds: float = Field(5.0, gt=0)
    clear_seconds: float = Field(2.0, ge=0)
    still_window_s: float = Field(1.0, gt=0)
    still_iou: float = Field(0.8, gt=0, le=1)
    days: list[str] = Field(default_factory=lambda: ["mon", "tue", "wed", "thu", "fri",
                                                     "sat", "sun"])
    hours: list[str] = Field(default_factory=lambda: ["00:00-24:00"])

    def schedule(self) -> Schedule:
        return Schedule(tuple(self.days), tuple(self.hours))

    @model_validator(mode="after")
    def _check_schedule(self) -> NoStoppingRule:
        self.schedule()
        return self


class ClockConfig(StrictModel):
    video_start: datetime | None = None
    """Local date and time of the first frame of a video **file**, for the schedules; empty:
    the time the run started. A live source always uses the clock."""


class OutputConfig(StrictModel):
    highlight_seconds: float = Field(2.0, ge=0)
    parked_px: float = Field(25.0, ge=0)
    """A track that never moved this far from where it appeared gets no label (parked)."""
    inset_scale: int = Field(4, ge=1, le=10)
    """The signal heads are shown enlarged this many times in the corner of the video."""


class TrafficViolationsConfig(ProjectConfig):
    detect_region: PolygonConfig | None = None
    """Vehicles are detected in this area only (the model sees its bounding box)."""
    heads: list[HeadConfig] = Field(default_factory=list)
    signal: SignalConfig = Field(default_factory=SignalConfig)
    red_light: list[RedLightRule] = Field(default_factory=list)
    wrong_way: list[WrongWayRule] = Field(default_factory=list)
    no_stopping: list[NoStoppingRule] = Field(default_factory=list)
    clock: ClockConfig = Field(default_factory=ClockConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @model_validator(mode="after")
    def _check_names(self) -> TrafficViolationsConfig:
        heads = [head.name for head in self.heads]
        if len(set(heads)) != len(heads):
            raise ValueError(f"head names must differ: {heads}")
        for rule in self.red_light:
            if rule.head not in heads:
                raise ValueError(f"red_light rule {rule.name!r}: no head named {rule.head!r} "
                                 f"(heads: {heads})")
        names = [r.name for r in (*self.red_light, *self.wrong_way, *self.no_stopping)]
        if len(set(names)) != len(names):
            raise ValueError(f"rule names must differ: {names}")
        return self

    def without_test_rules(self) -> TrafficViolationsConfig:
        return self.model_copy(update={"red_light": [r for r in self.red_light if not r.test]})


# --------------------------------------------------------------------------- pipeline


class TrafficViolationsPipeline(EventSource):
    """Implements ``core.runner.FramePipeline``; emits ``core.events`` (see README, Events)."""

    def __init__(self, config: TrafficViolationsConfig,
                 segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)

    # ------------------------------------------------------------------ setup

    def start(self, info: VideoInfo) -> None:
        width, height = info.resolution_wh
        self.fps = info.fps
        self.size = (width, height)
        config = self.config
        self.tracker = Tracker(info.fps, config.tracker)
        self.annotator = SceneAnnotator.from_config(wide_size(width, height), config.annotation)
        self.class_names = self.segmenter.class_names
        start = config.clock.video_start if config.clock.video_start and not info.realtime \
            else datetime.now()
        self.clock_start = start.replace(tzinfo=None)
        self.region = None if config.detect_region is None \
            else config.detect_region.to_pixels(width, height)
        if self.region is not None:
            x0, y0 = self.region.min(axis=0)
            x1, y1 = self.region.max(axis=0) + 1
            self.region_box = (int(max(0, x0)), int(max(0, y0)), int(min(width, x1)),
                               int(min(height, y1)))
        self.heads = {h.name: h.to_pixels(width, height) for h in config.heads}
        self.signals = {h.name: SignalTracker(info.fps, config.signal.confirm_s,
                                              config.signal.unknown_after_s)
                        for h in config.heads}
        self.unreadable: dict[str, bool] = {h.name: False for h in config.heads}
        self.readings: dict[str, str] = {}
        self.lines = []
        for rule in config.red_light:
            start_px, end_px = rule.line.to_pixels(width, height)
            self.lines.append((rule, LineCounter(start_px, end_px, rule.line.anchor,
                                                 rule.line.min_frames)))
        self.lanes = [(rule, WrongWayMonitor(
            rule.lane.to_pixels(width, height), rule.allowed, info.fps,
            min_seconds=rule.min_seconds, window_s=rule.window_s,
            min_speed=rule.min_speed * width, max_cosine=rule.max_cosine))
            for rule in config.wrong_way]
        self.zones = [(rule, NoStoppingZone(
            rule.zone.to_pixels(width, height), info.fps, stop_seconds=rule.stop_seconds,
            clear_seconds=rule.clear_seconds, still_window_s=rule.still_window_s,
            still_iou=rule.still_iou), rule.schedule()) for rule in config.no_stopping]
        self.zone_active = [True] * len(self.zones)
        self.timeline: list[dict] = []
        self.crossings: list[dict] = []
        self.violations: list[dict] = []
        self.stops: list[dict] = []
        self.highlight: dict[int, tuple[int, int]] = {}     # track -> (colour index, until)
        self.track_ids: set[int] = set()
        self.first_anchor: dict[int, np.ndarray] = {}
        self.moved: dict[int, float] = {}       # furthest the track has been from its start
        self.first_frame: int | None = None
        self.last_index = -1

    def clock(self, index: int) -> datetime:
        """Local time of frame ``index`` (for the schedules)."""
        return self.clock_start + timedelta(seconds=index / self.fps)

    # ------------------------------------------------------------------ per frame

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        self.last_index = index
        if self.first_frame is None:
            self.first_frame = index
        self._read_heads(frame, index)
        tracked = self.tracker.update(self._detect(frame))
        ids = [] if len(tracked) == 0 else [int(i) for i in tracked.tracker_id]
        self.track_ids.update(ids)
        boxes = tracked.xyxy if len(tracked) else np.zeros((0, 4))
        for track_id, anchor in zip(ids, bottom_centres(boxes), strict=True):
            start = self.first_anchor.setdefault(track_id, anchor)
            self.moved[track_id] = max(self.moved.get(track_id, 0.0),
                                       float(np.linalg.norm(anchor - start)))
        self._red_light(frame, tracked, ids, boxes, index)
        self._wrong_way(tracked, ids, boxes, index)
        self._no_stopping(boxes, index)
        return self._draw(frame, tracked, ids, index)

    def _detect(self, frame: np.ndarray) -> sv.Detections:
        if self.region is None:
            detections = self.segmenter.predict(frame)
        else:
            x0, y0, x1, y1 = self.region_box
            detections = self.segmenter.predict(np.ascontiguousarray(frame[y0:y1, x0:x1]))
            if len(detections):
                detections.xyxy = detections.xyxy + np.array([x0, y0, x0, y0], dtype=np.float32)
        detections.mask = None  # boxes are enough here; full-frame masks would cost time
        if len(detections) and self.region is not None:
            detections = detections[inside(self.region, bottom_centres(detections.xyxy))]
        return detections

    def _read_heads(self, frame: np.ndarray, index: int) -> None:
        signal = self.config.signal
        row: dict = {"time_s": round(index / self.fps, 3), "frame": index}
        for head in self.config.heads:
            reading = read_head(crop_box(frame, self.heads[head.name]), layout=head.layout,
                                min_margin=signal.min_margin, min_width=signal.min_width)
            self.readings[head.name] = reading.state
            tracker = self.signals[head.name]
            tracker.update(reading.state, index)
            state = tracker.state
            row[head.name] = state
            row[f"{head.name}_level"] = LEVEL[state]
            self._check_readable(head.name, tracker, index)
        self.timeline.append(row)

    def _check_readable(self, name: str, tracker: SignalTracker, index: int) -> None:
        """A head that stays unreadable is worth telling: the camera may have moved."""
        limit = self.config.signal.unreadable_s
        unreadable = tracker.state == "unknown" and tracker.seconds_in_state(index) >= limit
        if unreadable and not self.unreadable[name]:
            self.unreadable[name] = True
            self.events.emit(Event(
                "signal_unreadable", index, "warning", zone=f"head {name}",
                box=self.heads[name], episode=f"head-{name}-{tracker.since}",
                values={"head": name, "unknown_s": round(tracker.seconds_in_state(index), 2)},
                message=f"head {name} unreadable for {limit:g} s (moved camera? hidden?)"))
        elif not unreadable and self.unreadable[name] and tracker.state != "unknown":
            self.unreadable[name] = False
            self.events.emit(Event(
                "signal_readable", index, "info", zone=f"head {name}", evidence=False,
                values={"head": name, "state": tracker.state},
                message=f"head {name} readable again ({tracker.state})"))

    def _red_light(self, frame: np.ndarray, tracked: sv.Detections, ids: list[int],
                   boxes: np.ndarray, index: int) -> None:
        for rule, counter in self.lines:
            for crossing in counter.update(tracked, index):
                if rule.direction != "any" and crossing.direction != rule.direction:
                    continue
                signal = self.signals[rule.head]
                state = signal.state_at(index, self.config.signal.max_age_s)
                red_s = signal.seconds_in_state(index) if state == "red" else 0.0
                # Red since the first frame: the light turned red before the video started,
                # so red_for_s is a lower bound.
                from_start = state == "red" and signal.since <= (self.first_frame or 0)
                verdict = red_light_verdict(state, red_s, rule.grace_s)
                name = self.class_names.get(crossing.class_id, str(crossing.class_id))
                row = {"time_s": round(index / self.fps, 2), "frame": index, "rule": rule.name,
                       "track_id": crossing.tracker_id, "class": name,
                       "direction": crossing.direction, "head": rule.head, "light": state,
                       "red_for_s": round(red_s, 2), "verdict": verdict, "test_rule": rule.test}
                self.crossings.append(row)
                if verdict != "violation":
                    continue
                box = boxes[ids.index(crossing.tracker_id)]
                self.highlight[crossing.tracker_id] = (RED_LIGHT, self._until(index))
                self._violation(index, "red_light", rule.name, rule.test, crossing.tracker_id,
                                name, f"{red_s:.1f} s into red, head {rule.head}")
                prefix = "TEST rule, not a violation: " if rule.test else ""
                signal_crop = crop_box(frame, self.heads[rule.head])
                extras = {} if signal_crop.size == 0 else {"signal": head_picture(
                    signal_crop, f"head {rule.head}: {state} {red_s:.1f} s", STATE_BGR[state])}
                self.events.emit(Event(
                    "red_light", index, "warning", track_id=crossing.tracker_id,
                    zone=rule.name, box=box, episode=f"red-light-{crossing.tracker_id}",
                    values={"rule": rule.name, "test_rule": rule.test, "head": rule.head,
                            "light": state, "red_for_s": round(red_s, 2),
                            "red_before_video_start": from_start, "grace_s": rule.grace_s,
                            "direction": crossing.direction, "class": name},
                    extras=extras,
                    message=f"{prefix}#{crossing.tracker_id} {name} crossed '{rule.name}' "
                            f"{red_s:.1f} s into red (head {rule.head})"))

    def _wrong_way(self, tracked: sv.Detections, ids: list[int], boxes: np.ndarray,
                   index: int) -> None:
        anchors = bottom_centres(boxes)
        for rule, monitor in self.lanes:
            for alert in monitor.update(ids, anchors, index):
                name = self.class_names.get(int(tracked.class_id[ids.index(alert.track_id)]),
                                            "vehicle")
                self.highlight[alert.track_id] = (WRONG_WAY, self._until(index))
                self._violation(index, "wrong_way", rule.name, False, alert.track_id, name,
                                f"against the lane for {alert.against_s:.1f} s")
                self.events.emit(Event(
                    "wrong_way", index, "alarm", track_id=alert.track_id, zone=rule.name,
                    box=boxes[ids.index(alert.track_id)],
                    episode=f"wrong-way-{alert.track_id}",
                    values={"rule": rule.name, "against_s": alert.against_s,
                            "speed_px_s": alert.speed_px_s, "cosine": alert.cosine,
                            "class": name},
                    message=f"#{alert.track_id} {name} WRONG WAY in '{rule.name}' "
                            f"({alert.against_s:.1f} s against)"))

    def _no_stopping(self, boxes: np.ndarray, index: int) -> None:
        moment = self.clock(index)
        for number, (rule, zone, schedule) in enumerate(self.zones):
            active = schedule.active(moment)
            self.zone_active[number] = active
            for change in zone.update(boxes, index, active):
                episode = f"stop-{rule.name.replace(' ', '-')}-{zone.stopped_from or index}"
                if change.kind == "start":
                    self.stops.append({"rule": rule.name, "start_s": round(
                        (index - change.stopped_s * self.fps) / self.fps, 2),
                        "alarm_s": round(index / self.fps, 2), "end_s": None,
                        "stopped_s": None, "vehicles": change.vehicles})
                    self._violation(index, "no_stopping", rule.name, False, None, "vehicle",
                                    f"stopped {change.stopped_s:.1f} s")
                    self.events.emit(Event(
                        "no_stopping", index, "warning", zone=rule.name, box=change.box,
                        episode=episode,
                        values={"rule": rule.name, "stopped_s": change.stopped_s,
                                "vehicles": change.vehicles, "stop_seconds": rule.stop_seconds,
                                "local_time": moment.strftime("%Y-%m-%d %H:%M:%S")},
                        message=f"vehicle stopped {change.stopped_s:.1f} s in '{rule.name}'"))
                else:
                    if self.stops and self.stops[-1]["end_s"] is None:
                        self.stops[-1].update(end_s=round(index / self.fps, 2),
                                              stopped_s=change.stopped_s)
                    self.events.emit(Event(
                        "no_stopping_ended", index, "info", zone=rule.name, evidence=False,
                        values={"rule": rule.name, "stopped_s": change.stopped_s,
                                "reason": change.reason},
                        message=f"'{rule.name}' clear after {change.stopped_s:.1f} s"))

    def _until(self, index: int) -> int:
        return index + round(self.config.output.highlight_seconds * self.fps)

    def _violation(self, index: int, kind: str, rule: str, test: bool, track_id: int | None,
                   name: str, detail: str) -> None:
        self.violations.append({"time_s": round(index / self.fps, 2), "frame": index,
                                "kind": kind, "rule": rule, "test_rule": test,
                                "track_id": "" if track_id is None else track_id,
                                "class": name, "detail": detail})

    # ------------------------------------------------------------------ drawing

    def _draw(self, frame: np.ndarray, tracked: sv.Detections, ids: list[int],
              index: int) -> np.ndarray:
        scene = frame.copy()
        width, height = self.size
        if self.region is not None:
            cv2.polylines(scene, [self.region.reshape(-1, 1, 2)], True, (200, 200, 200), 1,
                          cv2.LINE_AA)
        for (rule, zone, _), active in zip(self.zones, self.zone_active, strict=True):
            stopped = zone.seconds_stopped(index)
            color = (40, 40, 235) if zone.alarm else ORANGE if len(zone.stationary) \
                else (0, 220, 255) if active else (150, 150, 150)
            label = f"{rule.name}: " + (f"STOPPED {stopped:.1f} s" if zone.alarm
                                        else f"stopping {stopped:.1f} s" if len(zone.stationary)
                                        else "clear" if active else "rule off now")
            polygon = rule.zone.to_pixels(width, height)
            draw_polygon(scene, polygon, color=color, fill_opacity=0.12)
            centre = polygon.mean(axis=0)
            draw_tag(scene, label, (int(centre[0]), int(centre[1])), color=color,
                     scale=label_scale(scene) * 0.75)
        for rule, _monitor in self.lanes:
            lane = rule.lane.to_pixels(width, height)
            cv2.polylines(scene, [lane.reshape(-1, 1, 2)], True, MAGENTA, 1, cv2.LINE_AA)
            centre = lane.mean(axis=0)
            arrow = np.asarray(rule.allowed, float) / np.linalg.norm(rule.allowed) * 50
            tail = (int(centre[0] - arrow[0] / 2), int(lane[:, 1].max()) - 8)
            tip = (int(tail[0] + arrow[0]), int(tail[1] + arrow[1]))
            cv2.arrowedLine(scene, tail, tip, MAGENTA, 2, cv2.LINE_AA, tipLength=0.3)
            draw_tag(scene, f"{rule.name}: this way", (tip[0] - 80, tip[1]), color=MAGENTA,
                     scale=label_scale(scene) * 0.7)
        for rule, counter in self.lines:
            state = self.signals[rule.head].state
            draw_line(scene, counter.start, counter.end, color=STATE_BGR[state],
                      show_direction=False)
            tag = f"{rule.name} (head {rule.head})" + (" TEST" if rule.test else "")
            draw_tag(scene, tag, (counter.end[0], counter.end[1] - 14),
                     color=STATE_BGR[state], scale=label_scale(scene) * 0.75)
        if len(tracked):
            # Vehicles that have not moved (parked beyond the road) get a thin grey box only.
            still = self.config.output.parked_px
            moving = np.array([self.moved.get(t, 0.0) >= still or t in self.highlight
                               for t in ids], dtype=bool)
            for x0, y0, x1, y1 in tracked.xyxy[~moving].astype(int):
                cv2.rectangle(scene, (x0, y0), (x1, y1), (150, 150, 150), 1, cv2.LINE_AA)
            shown = tracked[moving]
            colours, labels = [], []
            for track_id, label in zip([t for t, m in zip(ids, moving, strict=True) if m],
                                       track_labels(shown, self.class_names), strict=True):
                mark = self.highlight.get(track_id)
                colour = mark[0] if mark and mark[1] >= index else NORMAL
                colours.append(colour)
                labels.append(label + {RED_LIGHT: " RED LIGHT", WRONG_WAY: " WRONG WAY"}
                              .get(colour, ""))
            if len(shown):
                scene = self.annotator.draw(scene, shown, labels, color_index=colours)
        self._draw_heads(scene, frame)
        self._draw_caption(scene, index)
        return scene

    def _draw_heads(self, scene: np.ndarray, frame: np.ndarray) -> None:
        """Each head boxed in its state colour, and all of them enlarged in a row that ends just
        left of the leftmost head (top-left corner when there is no room there)."""
        scale = self.config.output.inset_scale
        insets = []
        for head in self.config.heads:
            box = self.heads[head.name]
            state = self.signals[head.name].state
            colour = STATE_BGR[state]
            cv2.rectangle(scene, (box[0] - 2, box[1] - 2), (box[2] + 1, box[3] + 1), BLACK, 3)
            cv2.rectangle(scene, (box[0] - 2, box[1] - 2), (box[2] + 1, box[3] + 1), colour, 1)
            draw_tag(scene, head.name, (box[0] + (box[2] - box[0]) // 2, box[3] + 12),
                     color=colour, scale=label_scale(scene) * 0.6)
            crop = crop_box(frame, box)
            if crop.size:
                big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
                insets.append((f"{head.name} {state[:3]}", colour, big))
        if not insets:
            return
        slots = [max(big.shape[1], 46) for _, _, big in insets]
        row = sum(slots) + 16 * (len(slots) - 1) + 8          # with the 4 px frames
        left = min(box[0] for box in self.heads.values())
        x = left - 12 - row + 4 if left - 12 - row >= 10 else 10
        y = 10
        for (text, colour, big), slot in zip(insets, slots, strict=True):
            h, w = big.shape[:2]
            if y + h + 40 > scene.shape[0] or x + w + 8 > scene.shape[1]:
                break
            cv2.rectangle(scene, (x - 4, y - 4), (x + slot + 4, y + h + 30), BLACK, -1)
            scene[y:y + h, x:x + w] = big
            cv2.rectangle(scene, (x - 4, y - 4), (x + slot + 4, y + h + 30), colour, 2)
            cv2.putText(scene, text, (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX,
                        label_scale(scene) * 0.75, colour, 2, cv2.LINE_AA)
            x += slot + 16

    def _draw_caption(self, scene: np.ndarray, index: int) -> None:
        counts = {"red_light": 0, "wrong_way": 0, "no_stopping": 0}
        for row in self.violations:
            counts[row["kind"]] += 1
        tests = any(rule.test for rule in self.config.red_light)
        text = (f"t {index / self.fps:5.1f} s   red light {counts['red_light']}"
                + (" (TEST rule)" if tests else "")
                + f"   wrong way {counts['wrong_way']}   no stopping {counts['no_stopping']}")
        lines = [text]
        if tests:
            lines.append("TEST rule: the test line is tied to a head that does not control "
                         "this flow - no real violation")
        scale = label_scale(scene) * 0.8
        # Bottom right, above the snapshot caption that core.events writes bottom left.
        right = scene.shape[1]
        y = scene.shape[0] - max(30, round(scene.shape[0] * 0.07))
        for line in reversed(lines):
            (w, h), base = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
            cv2.rectangle(scene, (right - w - 16, y - h - base - 6), (right, y + 4), BLACK, -1)
            cv2.putText(scene, line, (right - w - 8, y - base), cv2.FONT_HERSHEY_SIMPLEX, scale,
                        WHITE, 2, cv2.LINE_AA)
            y -= h + base + 12

    # ------------------------------------------------------------------ results

    def summary(self) -> dict:
        width, height = self.size
        heads = {}
        for head in self.config.heads:
            changes = [{"time_s": round(frame / self.fps, 2), "state": state}
                       for frame, state in self.signals[head.name].changes]
            seconds: dict[str, float] = {}
            for row in self.timeline:
                seconds[row[head.name]] = seconds.get(row[head.name], 0) + 1 / self.fps
            heads[head.name] = {"box_px": list(self.heads[head.name]),
                                "width_px": self.heads[head.name][2] - self.heads[head.name][0],
                                "controls": head.controls, "changes": changes,
                                "seconds_by_state": {k: round(v, 1) for k, v in
                                                     sorted(seconds.items())}}
        rules = []
        for rule, counter in self.lines:
            rows = [c for c in self.crossings if c["rule"] == rule.name]
            verdicts: dict[str, int] = {}
            for row in rows:
                verdicts[row["verdict"]] = verdicts.get(row["verdict"], 0) + 1
            rules.append({"rule": rule.name, "kind": "red_light", "test_rule": rule.test,
                          "head": rule.head, "direction": rule.direction,
                          "line_px": [list(counter.start), list(counter.end)],
                          "crossings": len(rows), "verdicts": verdicts})
        for rule, monitor in self.lanes:
            rules.append({"rule": rule.name, "kind": "wrong_way", "allowed": list(rule.allowed),
                          "alerts": len(monitor.reported)})
        for rule, _, _ in self.zones:
            rules.append({"rule": rule.name, "kind": "no_stopping",
                          "days": rule.days, "hours": rule.hours,
                          "violations": sum(1 for s in self.stops if s["rule"] == rule.name),
                          "episodes": [s for s in self.stops if s["rule"] == rule.name]})
        return {
            "model": self.config.model.weights,
            "imgsz": self.config.model.imgsz,
            "detect_region_px": None if self.region is None else list(self.region_box),
            "frame_size": [width, height],
            "clock_start": self.clock_start.isoformat(timespec="seconds"),
            "vehicles_tracked": len(self.track_ids),
            "test_rules": [r.name for r in self.config.red_light if r.test],
            "heads": heads,
            "rules": rules,
            "violations": {kind: sum(1 for v in self.violations if v["kind"] == kind)
                           for kind in ("red_light", "wrong_way", "no_stopping")},
            "violations_from_test_rules": sum(1 for v in self.violations if v["test_rule"]),
        }

    def table(self) -> list[dict]:
        rows = []
        for rule, _ in self.lines:
            crossings = [c for c in self.crossings if c["rule"] == rule.name]
            rows.append({"rule": rule.name, "kind": "red light" + (" (TEST)" if rule.test
                                                                    else ""),
                         "checked": f"{len(crossings)} crossings, head {rule.head}",
                         "violations": sum(c["verdict"] == "violation" for c in crossings)})
        for rule, monitor in self.lanes:
            rows.append({"rule": rule.name, "kind": "wrong way",
                         "checked": f"{len(self.track_ids)} tracks",
                         "violations": len(monitor.reported)})
        for rule, _, _schedule in self.zones:
            rows.append({"rule": rule.name, "kind": "no stopping",
                         "checked": f"{', '.join(rule.hours)}",
                         "violations": sum(1 for s in self.stops if s["rule"] == rule.name)})
        return rows

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        files = {"signal timeline": write_table(output_dir / f"{stem}_signal_timeline.csv",
                                                self.timeline)}
        crossing_columns = ["time_s", "frame", "rule", "track_id", "class", "direction",
                            "head", "light", "red_for_s", "verdict", "test_rule"]
        files["crossings"] = _write(output_dir / f"{stem}_crossings.csv", self.crossings,
                                    crossing_columns)
        files["violations"] = _write(output_dir / f"{stem}_violations.csv", self.violations,
                                     ["time_s", "frame", "kind", "rule", "test_rule",
                                      "track_id", "class", "detail"])
        return files


def head_picture(crop: np.ndarray, text: str, colour: tuple[int, int, int],
                 scale: int = 8) -> np.ndarray:
    """The head as the reader saw it, enlarged ``scale`` times without smoothing, framed in
    its state colour with ``text`` below: the ``signal`` picture of a red-light event."""
    big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    h, w = big.shape[:2]
    (text_w, text_h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    width = max(w, text_w) + 24
    panel = np.zeros((h + text_h + base + 36, width, 3), np.uint8)
    x = (width - w) // 2
    panel[12:12 + h, x:x + w] = big
    cv2.rectangle(panel, (x - 3, 9), (x + w + 2, 12 + h + 2), colour, 2)
    cv2.putText(panel, text, ((width - text_w) // 2, h + 24 + text_h),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA)
    return panel


def _write(path: Path, rows: list[dict], columns: list[str]) -> Path:
    """A CSV with a header even when there are no rows."""
    if rows:
        return write_table(path, [{key: row.get(key, "") for key in columns} for row in rows])
    path.write_text(",".join(columns) + "\n", encoding="utf-8", newline="\n")
    return path
