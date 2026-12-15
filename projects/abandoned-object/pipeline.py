"""Abandoned object: a background model finds what newly came to rest on the floor, people
(YOLO-seg + ByteTrack) are masked out of it and give each object an owner, and ``logic.py``
decides when an object is unattended, abandoned or picked up.

Everything heavy lives in ``core``; the decisions are made in ``logic.py``. This file wires the
blocks together, draws the video and writes the event log and the alarm snapshots.
"""

from __future__ import annotations

import csv
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from logic import (
    ABANDONED,
    ATTENDED,
    REMOVED,
    UNATTENDED,
    BackgroundModel,
    LeftLuggageMonitor,
    PeopleMemory,
    Person,
    Rules,
    StaticObject,
    colour_histogram,
    seconds_to_frames,
)
from pydantic import Field

from core.annotate import BLACK, FONT, WHITE, SceneAnnotator, draw_panel, text_scale
from core.config import PolygonConfig, ProjectConfig, StrictModel
from core.events import Event, EventSource
from core.models import Segmenter, build_segmenter
from core.runner import write_table
from core.tracking import Tracker
from core.video import VideoInfo


class BackgroundConfig(StrictModel):
    """The long-term / short-term background model (see ``logic.BackgroundModel``)."""

    long_side: int = Field(480, ge=64)
    learn_seconds: float = Field(2.0, gt=0)
    short_seconds: float = Field(1.9, gt=0)
    sample_every: int = Field(4, ge=1)
    change_threshold: float = Field(35.0, gt=0)
    still_threshold: float = Field(25.0, gt=0)
    rest_seconds: float = Field(1.5, gt=0)
    adapt_seconds: float = Field(30.0, ge=0)
    people_margin: float = Field(0.012, ge=0)


class ObjectConfig(StrictModel):
    """Which blobs are objects and when an object is gone."""

    min_size: float = Field(0.02, gt=0, le=1)
    max_size: float = Field(0.12, gt=0, le=1)
    clear_seconds: float = Field(0.5, gt=0)
    present_fraction: float = Field(0.35, gt=0, le=1)
    ghost_check: bool = True


class RulesConfig(StrictModel):
    """Owner, unattended and abandoned (see ``logic.Rules``)."""

    radius: float = Field(0.16, gt=0)
    owner_seconds: float = Field(3.0, gt=0)
    unattended_seconds: float = Field(3.0, ge=0)
    abandoned_seconds: float = Field(11.0, ge=0)
    attend_seconds: float = Field(0.4, ge=0)
    person_hold_seconds: float = Field(0.8, ge=0)
    owner_match: float = Field(0.35, ge=0, le=1)


class OutputConfig(StrictModel):
    min_long_side: int = Field(720, ge=0)
    """Videos with a shorter long side are drawn enlarged by a whole factor (0 = never)."""
    snapshots: bool = True


class AbandonedObjectConfig(ProjectConfig):
    """``config.yaml`` schema: the shared project fields plus the floor and the rules."""

    floor: PolygonConfig | None = None
    background: BackgroundConfig = Field(default_factory=BackgroundConfig)
    objects: ObjectConfig = Field(default_factory=ObjectConfig)
    rules: RulesConfig = Field(default_factory=RulesConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)


STATE_COLOURS = {  # BGR
    "no owner": (170, 170, 170),
    ATTENDED: (0, 215, 255),
    UNATTENDED: (0, 140, 255),
    ABANDONED: (60, 60, 235),
    REMOVED: (90, 205, 90),
}
PERSON_PALETTE = ["#5b9bd5", "#ffd700"]  # people, owners of an object still in place
EVENT_TEXT = {
    "placed": "put down", "unattended": "unattended", "attended": "attended again",
    "abandoned": "ABANDONED", "person_near": "person back at it", "picked_up": "picked up",
    "removed": "removed, nobody near",
}


EVENT_COLUMNS = ["time_s", "frame", "object", "event", "person", "note"]
EVENT_SEVERITY = {"unattended": "warning", "abandoned": "alarm"}  # the rest: info


def write_rows(path: Path, rows: list[dict], columns: list[str]) -> Path:
    """A CSV with a header even when there are no rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def state_of(obj: StaticObject) -> str:
    return obj.state if obj.owned or obj.state == REMOVED else "no owner"


class AbandonedObjectPipeline(EventSource):
    """Implements ``core.runner.FramePipeline``; emits ``core.events`` (see README, Events)."""

    def __init__(self, config: AbandonedObjectConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)

    # -- set-up ------------------------------------------------------------------------------

    def start(self, info: VideoInfo) -> None:
        config, fps = self.config, info.fps
        self.fps = fps
        self.size = (info.width, info.height)
        long_side = max(info.width, info.height)
        self.scale = min(1.0, config.background.long_side / long_side)  # analysis / input
        self.small = (max(1, round(info.width * self.scale)),
                      max(1, round(info.height * self.scale)))
        self.zoom = max(1, round(config.output.min_long_side / long_side)) \
            if config.output.min_long_side and long_side < config.output.min_long_side else 1
        width, height = self.small
        roi = np.ones((height, width), bool)
        self.floor_px = None
        if config.floor is not None:
            polygon = config.floor.to_pixels(width, height)
            roi = np.zeros((height, width), np.uint8)
            cv2.fillPoly(roi, [polygon.reshape(-1, 1, 2)], 1)
            roi = roi.astype(bool)
            self.floor_px = config.floor.to_pixels(info.width * self.zoom, info.height * self.zoom)
        bg = config.background
        background = BackgroundModel(
            (height, width), learn_frames=seconds_to_frames(bg.learn_seconds, fps),
            sample_every=bg.sample_every,
            short_samples=max(3, round(bg.short_seconds * fps / bg.sample_every)),
            change_threshold=bg.change_threshold, still_threshold=bg.still_threshold,
            rest_frames=max(1, seconds_to_frames(bg.rest_seconds, fps)),
            adapt_frames=seconds_to_frames(bg.adapt_seconds, fps), roi=roi)
        r, o = config.rules, config.objects
        rules = Rules(
            radius=r.radius * width, owner_frames=seconds_to_frames(r.owner_seconds, fps),
            unattended_frames=seconds_to_frames(r.unattended_seconds, fps),
            abandoned_frames=seconds_to_frames(r.abandoned_seconds, fps),
            attend_frames=max(1, seconds_to_frames(r.attend_seconds, fps)),
            clear_frames=max(1, seconds_to_frames(o.clear_seconds, fps)),
            present_fraction=o.present_fraction, owner_match=r.owner_match,
            pickup_frames=seconds_to_frames(2.0, fps),
            min_side=max(3, round(o.min_size * width)), max_side=max(4, round(o.max_size * width)),
            min_area=max(9, round((o.min_size * width) ** 2 * 0.5)),
            ghost_ratio=1.0 if o.ghost_check else 0.0)
        memory = PeopleMemory(
            hold_frames=seconds_to_frames(r.person_hold_seconds, fps),
            history_frames=rules.owner_frames + background.rest_frames
            + background.short_lag_frames + rules.pickup_frames + seconds_to_frames(1, fps))
        self.monitor = LeftLuggageMonitor(background, rules, memory)
        self.tracker = Tracker(fps, config.tracker)
        self.annotator = SceneAnnotator(
            (info.width * self.zoom, info.height * self.zoom),
            **{**config.annotation.model_dump(), "palette": PERSON_PALETTE, "color_by": "class"})
        self.margin = max(1, round(config.background.people_margin * width))
        self.recent: deque[tuple[int, np.ndarray, list[Person]]] = deque(
            maxlen=memory.history_frames + 1)
        self.snapshots: list[tuple[int, int, np.ndarray]] = []
        self.put_down: dict[int, np.ndarray] = {}
        self.timeline: list[dict] = []
        self.frames = 0

    # -- per frame ---------------------------------------------------------------------------

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        detections = self.segmenter.predict(frame)
        tracked = self.tracker.update(detections)
        small = frame if self.scale == 1.0 else cv2.resize(frame, self.small,
                                                           interpolation=cv2.INTER_AREA)
        blurred = cv2.GaussianBlur(small, (5, 5), 0)
        people_mask = self._people_mask(detections)
        people = self._people(tracked, small)
        events = self.monitor.update(blurred, people, people_mask, index)
        self.recent.append((index, frame, people))
        self.frames += 1
        scene = self._draw(frame, tracked, index)
        self._log(index, people)
        for event in events:
            self._emit(event)
        if self.config.output.snapshots:
            for event in events:
                if event.kind == "placed":
                    self.put_down[event.object_id] = self._put_down_image(event.object_id)
                elif event.kind == "abandoned":
                    left = self.put_down.get(event.object_id)
                    if left is None:
                        left = self._put_down_image(event.object_id)
                    self.snapshots.append((event.object_id, index, np.hstack([left, scene])))
        return scene

    def _emit(self, event) -> None:
        """``core.events``: every state change of an object that has an owner."""
        obj = next(o for o in self.monitor.objects if o.object_id == event.object_id)
        self.events.emit(Event(
            event.kind, event.frame, EVENT_SEVERITY.get(event.kind, "info"),
            track_id=obj.object_id, zone=None if self.config.floor is None
            else self.config.floor.name,
            box=tuple(v / self.scale for v in obj.box),
            values={"object": obj.object_id, "owner": obj.owner, "person": event.person,
                    "note": event.note},
            episode=f"object-{obj.object_id}",
            message=f"object {obj.object_id} {EVENT_TEXT[event.kind]}",
            evidence=True if event.kind == "picked_up" else None))

    def _people_mask(self, detections: sv.Detections) -> np.ndarray:
        """Every detected person (tracked or not), grown by a margin, at analysis size."""
        width, height = self.small
        mask = np.zeros((height, width), np.uint8)
        for i in range(len(detections)):
            if detections.mask is not None:
                person = detections.mask[i].astype(np.uint8)
                if self.scale != 1.0:
                    person = cv2.resize(person, self.small, interpolation=cv2.INTER_NEAREST)
                mask |= person
            else:
                x0, y0, x1, y1 = (detections.xyxy[i] * self.scale).round().astype(int)
                mask[max(0, y0):y1, max(0, x0):x1] = 1
        if self.margin:
            size = 2 * self.margin + 1
            mask = cv2.dilate(mask, np.ones((size, size), np.uint8))
        return mask.astype(bool)

    def _people(self, tracked: sv.Detections, small: np.ndarray) -> list[Person]:
        people = []
        for i in range(len(tracked)):
            box = tuple(float(v) * self.scale for v in tracked.xyxy[i])
            histogram = None
            if tracked.mask is not None:
                mask = tracked.mask[i].astype(np.uint8)
                if self.scale != 1.0:
                    mask = cv2.resize(mask, self.small, interpolation=cv2.INTER_NEAREST)
                histogram = colour_histogram(small, mask)
            people.append(Person(int(tracked.tracker_id[i]), box, histogram))
        return people

    def _log(self, index: int, people: list[Person]) -> None:
        active = [obj for obj in self.monitor.active if obj.owned]
        nearest = [obj.nearest[1] / self.scale for obj in active if obj.nearest is not None]
        self.timeline.append({
            "time_s": round(index / self.fps, 2), "frame": index, "people": len(people),
            "objects": len(active),
            "unattended": sum(obj.state == UNATTENDED for obj in active),
            "abandoned": sum(obj.state == ABANDONED for obj in active),
            "nearest_person_px": round(min(nearest), 1) if nearest else "",
        })

    # -- drawing -----------------------------------------------------------------------------

    def _zoomed(self, frame: np.ndarray) -> np.ndarray:
        if self.zoom == 1:
            return frame.copy()
        return cv2.resize(frame, None, fx=self.zoom, fy=self.zoom, interpolation=cv2.INTER_CUBIC)

    def _to_output(self, box) -> tuple[int, int, int, int]:
        factor = self.zoom / self.scale
        return tuple(int(round(v * factor)) for v in box)

    def _draw(self, frame: np.ndarray, tracked: sv.Detections, index: int) -> np.ndarray:
        scene = self._zoomed(frame)
        if self.floor_px is not None:
            cv2.polylines(scene, [self.floor_px.reshape(-1, 1, 2)], True, (190, 190, 190), 1,
                          cv2.LINE_AA)
        owners = {obj.owner for obj in self.monitor.active if obj.owned}
        if len(tracked):
            people = tracked[np.arange(len(tracked))]
            people.xyxy = people.xyxy * self.zoom
            if people.mask is not None and self.zoom != 1:
                people.mask = np.kron(people.mask, np.ones((self.zoom, self.zoom), bool))
            colours = [1 if int(t) in owners else 0 for t in people.tracker_id]
            labels = [f"#{int(t)} owner" if int(t) in owners else f"#{int(t)}"
                      for t in people.tracker_id]
            scene = self.annotator.draw(scene, people, labels, color_index=colours)
        for obj in self.monitor.objects:
            self._draw_object(scene, obj, tracked, index)
        self._draw_panel(scene, index)
        return scene

    def _draw_object(self, scene: np.ndarray, obj: StaticObject, tracked: sv.Detections,
                     index: int) -> None:
        if obj.state == REMOVED and index - obj.removed_frame > 2 * self.fps:
            return
        if not obj.owned and obj.state == REMOVED:
            return
        state = state_of(obj)
        colour = STATE_COLOURS[state]
        x0, y0, x1, y1 = self._to_output(obj.box)
        pad = max(3, self.zoom * 2)
        x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
        thick = 2 if state in ("no owner", ATTENDED, REMOVED) else 3
        centre = ((x0 + x1) // 2, (y0 + y1) // 2)
        if obj.owned and obj.state in (UNATTENDED, ABANDONED):
            radius = int(round(self.monitor.rules.radius * self.zoom / self.scale))
            cv2.circle(scene, centre, radius, colour, 1, cv2.LINE_AA)
        if obj.owned and obj.state not in (REMOVED,) and len(tracked):
            ids = tracked.tracker_id.tolist()
            if obj.owner in ids:
                bx0, by0, bx1, by1 = (tracked.xyxy[ids.index(obj.owner)] * self.zoom).astype(int)
                cv2.line(scene, centre, ((bx0 + bx1) // 2, (by0 + by1) // 2), colour, 1,
                         cv2.LINE_AA)
        cv2.rectangle(scene, (x0, y0), (x1, y1), BLACK, thick + 2, cv2.LINE_AA)
        cv2.rectangle(scene, (x0, y0), (x1, y1), colour, thick, cv2.LINE_AA)
        label = self._object_label(obj)
        scale = text_scale(scene) * 0.9
        thickness = max(1, round(scale * 1.6))
        (w, h), base = cv2.getTextSize(label, FONT, scale, thickness)
        tx = int(min(max(0, x0), scene.shape[1] - w - 6))
        ty = y0 - 6 if y0 - h - 10 >= 0 else y1 + h + 8
        cv2.rectangle(scene, (tx, ty - h - 4), (tx + w + 6, ty + base), colour, -1)
        luminance = 0.114 * colour[0] + 0.587 * colour[1] + 0.299 * colour[2]
        cv2.putText(scene, label, (tx + 3, ty - 2), FONT, scale,
                    BLACK if luminance > 140 else WHITE, thickness, cv2.LINE_AA)

    def _object_label(self, obj: StaticObject) -> str:
        name = f"object {obj.object_id}"
        if not obj.owned:
            return f"{name}: static, no owner"
        if obj.state == REMOVED:
            return f"{name}: picked up by #{obj.removed_by}" if obj.removed_by is not None \
                else f"{name}: gone"
        alone = self.monitor.alone_seconds(obj, self.fps)
        if obj.state == ATTENDED:
            return f"{name} (#{obj.owner})" + (f" alone {alone:.1f}s" if alone else "")
        return f"{name} {obj.state.upper()} {alone:.1f}s" if alone is not None \
            else f"{name} {obj.state.upper()}"

    def _draw_panel(self, scene: np.ndarray, index: int) -> None:
        rows = []
        for obj in self.monitor.objects:
            if not obj.owned or (obj.state == REMOVED and index - obj.removed_frame > 3 * self.fps):
                continue
            alone = self.monitor.alone_seconds(obj, self.fps)
            rows.append([f"object {obj.object_id}", f"#{obj.owner}", obj.state,
                         "" if alone is None else f"{alone:.1f}"])
        if not self.monitor.background.ready:
            title = f"Learning the empty scene   t = {index / self.fps:.1f} s"
        else:
            title = f"Left luggage   t = {index / self.fps:.1f} s"
        draw_panel(scene, rows or [["no object put down", "", "", ""]], title=title,
                   header=["object", "owner", "state", "alone s"], anchor="top-left")
        alarms = [obj for obj in self.monitor.active if obj.owned and obj.state == ABANDONED]
        if alarms:
            height, width = scene.shape[:2]
            border = max(4, round(min(height, width) / 120))
            cv2.rectangle(scene, (0, 0), (width - 1, height - 1), STATE_COLOURS[ABANDONED],
                          border)

    def _put_down_image(self, object_id: int) -> np.ndarray:
        """The kept frame nearest the moment the object came to rest, with its owner boxed
        (the left half of the alarm snapshot; made when the object is found)."""
        obj = next(o for o in self.monitor.objects if o.object_id == object_id)
        target = obj.rest_frame
        candidates = [(abs(i - target), i, f, p) for i, f, p in self.recent
                      if any(person.track_id == obj.owner for person in p)]
        if not candidates:
            candidates = [(abs(i - target), i, f, p) for i, f, p in self.recent]
        _, frame_index, frame, people = min(candidates, key=lambda c: c[0])
        left = self._zoomed(frame)
        colour = STATE_COLOURS[ABANDONED]
        x0, y0, x1, y1 = self._to_output(obj.box)
        cv2.rectangle(left, (x0 - 4, y0 - 4), (x1 + 4, y1 + 4), colour, 2, cv2.LINE_AA)
        for person in people:
            if person.track_id == obj.owner:
                px0, py0, px1, py1 = self._to_output(person.box)
                cv2.rectangle(left, (px0, py0), (px1, py1), STATE_COLOURS[ATTENDED], 2,
                              cv2.LINE_AA)
        draw_panel(left, [[f"owner #{obj.owner}", f"t = {frame_index / self.fps:.1f} s"]],
                   title=f"object {obj.object_id} put down", anchor="top-left")
        return left

    # -- results -----------------------------------------------------------------------------

    def _time(self, frame: int | None) -> float | str:
        return "" if frame is None else round(frame / self.fps, 2)

    def reported(self) -> list[StaticObject]:
        """Objects with an owner that were left alone at least once or are still there.

        The others were taken back while someone stayed with them - or were a person standing
        still whom the detector missed - and are listed apart in the summary.
        """
        return [obj for obj in self.monitor.objects if obj.owned
                and (obj.unattended_frame is not None or obj.state != REMOVED)]

    def object_rows(self) -> list[dict]:
        """One row per reported object (objects without an owner never raise an alarm)."""
        rows = []
        for obj in self.reported():
            rows.append({
                "object": obj.object_id,
                "owner": obj.owner,
                "put_down_s": self._time(max(obj.rest_frame, 0)),
                "unattended_s": self._time(obj.unattended_frame),
                "abandoned_s": self._time(obj.abandoned_frame),
                "removed_s": self._time(obj.removed_frame),
                "picked_up_by": "" if obj.removed_by is None else obj.removed_by,
                "by_owner": obj.by_owner,
                "state_at_end": obj.state,
            })
        return rows

    def event_rows(self) -> list[dict]:
        """Events of the reported objects, in time order."""
        ids = {obj.object_id for obj in self.reported()}
        events = sorted((e for e in self.monitor.events if e.object_id in ids),
                        key=lambda e: (e.frame, e.object_id))
        return [{
            "time_s": round(event.frame / self.fps, 2), "frame": event.frame,
            "object": event.object_id, "event": event.kind,
            "person": "" if event.person is None else event.person, "note": event.note,
        } for event in events]

    def table(self) -> list[dict]:
        return self.object_rows()

    def summary(self) -> dict:
        monitor, config = self.monitor, self.config
        rules = config.rules
        reported = {obj.object_id for obj in self.reported()}
        width = self.small[0]
        return {
            "model": {
                "backend": config.model.backend, "weights": config.model.weights,
                "confidence": config.model.confidence, "imgsz": config.model.imgsz,
                "device": self.segmenter.device,
            },
            "settings": {
                "analysis_size": list(self.small),
                "radius_px": round(rules.radius * width / self.scale, 1),
                "unattended_seconds": rules.unattended_seconds,
                "abandoned_seconds": rules.abandoned_seconds,
                "attend_seconds": rules.attend_seconds,
                "owner_seconds": rules.owner_seconds,
                "rest_seconds": config.background.rest_seconds,
                "learn_seconds": config.background.learn_seconds,
            },
            "objects_reported": len(self.reported()),
            "static_without_owner_ignored": sum(not obj.owned for obj in monitor.objects),
            "ghosts_absorbed": [{
                "time_s": self._time(frame), "box": [round(v / self.scale) for v in box],
            } for frame, box in monitor.ghosts],
            "alarms": sum(obj.abandoned_frame is not None for obj in monitor.objects),
            "objects": [{
                **row, "found_s": self._time(obj.confirmed_frame),
                "box": [round(v / self.scale) for v in obj.box],
                "owner_distance_px": round(obj.owner_distance / self.scale, 1),
            } for row, obj in zip(self.object_rows(), self.reported(), strict=True)],
            "taken_back_while_attended": [{
                "object": obj.object_id, "owner": obj.owner,
                "box": [round(v / self.scale) for v in obj.box],
                "found_s": self._time(obj.confirmed_frame),
                "removed_s": self._time(obj.removed_frame),
            } for obj in monitor.objects if obj.owned and obj.object_id not in reported],
            "events": self.event_rows(),
            "ignored": [{
                "object": obj.object_id, "box": [round(v / self.scale) for v in obj.box],
                "from_s": self._time(obj.confirmed_frame), "to_s": self._time(obj.removed_frame),
            } for obj in monitor.objects if not obj.owned],
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        extras = {
            "events": write_rows(output_dir / f"{stem}_events.csv", self.event_rows(),
                                 EVENT_COLUMNS),
            "timeline": write_table(output_dir / f"{stem}_timeline.csv", self.timeline),
        }
        for old in output_dir.glob(f"{stem}_alarm_*.png"):
            old.unlink()
        for object_id, _index, image in self.snapshots:
            path = output_dir / f"{stem}_alarm_{object_id}.png"
            cv2.imwrite(str(path), image)
            extras[f"alarm {object_id}"] = path
        return extras
