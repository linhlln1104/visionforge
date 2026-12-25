"""Parking occupancy: find vehicles -> measure how much of each slot they cover -> smooth.

No tracking: a slot's state depends only on how much of it is covered, frame after frame, so
vehicle identities add nothing. The decision logic lives in ``logic.py``; this file wires it
to the model, the drawing and the outputs. With ``camera.follow`` the slots, drawn on the first
frame, are carried along when the picture moves (``motion.py``), for a hovering drone. With a
``history`` section the stay of every vehicle is recorded too (``history.py``).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import backend  # noqa: F401  (registers the "yolo-obb" backend with core.models)
import cv2
import numpy as np
import supervision as sv
import yaml
from history import HistoryConfig, HistoryRecorder
from logic import (
    CORNERS,
    OccupancyMonitor,
    SlotRegion,
    anchor_matrix,
    coverage_matrix,
    moved_regions,
    slot_scores,
)
from motion import CameraMotion
from pydantic import Field, TypeAdapter, model_validator

from core.annotate import (
    BLACK,
    FONT,
    GREEN,
    RED,
    WHITE,
    YELLOW,
    draw_panel,
    draw_polygon,
    draw_polygons,
    text_scale,
)
from core.config import AnchorName, PolygonConfig, ProjectConfig, StrictModel
from core.models import Segmenter, build_segmenter
from core.video import VideoInfo


class OccupancySettings(StrictModel):
    """When does a slot count as occupied (see ``logic.OccupancyMonitor``)."""

    occupied_coverage: float = Field(0.2, ge=0.0, le=1.0)
    """A free slot turns occupied when vehicles cover at least this share of it..."""
    free_coverage: float = Field(0.1, ge=0.0, le=1.0)
    """...and an occupied slot turns free when the covered share drops below this."""
    occupy_seconds: float = Field(2.0, ge=0.0)
    """Evidence needed (net seconds of "occupied" frames) before a free slot flips."""
    release_seconds: float = Field(1.0, ge=0.0)
    """Evidence needed (net seconds of "free" frames) before an occupied slot flips."""
    anchor: AnchorName | None = "bottom_center"
    """Box point that must lie in a slot for the vehicle to occupy it; null = no such rule."""
    anchor_tolerance: float = Field(0.02, ge=0.0)
    """How far (fraction of the frame height) the anchor may be outside the outline."""
    exclusive: bool = True
    """Each vehicle only counts for the slot it covers most (no double occupancy)."""
    timeline_seconds: float = Field(1.0, gt=0.0)
    """Interval of the free-count time series in the JSON summary."""

    @model_validator(mode="after")
    def _validate(self) -> OccupancySettings:
        if self.free_coverage > self.occupied_coverage:
            raise ValueError("occupancy.free_coverage must not exceed occupied_coverage")
        return self


class CameraSettings(StrictModel):
    """Does the camera stay put (see ``motion.CameraMotion``)."""

    follow: bool = False
    """The camera drifts a little (a hovering drone): move the slots with the picture."""
    scale: float = Field(0.5, gt=0.0, le=1.0)
    """Frames are resized by this factor to measure the motion."""
    max_corners: int = Field(800, ge=40)
    """Landmarks followed from the first frame on."""
    min_inliers: int = Field(40, ge=4)
    """With fewer landmarks in agreement, the previous frame's motion is kept."""
    min_visible: float = Field(0.6, gt=0.0, le=1.0)
    """A slot with less than this share of its area in the picture keeps its last state."""


class SlotDrawing(StrictModel):
    """How the slots are drawn."""

    names: Literal["all", "free", "none"] = "all"
    """Which slots show their name; with hundreds of slots only the free ones stay readable."""
    fill_opacity: float = Field(0.2, ge=0.0, le=1.0)
    line_px: int | None = Field(None, ge=1)
    """Outline thickness; null = from the frame size."""


class ParkingOccupancyConfig(ProjectConfig):
    """``config.yaml`` schema: the shared project fields plus the slots and thresholds."""

    slots: list[PolygonConfig] = Field(min_length=1)
    occupancy: OccupancySettings = Field(default_factory=OccupancySettings)
    camera: CameraSettings = Field(default_factory=CameraSettings)
    slot_drawing: SlotDrawing = Field(default_factory=SlotDrawing)
    history: HistoryConfig | None = None
    """Also keep who stood where, and write the parking manager page (``history.py``)."""

    @model_validator(mode="after")
    def _unique_names(self) -> ParkingOccupancyConfig:
        names = [slot.name for slot in self.slots]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"slot names must be unique, repeated: {duplicates}")
        if self.history is not None and self.camera.follow:
            raise ValueError("history needs a camera that stays put: set camera.follow to false")
        return self


_SLOT_LIST = TypeAdapter(list[PolygonConfig])


def parse_slots(text: str) -> list[PolygonConfig]:
    """Parse slots written as YAML or JSON (JSON is valid YAML).

    Accepts either a list of slots or a mapping with a ``slots`` key, so a slot file and
    a full ``config.yaml`` both work. Each slot is ``{name, points, units}``.
    """
    data = yaml.safe_load(text)
    if isinstance(data, dict):
        data = data.get("slots")
    if not isinstance(data, list) or not data:
        raise ValueError("expected a non-empty list of slots, or a mapping with a 'slots' list")
    slots = _SLOT_LIST.validate_python(data)
    names = [slot.name for slot in slots]
    if len(set(names)) != len(names):
        raise ValueError("slot names must be unique")
    return slots


def slots_to_yaml(slots: Sequence[PolygonConfig]) -> str:
    """Compact YAML for a slot list: one flow-style line per slot, easy to edit by hand.

    Names are quoted (JSON strings are valid YAML), so ``#``, ``:`` or a name like ``1`` survive,
    and points are written exactly (``repr`` of the float): :func:`parse_slots` gives the same
    slots back.
    """
    lines = []
    for slot in slots:
        points = ", ".join(json.dumps([float(x), float(y)]) for x, y in slot.points)
        units = "" if slot.units == "relative" else f", units: {slot.units}"
        name = json.dumps(slot.name, ensure_ascii=False)
        lines.append(f"- {{name: {name}, points: [{points}]{units}}}")
    return "\n".join(lines) + "\n"


def load_slots_file(path: str | Path) -> list[PolygonConfig]:
    return parse_slots(Path(path).read_text(encoding="utf-8"))


def slot_regions(
    slots: Sequence[PolygonConfig], resolution_wh: tuple[int, int]
) -> list[SlotRegion]:
    width, height = resolution_wh
    return [SlotRegion.from_polygon(slot.name, slot.to_pixels(width, height), resolution_wh)
            for slot in slots]


MASK_COLOR = sv.Color(r=70, g=160, b=255)
"""Vehicle masks: one neutral blue, so they never read as a slot state (green/red)."""


def draw_slots(
    frame: np.ndarray,
    polygons: Sequence[np.ndarray],
    names: Sequence[str],
    occupied: Sequence[bool] | None = None,
    fill_opacity: float = 0.2,
    line_px: int | None = None,
    show_names: Literal["all", "free", "none"] = "all",
    name_width: float = 1.0,
) -> np.ndarray:
    """Outline every slot with its name, in place: green free, red occupied, yellow unknown.

    ``name_width`` is the share of a slot's width its name may take; a longer name is shrunk.
    Free slots are drawn last, so their outline stays whole between occupied neighbours.
    """
    states = [None] * len(polygons) if occupied is None else [bool(state) for state in occupied]
    slots = sorted(zip(polygons, names, states, strict=True), key=lambda slot: slot[2] is False)
    # One blend for all fills (cheaper than one per slot), then outlines and name tags.
    overlay = frame.copy()
    for polygon, _, state in slots:
        cv2.fillPoly(overlay, [np.asarray(polygon, dtype=np.int32).reshape(-1, 1, 2)],
                     STATE_COLORS[state])
    cv2.addWeighted(overlay, fill_opacity, frame, 1 - fill_opacity, 0, dst=frame)
    for polygon, name, state in slots:
        color = STATE_COLORS[state]
        if line_px is None:
            draw_polygon(frame, polygon, color=color, fill_opacity=0)
        else:
            cv2.polylines(frame, [np.asarray(polygon, dtype=np.int32).reshape(-1, 1, 2)], True,
                          color, line_px, cv2.LINE_AA)
        if show_names == "all" or (show_names == "free" and state is False):
            _name_tag(frame, name, np.asarray(polygon).reshape(-1, 2), color, name_width)
    return frame


STATE_COLORS = {None: YELLOW, True: RED, False: GREEN}


def _name_tag(
    frame: np.ndarray, text: str, polygon: np.ndarray, color: tuple[int, int, int],
    share: float = 1.0,
) -> None:
    """The name on a small box of the slot's colour, centred on the slot and no wider than
    ``share`` of it."""
    centre = polygon.mean(axis=0)
    blue, green, red = color
    ink = BLACK if 0.114 * blue + 0.587 * green + 0.299 * red > 160 else WHITE  # yellow: black
    scale = text_scale(frame)
    thickness = max(1, round(scale * 2))
    (width, height), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    room = share * float(np.ptp(polygon[:, 0]))
    if width > room > 0:  # a small slot: shrink the text, down to what can still be read
        scale = max(0.35, scale * room / width)
        thickness = max(1, round(scale * 2))
        (width, height), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    pad = max(2, round(4 * scale))
    x0, y0 = round(centre[0] - width / 2) - pad, round(centre[1] - height / 2) - pad
    x1, y1 = x0 + width + 2 * pad, y0 + height + baseline + pad
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, -1)
    cv2.rectangle(frame, (x0, y0), (x1, y1), BLACK, 1)
    cv2.putText(frame, text, (x0 + pad, y0 + pad + height), FONT, scale, ink, thickness,
                cv2.LINE_AA)


class ParkingOccupancyPipeline:
    """Implements ``core.runner.FramePipeline``."""

    def __init__(self, config: ParkingOccupancyConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        self.class_names = self.segmenter.class_names

    def start(self, info: VideoInfo) -> None:
        settings = self.config.occupancy
        self.resolution_wh = info.resolution_wh
        self.regions = slot_regions(self.config.slots, info.resolution_wh)
        """The slots in the picture, where they are in the current frame."""
        self.seen = np.ones(len(self.regions), dtype=bool)
        """Which of the configured slots those are."""
        camera = self.config.camera
        self.motion = None
        if camera.follow:
            self.motion = CameraMotion(scale=camera.scale, max_corners=camera.max_corners,
                                       min_inliers=camera.min_inliers)
            self.reference_polygons = [slot.to_pixels(*info.resolution_wh, exact=True)
                                       for slot in self.config.slots]
        self.largest_shift = (0.0, 0.0)
        self.fewest_seen = len(self.regions)
        self.monitor = OccupancyMonitor(
            [slot.name for slot in self.config.slots],
            fps=info.fps,
            occupied_threshold=settings.occupied_coverage,
            free_threshold=settings.free_coverage,
            occupy_frames=round(settings.occupy_seconds * info.fps),
            release_frames=round(settings.release_seconds * info.fps),
            timeline_every=round(settings.timeline_seconds * info.fps),
        )
        self.history = None if self.config.history is None else HistoryRecorder(
            self.config.history, info, [slot.name for slot in self.config.slots],
            [slot.to_pixels(*info.resolution_wh, exact=True) for slot in self.config.slots])
        annotation = self.config.annotation
        self.masks = (sv.MaskAnnotator(color=MASK_COLOR, opacity=annotation.mask_opacity)
                      if annotation.show_masks else None)

    def scores(self, detections: sv.Detections) -> np.ndarray:
        """This frame's raw occupancy score per slot (before smoothing); 0 for a slot that is
        out of the picture."""
        settings = self.config.occupancy
        coverage = coverage_matrix(detections, self.regions)
        eligible = None
        if settings.anchor is not None and len(detections) > 0:
            points = detections.get_anchors_coordinates(sv.Position[settings.anchor.upper()])
            eligible = anchor_matrix(points, self.regions,
                                     settings.anchor_tolerance * self.resolution_wh[1])
        scores = np.zeros(len(self.seen))
        scores[self.seen] = slot_scores(coverage, eligible, exclusive=settings.exclusive)
        return scores

    def follow_camera(self, frame: np.ndarray) -> None:
        """Move the slots to where they are in this frame."""
        to_frame = self.motion.update(frame)
        self.regions, self.seen = moved_regions(
            self.monitor.names, self.reference_polygons, to_frame, self.resolution_wh,
            self.config.camera.min_visible)
        shift = self.motion.shift_px(*self.resolution_wh)
        self.largest_shift = tuple(map(max, self.largest_shift, shift))
        self.fewest_seen = min(self.fewest_seen, len(self.regions))

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        if self.motion is not None:
            self.follow_camera(frame)
        detections = self.segmenter.predict(frame)
        scores = self.scores(detections)
        if self.history is not None:
            taken = self.history.add(
                frame, index, scores >= self.config.occupancy.occupied_coverage)
            scores = taken.astype(float)
        occupied = self.monitor.update(scores, frame_index=index, seen=self.seen)

        # Vehicles first (faint), then the slot outlines and ids on top so they stay readable.
        scene = frame.copy()
        if self.masks is not None and len(detections) > 0:
            if detections.mask is not None:
                scene = self.masks.annotate(scene, detections)
            elif CORNERS in detections.data:
                draw_polygons(scene, list(np.rint(detections.data[CORNERS])),
                              colors=MASK_COLOR.as_bgr(),
                              fill_opacity=self.config.annotation.mask_opacity)
        style = self.config.slot_drawing
        draw_slots(scene, [region.polygon for region in self.regions],
                   [region.name for region in self.regions], occupied[self.seen],
                   fill_opacity=style.fill_opacity, line_px=style.line_px,
                   show_names=style.names)
        monitor = self.monitor
        draw_panel(
            scene,
            [["free", monitor.free_count], ["occupied", monitor.occupied_count],
             ["total", len(monitor.names)]],
            title="Parking slots",
        )
        return scene

    def table(self) -> list[dict]:
        return self.monitor.table()

    def summary(self) -> dict:
        settings = self.config.occupancy
        camera = {}
        if self.motion is not None:
            centre, edge = self.largest_shift
            camera["camera"] = {
                "largest_shift_px": {"centre": round(centre, 1), "corner": round(edge, 1)},
                "frames_without_estimate": self.motion.failures,
                "fewest_slots_in_picture": self.fewest_seen,
            }
        return {
            "model": {
                "backend": self.config.model.backend,
                "weights": self.config.model.weights,
                "confidence": self.config.model.confidence,
                "device": self.segmenter.device,
            },
            "occupancy_settings": settings.model_dump(),
            **camera,
            **({} if self.history is None else {"history": self.history.summary()}),
            **self.monitor.summary(),
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        return {} if self.history is None else self.history.finish(output_dir, stem)
