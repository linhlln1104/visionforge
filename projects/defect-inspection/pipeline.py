"""Defect inspection: find each part on the belt, inspect it once as it crosses the inspection
line, reject it when it looks unlike every good part taught.

Parts are found by colour (whatever differs from the belt inside the belt zone), tracked with
``core.tracking`` and counted once at the line with ``core.counting.LineCounter``. At the
crossing the part is cut out at the taught size, centred on it, and scored by the
:class:`inspector.Inspector` (PatchCore). Decisions are in ``logic.py``; this file holds the
config schema and draws the video.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import supervision as sv
from inspector import Inspector, TeachSettings, list_images, read_images
from logic import (
    InspectionBook,
    centred_crop,
    crop_corner,
    estimate_belt_bgr,
    find_blobs,
    heat_overlay,
    leaving_box,
    size_ok,
    whole_box,
)
from pydantic import Field

from core.annotate import BLACK, WHITE, draw_line, draw_panel, draw_polygon, draw_tag
from core.config import ConfigPath, LineConfig, PolygonConfig, ProjectConfig, StrictModel
from core.counting import LineCounter
from core.events import Event, EventSource
from core.runner import write_table
from core.tracking import Tracker
from core.video import VideoInfo

GREY = (190, 190, 190)
GREEN = (80, 200, 80)
RED = (60, 60, 230)
AMBER = (0, 190, 255)
LEAVING_AREA = 0.01         # an inspected part is drawn until this share of it is left in sight
MAX_KEPT_IMAGES = 2000      # small heat images kept in memory for the app's gallery


class TeachConfig(StrictModel):
    """Where the good parts come from and how they are cut."""

    folder: ConfigPath
    """Images of good parts only (jpg/png), each one part, cut like the crops of the video."""
    calibration_folds: int = Field(5, ge=2)
    """The images are dealt into this many groups; each group is scored by a bank taught on
    the others, and the highest of those scores sets the threshold."""
    part_size: tuple[int, int] | None = None
    """``[width, height]`` of one part in the video, in pixels; null = the teach images' size."""
    trim_px: int = Field(6, ge=0)
    """Pixels shaved off every side of every crop and teach image (keeps the belt out)."""
    cache_dir: ConfigPath | None = None
    """Folder for taught memory banks (reused while images and settings are unchanged)."""


class PatchCoreConfig(StrictModel):
    input_size: tuple[int, int] = (512, 464)
    """``[width, height]`` each crop is scaled to before the network."""
    coreset_ratio: float = Field(0.01, gt=0, le=1)
    seed: int = 0
    mask_min_gray: int = Field(120, ge=0, le=255)
    """Product mask: the bright objects (filled) count, not the background (0 = every patch)."""
    mask_grow_px: int = Field(0, ge=0)
    """Widen the product mask by this many pixels (at ``input_size``) on every side."""
    mask_min_blob: float = Field(0.005, ge=0, lt=1)
    """Bright blobs smaller than this share of the crop are not product (lint, specks)."""
    heat_blur: float = Field(4.0, ge=0)


class ThresholdConfig(StrictModel):
    margin: float = Field(1.0, gt=0)
    """Threshold = highest score of the held-out good parts x margin."""
    value: float | None = Field(None, gt=0)
    """A fixed threshold instead (the margin is then ignored)."""


class BeltConfig(StrictModel):
    zone: PolygonConfig
    """Where parts are looked for: the belt, without the machine around it."""
    color_bgr: tuple[int, int, int] | Literal["auto"] = "auto"
    """The belt's colour; ``auto`` = the most common colour of the zone on the first frame."""
    tolerance: float = Field(40, gt=0)
    """A pixel is part of a part when its B+G+R difference from the belt is above this."""
    min_area: float = Field(0.5, gt=0, le=1)
    """Blobs smaller than this fraction of a part are ignored (half a part entering, dirt)."""
    size_tolerance: float = Field(0.15, gt=0)
    """A part whose outline differs from the taught size by more than this is rejected."""


class DefectInspectionConfig(ProjectConfig):
    teach: TeachConfig
    patchcore: PatchCoreConfig = Field(default_factory=PatchCoreConfig)
    threshold: ThresholdConfig = Field(default_factory=ThresholdConfig)
    belt: BeltConfig
    line: LineConfig
    """The inspection line: each part is inspected once, when its centre crosses it."""
    heat_floor: float = Field(0.6, ge=0, lt=1)
    """Heat map drawn from this fraction of the threshold upwards (below: invisible)."""
    heat_opacity: float = Field(0.6, ge=0, le=1)


def teach_settings(config: DefectInspectionConfig) -> TeachSettings:
    pc, teach = config.patchcore, config.teach
    return TeachSettings(backbone=config.model.weights, input_size=tuple(pc.input_size),
                         coreset_ratio=pc.coreset_ratio, seed=pc.seed,
                         mask_gray=pc.mask_min_gray, mask_grow=pc.mask_grow_px,
                         mask_min_blob=pc.mask_min_blob, blur_sigma=pc.heat_blur,
                         folds=teach.calibration_folds,
                         trim=teach.trim_px,
                         part_size=None if teach.part_size is None else tuple(teach.part_size))


def build_inspector(config: DefectInspectionConfig,
                    good: list[tuple[str, np.ndarray]] | None = None) -> Inspector:
    """Teach (or load the cached bank) from ``good`` or the config's folder."""
    if good is None:
        paths = list_images(config.teach.folder)
        if not paths:
            raise FileNotFoundError(f"no good images in {config.teach.folder}")
        good = read_images(paths)
    return Inspector.teach(good, teach_settings(config), device=config.model.device,
                           cache_dir=config.teach.cache_dir)


class DefectInspectionPipeline(EventSource):
    """Implements ``core.runner.FramePipeline``; emits ``core.events`` (see README, Events)."""

    def __init__(self, config: DefectInspectionConfig, inspector: Inspector | None = None) -> None:
        self.config = config
        self.inspector = inspector or build_inspector(config)
        self.inspector.set_threshold(config.threshold.margin, config.threshold.value)

    @property
    def threshold(self) -> float:
        return self.inspector.threshold

    # -- the run --------------------------------------------------------------------------

    def start(self, info: VideoInfo) -> None:
        width, height = info.resolution_wh
        config = self.config
        self.fps = info.fps
        self.zone = config.belt.zone.to_pixels(width, height)
        self.zone_mask = np.zeros((height, width), np.uint8)
        cv2.fillPoly(self.zone_mask, [self.zone.astype(np.int32)], 1)
        x, y, w, h = cv2.boundingRect(self.zone_mask)
        self.view = (x, y, x + w, y + h)         # outside it parts are not seen
        start, end = config.line.to_pixels(width, height)
        self.line = (start, end)
        self.counter = LineCounter(start, end, anchor=config.line.anchor,
                                   min_frames=config.line.min_frames)
        self.tracker = Tracker(info.fps, config.tracker)
        colour = config.belt.color_bgr
        self.belt_bgr: tuple[int, int, int] | None = None if colour == "auto" else tuple(colour)
        part_w, part_h = self.inspector.part_size
        self.min_area = int(config.belt.min_area * part_w * part_h)
        self.leaving_area = min(self.min_area, int(LEAVING_AREA * part_w * part_h))
        self.book = InspectionBook()
        self.by_track: dict[int, tuple] = {}     # track id -> (inspection, heat level, peak)
        self.last_boxes: dict[int, tuple] = {}   # inspected parts in sight: track id -> box
        self.thumbs: dict[int, np.ndarray] = {}  # part -> small heat overlay (for the app)
        self.images_dropped = 0
        self.last_index = 0
        self.frames_without_part = 0

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        self.last_index = index
        if self.belt_bgr is None:
            self.belt_bgr = estimate_belt_bgr(frame, self.zone_mask)
        blobs = find_blobs(frame, self.belt_bgr, self.config.belt.tolerance, self.zone_mask,
                           self.leaving_area)
        boxes = [box for box, area in blobs if area >= self.min_area]
        detections = sv.Detections(
            xyxy=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
            confidence=np.ones(len(boxes), dtype=np.float32),
            class_id=np.zeros(len(boxes), dtype=int))
        tracked = self.tracker.update(detections)
        crossings = self.counter.update(tracked, index) if len(tracked) else []
        crossed = {c.tracker_id for c in crossings}
        for i in range(len(tracked)):
            track_id = int(tracked.tracker_id[i])
            if track_id in crossed:
                self._inspect(frame, tuple(int(v) for v in tracked.xyxy[i]), track_id, index)
        shown = {int(track_id): tuple(int(v) for v in box)
                 for track_id, box in zip(tracked.tracker_id, tracked.xyxy, strict=True)} \
            if len(tracked) else {}
        shown.update(self._leaving(shown, [box for box, _ in blobs]))
        self.last_boxes = {k: box for k, box in shown.items() if k in self.by_track}
        return self._draw(frame, shown)

    def _leaving(self, shown: dict[int, tuple], blobs: list[tuple]) -> dict[int, tuple]:
        """Inspected parts more than half out of the picture: too small to be tracked, but
        still drawn. They are never counted or inspected from here."""
        free = [box for box in blobs if box not in shown.values()]
        found = {}
        for track_id, last in self.last_boxes.items():
            if track_id not in shown and (box := leaving_box(last, free, self.view)):
                found[track_id] = box
                free.remove(box)
        return found

    def _inspect(self, frame: np.ndarray, box: tuple[int, int, int, int], track_id: int,
                 index: int) -> None:
        inspector = self.inspector
        crop, (x0, y0) = centred_crop(frame, box, inspector.part_size, inspector.trim)
        result = inspector.score(crop)
        fits = size_ok(box, inspector.part_size, self.config.belt.size_tolerance)
        peak = (x0 + result.peak[0], y0 + result.peak[1])
        record = self.book.add(index, index / self.fps, track_id, result.score, self.threshold,
                               peak, box, fits)
        floor = self.config.heat_floor
        low = floor * self.threshold
        level = np.clip((result.heat - low) / max(1e-6, self.threshold - low), 0, 1)
        self.by_track[track_id] = (record, _HeatLayer(level, self.config.heat_opacity),
                                   result.peak)
        overlay = heat_overlay(crop, result.heat, self.threshold, floor, self.config.heat_opacity)
        _mark_peak(overlay, result.peak, record.rejected)
        if len(self.thumbs) < MAX_KEPT_IMAGES:
            self.thumbs[record.part] = cv2.resize(overlay, None, fx=0.5, fy=0.5,
                                                  interpolation=cv2.INTER_AREA)
        else:
            self.images_dropped += 1
        values = {"part": record.part, "score": round(record.score, 4),
                  "threshold": round(self.threshold, 4),
                  "ratio": round(record.score / self.threshold, 3),
                  "peak_x": peak[0], "peak_y": peak[1],
                  "box_w": box[2] - box[0], "box_h": box[3] - box[1]}
        if record.rejected:
            why = " and ".join({"score": f"score {record.score:.2f} > {self.threshold:.2f}",
                                "size": "wrong size"}[r] for r in record.reasons)
            heat = None
            if self.events.enabled:      # the heat map goes with the event as an extra image
                clean = crop.copy()
                _mark_peak(clean, result.peak, True)
                heat = _caption(np.hstack([clean, overlay]),
                                f"part {record.part}  {why}  (left: as seen, right: heat map)")
            self.events.emit(Event(
                "part_rejected", index, "warning", track_id=track_id, zone="inspection line",
                box=box, values={**values, "reasons": record.reasons},
                message=f"part {record.part} rejected: {why}",
                extras={} if heat is None else {"heat_map": heat}))
        else:
            self.events.emit(Event(
                "part_passed", index, "info", track_id=track_id, zone="inspection line",
                box=box, values=values, evidence=False,
                message=f"part {record.part} passed: score {record.score:.2f}"))

    # -- drawing --------------------------------------------------------------------------

    def _draw(self, frame: np.ndarray, shown: dict[int, tuple]) -> np.ndarray:
        """The annotated frame; ``shown``: track id -> box of every part to draw."""
        scene = frame.copy()
        draw_polygon(scene, self.zone, color=GREY, fill_opacity=0)
        draw_line(scene, *self.line, color=AMBER, show_direction=False)
        for track_id, box in shown.items():
            x0, y0, x1, y1 = box
            middle = (x0 + x1) // 2
            entry = self.by_track.get(track_id)
            if entry is None:
                colour, label = GREY, "waiting"
            else:
                record, layer, peak = entry
                # at the edge of the picture the box is cut off: its centre is not the part's
                whole = whole_box(box, record.box, self.view)
                hx, hy = crop_corner(whole, self.inspector.part_size, self.inspector.trim)
                middle = (whole[0] + whole[2]) // 2
                layer.blend(scene, hx, hy)
                colour = RED if record.rejected else GREEN
                label = f"#{record.part} {'REJECT' if record.rejected else 'pass'} " \
                        f"{record.score:.2f}"
                if record.rejected:
                    _peak_ring(scene, (hx + peak[0], hy + peak[1]))
            cv2.rectangle(scene, (x0, y0), (x1, y1), BLACK, 6, cv2.LINE_AA)
            cv2.rectangle(scene, (x0, y0), (x1, y1), colour, 3, cv2.LINE_AA)
            if 0 <= middle < scene.shape[1]:     # the label leaves with the part's middle
                draw_tag(scene, label, (middle, y1 - 24), color=colour)
        counts = self.book.counts()
        yield_text = "-" if counts["yield_pct"] is None else f"{counts['yield_pct']:.1f} %"
        draw_panel(scene, [["inspected", counts["inspected"]], ["passed", counts["passed"]],
                           ["rejected", counts["rejected"]], ["yield", yield_text],
                           ["threshold", f"{self.threshold:.2f}"]],
                   title="Inspection", anchor="top-left")
        return scene

    # -- results --------------------------------------------------------------------------

    def summary(self) -> dict:
        counts = self.book.counts()
        return {
            **counts,
            "threshold": round(self.threshold, 4),
            "teach": self.inspector.info,
            "belt_bgr": None if self.belt_bgr is None else list(self.belt_bgr),
            "rejects": [{"part": p.part, "time_s": round(p.time_s, 2),
                         "score": round(p.score, 3), "reasons": p.reasons}
                        for p in self.book.parts if p.rejected],
            "parts": self.book.rows(),
            "images_not_kept": self.images_dropped,
        }

    def table(self) -> list[dict]:
        counts = self.book.counts()
        total = counts["inspected"]

        def share(n: int) -> str:
            return f"{100 * n / total:.1f} %" if total else "-"

        return [{"result": "passed", "parts": counts["passed"], "share": share(counts["passed"])},
                {"result": "rejected", "parts": counts["rejected"],
                 "share": share(counts["rejected"])},
                {"result": "TOTAL", "parts": total, "share": share(total)}]

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        parts = write_table(output_dir / f"{stem}_parts.csv", self.book.rows())
        counts = self.book.counts()
        self.events.emit(Event(
            "yield_report", self.last_index, "info", evidence=False,
            values={**counts, "threshold": round(self.threshold, 4)},
            message=f"{counts['inspected']} parts inspected, {counts['rejected']} rejected, "
                    f"yield {counts['yield_pct']} %"))
        return {"parts": parts}

    def relabel(self, threshold: float) -> tuple[dict, list[dict]]:
        """Counts and per-part rows at another threshold, from the stored scores."""
        return self.book.counts(threshold), self.book.rows(threshold)


class _HeatLayer:
    """A part's heat map ready to blend: colours and per-pixel weights, computed once."""

    def __init__(self, level: np.ndarray, opacity: float) -> None:
        self.visible = bool(level.max() > 0)
        self.colours = cv2.applyColorMap((level * 255).astype(np.uint8), cv2.COLORMAP_JET)
        self.alpha = (level * opacity).astype(np.float32)
        self.keep = (1 - self.alpha).astype(np.float32)

    def blend(self, scene: np.ndarray, x0: int, y0: int) -> None:
        """Blend into ``scene`` in place with the layer's top-left corner at ``x0, y0``."""
        if not self.visible:
            return
        height, width = self.alpha.shape
        fx0, fy0 = max(0, x0), max(0, y0)
        fx1, fy1 = min(scene.shape[1], x0 + width), min(scene.shape[0], y0 + height)
        if fx1 <= fx0 or fy1 <= fy0:
            return
        window = (slice(fy0 - y0, fy1 - y0), slice(fx0 - x0, fx1 - x0))
        region = scene[fy0:fy1, fx0:fx1]
        scene[fy0:fy1, fx0:fx1] = cv2.blendLinear(
            np.ascontiguousarray(region), np.ascontiguousarray(self.colours[window]),
            np.ascontiguousarray(self.keep[window]), np.ascontiguousarray(self.alpha[window]))


def _peak_ring(image: np.ndarray, point: tuple[int, int]) -> None:
    cv2.circle(image, point, 34, BLACK, 6, cv2.LINE_AA)
    cv2.circle(image, point, 34, WHITE, 3, cv2.LINE_AA)


def _mark_peak(image: np.ndarray, point: tuple[int, int], rejected: bool) -> None:
    if rejected:
        _peak_ring(image, point)


def _caption(image: np.ndarray, text: str) -> np.ndarray:
    """``image`` with a black caption band added above it (nothing of the image is hidden)."""
    band = np.zeros((44, image.shape[1], 3), np.uint8)
    cv2.putText(band, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, WHITE, 2, cv2.LINE_AA)
    return np.vstack([band, image])
