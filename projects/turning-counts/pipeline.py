"""Turning counts: segment vehicles -> track -> which arm of the junction each one came in by
and which arm it left by -> origin-destination matrix.

Everything heavy lives in ``core``; the shared rules live in ``core.turning``. This file wires the
blocks together and decides what the outputs look like.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from logbook_page import Views, write_page
from pydantic import Field, field_validator

from core.annotate import BLACK, PanelAnchor, SceneAnnotator, draw_panel, draw_polygons, draw_tag
from core.config import PolygonConfig, ProjectConfig
from core.logbook import LogbookPage
from core.models import Segmenter, build_segmenter
from core.runner import write_table
from core.tracking import Tracker
from core.turning import (
    INCOMPLETE_REASONS,
    REASON_TEXT,
    Gates,
    Movement,
    TurningConfig,
    Vehicle,
    arm_totals,
    incomplete_counts,
    od_matrix,
    od_rows,
    unique_gate_names,
    vehicle_rows,
)
from core.turning import (
    gates_to_yaml as gates_to_yaml,
)
from core.turning import (
    parse_gates as parse_gates,
)
from core.video import VideoInfo

DEFAULT_PALETTE = ["#9e9e9e", "#2e86de", "#20bf6b", "#eb3b5a", "#f7b731", "#8854d0",
                   "#fa8231", "#0fb9b1"]
"""Index 0: origin not known yet; then one colour per gate, in config order."""
VEHICLE_COLUMNS = ("vehicle", "tracker_ids", "class", "origin", "entry_time_s", "destination",
                   "exit_time_s", "seconds_inside", "status", "first_seen_s", "last_seen_s")
ANCHORS = {position.value.lower(): position for position in sv.Position}


class TurningCountsConfig(ProjectConfig):
    """``config.yaml`` schema: the shared project fields plus the gates."""

    gates: list[PolygonConfig] = Field(min_length=2)
    turning: TurningConfig = Field(default_factory=TurningConfig)
    trace_seconds: float = Field(1.5, ge=0.0)
    """Length of the trail drawn behind each vehicle (0 = none)."""
    panel: PanelAnchor = "top-left"
    page: LogbookPage | None = None
    """Also write the junction log, ``<stem>_logbook.html`` (``logbook_page.py``)."""

    @field_validator("gates")
    @classmethod
    def _unique_names(cls, gates: list[PolygonConfig]) -> list[PolygonConfig]:
        return unique_gate_names(gates)


def gate_colours(count: int, palette: Sequence[str] | None = None) -> list[tuple[int, int, int]]:
    """BGR colour of each gate: palette entries 1, 2, ... (entry 0 is "origin unknown")."""
    palette = list(palette or DEFAULT_PALETTE)
    return [sv.Color.from_hex(palette[(g + 1) % len(palette)]).as_bgr() for g in range(count)]


def draw_gates(frame: np.ndarray, polygons: Sequence[np.ndarray], names: Sequence[str],
               palette: Sequence[str] | None = None,
               texts: Sequence[str] | None = None) -> np.ndarray:
    """Every gate as a lightly filled polygon with a tag (its name, or ``texts``) at its
    centre. Returns the drawn frame (``frame`` itself is not changed)."""
    colours = gate_colours(len(polygons), palette)
    scene = draw_polygons(frame.copy(), polygons, colors=colours, fill_opacity=0.18)
    for polygon, text, colour in zip(polygons, texts or names, colours, strict=True):
        centre = np.asarray(polygon).reshape(-1, 2).mean(axis=0)
        draw_tag(scene, text, (round(centre[0]), round(centre[1])), color=colour)
    return scene


class TurningCountsPipeline:
    """Implements ``core.runner.FramePipeline``."""

    def __init__(self, config: TurningCountsConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        self.class_names = self.segmenter.class_names
        self.palette = list(config.annotation.palette or DEFAULT_PALETTE)
        self.names = [gate.name for gate in config.gates]

    def start(self, info: VideoInfo) -> None:
        self.info = info
        self.fps = info.fps
        self.polygons = [gate.to_pixels(info.width, info.height) for gate in self.config.gates]
        turning = self.config.turning
        self.counter = turning.build_counter(Gates(self.names, self.polygons), info)
        self.tracker = Tracker(info.fps, self.config.tracker)
        annotation = self.config.annotation.model_copy(update={"palette": self.palette})
        self.annotator = SceneAnnotator.from_config(info.resolution_wh, annotation)
        self.colours = [sv.Color.from_hex(self.palette[i % len(self.palette)]).as_bgr()
                        for i in range(len(self.palette))]
        self.thickness = max(2, round(min(info.width, info.height) / 300))
        self.last_index = -1
        self.views = Views(patience=max(round(info.fps), self.counter.link_frames))

    # ------------------------------------------------------------------ per frame

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        tracked = self.tracker.update(self.segmenter.predict(frame))
        self.last_index = index
        ids = [int(t) for t in tracked.tracker_id] if len(tracked) else []
        if ids:
            anchors = tracked.get_anchors_coordinates(ANCHORS[self.config.turning.anchor])
            vehicles = self.counter.update(index, ids, tracked.class_id, anchors)
            if self.config.page is not None:
                self.views.add(index, frame, vehicles, ids, tracked.xyxy)
        else:
            vehicles = []
            self.counter.update(index, [], [], np.zeros((0, 2)))

        # Gates first, so masks and labels are drawn on top of them and stay readable.
        scene = draw_polygons(frame.copy(), self.polygons, colors=self._gate_colours(),
                              fill_opacity=0.18)
        movements = [self.counter.movement(vehicle) for vehicle in vehicles]
        colour_index = np.array([self._colour_index(m) for m in movements], dtype=int)
        self._draw_traces(scene, vehicles, colour_index)
        if ids:
            labels = [self._label(v, m) for v, m in zip(vehicles, movements, strict=True)]
            scene = self.annotator.draw(scene, tracked, labels, color_index=colour_index)
        self._draw_gate_tags(scene)
        self._draw_panel(scene, index)
        return scene

    def _gate_colours(self) -> list[tuple[int, int, int]]:
        return gate_colours(len(self.names), self.palette)

    def _colour_index(self, movement: Movement) -> int:
        """Palette index: the origin gate's colour once known, grey before."""
        return 0 if movement.origin is None else (movement.origin + 1) % len(self.palette)

    def _label(self, vehicle: Vehicle, movement: Movement) -> str:
        text = f"#{vehicle.vehicle_id} {self.class_names.get(vehicle.class_id, '?')}"
        if movement.origin is not None:
            text += f" {self.names[movement.origin]}>"
            if movement.complete:
                text += self.names[movement.destination]
        return text

    def _draw_traces(self, scene: np.ndarray, vehicles: list[Vehicle],
                     colour_index: np.ndarray) -> None:
        """The last ``trace_seconds`` of each visible vehicle's anchor (linked ids included)."""
        if self.config.trace_seconds <= 0:
            return
        horizon = self.last_index - self.config.trace_seconds * self.fps
        for vehicle, colour in zip(vehicles, colour_index, strict=True):
            points = np.array([[s.x, s.y] for s in vehicle.samples if s.frame >= horizon])
            if len(points) < 2:
                continue
            polyline = np.rint(points).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(scene, [polyline], False, BLACK, self.thickness + 2, cv2.LINE_AA)
            cv2.polylines(scene, [polyline], False, self.colours[int(colour)], self.thickness,
                          cv2.LINE_AA)

    def _draw_gate_tags(self, scene: np.ndarray) -> None:
        """Name and live in/out counts of each gate, at the polygon's centre."""
        totals = arm_totals(self._matrix())
        for name, polygon, colour, total in zip(self.names, self.polygons, self._gate_colours(),
                                                totals, strict=True):
            centre = polygon.reshape(-1, 2).mean(axis=0)
            draw_tag(scene, f"{name}  in {total['in']}  out {total['out']}",
                     (round(centre[0]), round(centre[1])), color=colour)

    def _matrix(self, final: bool = False) -> np.ndarray:
        return od_matrix([m for _, m in self._results(final)], len(self.names))

    def _results(self, final: bool = False) -> list[tuple[Vehicle, Movement]]:
        if final:
            return self.counter.results(self.last_index, round(self.config.turning.end_seconds
                                                               * self.fps))
        return self.counter.results()

    def _draw_panel(self, scene: np.ndarray, index: int) -> None:
        """The live origin-destination matrix: rows = from, columns = to."""
        matrix = self._matrix()
        rows = [[f"from {name}", *(int(n) if n else "." for n in matrix[g]), int(matrix[g].sum())]
                for g, name in enumerate(self.names)]
        rows.append(["all", *(int(n) for n in matrix.sum(axis=0)), int(matrix.sum())])
        draw_panel(scene, rows, title=f"Turning movements   t = {index / self.fps:.1f} s",
                   header=["", *(f"to {name}" for name in self.names), "all"],
                   anchor=self.config.panel)

    # ------------------------------------------------------------------ results

    def table(self) -> list[dict]:
        """One row per origin-destination pair."""
        return od_rows(self._matrix(final=True), self.names)

    def _class_name(self, class_id: int) -> str:
        return self.class_names.get(int(class_id), str(class_id))

    def vehicle_rows(self) -> list[dict]:
        return vehicle_rows(self.counter, self.last_index,
                            round(self.config.turning.end_seconds * self.fps), self.class_names)

    def summary(self) -> dict:
        results = self._results(final=True)
        movements = [m for _, m in results]
        matrix = od_matrix(movements, len(self.names))
        totals = arm_totals(matrix)
        incomplete = incomplete_counts(movements)
        by_class: dict[str, dict[str, int]] = {}
        for vehicle, movement in results:
            if movement.complete:
                key = f"{self.names[movement.origin]} -> {self.names[movement.destination]}"
                counts = by_class.setdefault(key, {})
                name = self._class_name(vehicle.class_id)
                counts[name] = counts.get(name, 0) + 1
        turning = self.config.turning
        return {
            "model": {
                "backend": self.config.model.backend,
                "weights": self.config.model.weights,
                "confidence": self.config.model.confidence,
                "imgsz": self.config.model.imgsz,
                "device": self.segmenter.device,
            },
            "gates": [{"name": name, "points_px": polygon.tolist()}
                      for name, polygon in zip(self.names, self.polygons, strict=True)],
            "settings": turning.model_dump(),
            "vehicles_reported": len(results),
            "completed_movements": int(matrix.sum()),
            "u_turns": int(np.trace(matrix)),
            "matrix": {
                "rows_are": "origin",
                "columns_are": "destination",
                "gates": self.names,
                "counts": matrix.tolist(),
                "by_origin": {origin: {destination: int(matrix[o, d])
                                       for d, destination in enumerate(self.names)}
                              for o, origin in enumerate(self.names)},
            },
            "arms": {name: total for name, total in zip(self.names, totals, strict=True)},
            "per_movement_class": by_class,
            "incomplete": {
                "total": sum(incomplete.values()),
                **incomplete,
                "reasons": {reason: REASON_TEXT[reason] for reason in INCOMPLETE_REASONS},
            },
            "linked_fragments": len(self.counter.links),
            "vehicles": self.vehicle_rows(),
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """Per-vehicle table and the junction log next to the standard outputs."""
        path = output_dir / f"{stem}_vehicles.csv"
        rows = self.vehicle_rows()
        if rows:
            write_table(path, rows)
        else:  # header only, so the file still documents its columns
            path.write_text(",".join(VEHICLE_COLUMNS) + "\n", encoding="utf-8")
        files = {"vehicles": path}
        if self.config.page is not None:
            files["logbook"] = write_page(
                output_dir / f"{stem}_logbook.html", self.config.page, self.counter,
                self._results(final=True), self.views, output_dir / f"{stem}_annotated.mp4",
                self.last_index + 1, self.class_names)
        return files
