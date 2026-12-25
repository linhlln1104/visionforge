"""Drone mosaic: stitch a top-down drone video into one map, and put the vehicles on it.

Per frame (``process``):

1. **Vehicles.** YOLO26-OBB (this folder's ``yolo-obb`` backend, copied from aerial-counting)
   finds rotated boxes; ``core.tracking`` (ByteTrack) gives them ids. The tracks are kept in
   image space (:class:`logic.TrackLog`) until the transforms are known.
2. **Keyframes.** Every ``registration.keyframe_step``-th frame is a keyframe. Keyframes are
   collected in pairs (the SuperPoint network takes two images per run), then matched to the
   previous keyframe and placed on the map with a RANSAC similarity (:mod:`logic`). The same
   keyframes also go through the baseline matcher (SIFT by default), which builds its own
   chain and mosaic for comparison.
3. **Mosaic.** Each keyframe is painted onto a growing canvas; every map pixel shows the
   keyframe whose centre is nearest.
4. **Video.** The output frame (1600x900 for a 720p source) has the growing map on the right
   half, with the camera path, the current footprint and the vehicles found so far; the
   camera view (boxes, ``P``/``M`` labels) top left; the counts and a colour key under it.

At the end (``finish``) the tracks are projected onto the map with transforms interpolated
between keyframes; parked vehicles are merged by map position and moving ones listed apart,
marked approximate. Files: the mosaic PNGs, the comparison with the baseline, the inlier
chart, ``_keyframes.csv`` and ``_objects.csv``, and with a ``page:`` section the street sheet,
``_survey.html`` (:mod:`survey_page`).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal

import backend  # noqa: F401  (registers the "yolo-obb" backend with core.models)
import cv2
import numpy as np
import supervision as sv
from backend import CORNERS
from features import build_extractor
from logic import (
    MapObject,
    MosaicCanvas,
    TrackLog,
    TransformChain,
    build_map_objects,
    fit_similarity,
    frame_corners,
    inlier_stats,
    similarity_params,
    transform_points,
)
from pydantic import Field
from render import (
    FALLBACK_BGR,
    FOOTPRINT_BGR,
    MOVING_BGR,
    PARKED_BGR,
    PATH_BGR,
    WHITE,
    anchored,
    draw_info,
    draw_legend,
    draw_objects,
    draw_path,
    fit_into,
    inlier_chart,
    outlined,
    pad_to_width,
    side_by_side,
    titled,
    video_layout,
)
from survey_page import SurveyRecorder

from core.annotate import FONT
from core.config import ProjectConfig, StrictModel
from core.models import Segmenter, build_segmenter
from core.runner import write_table
from core.survey import SurveyPage
from core.tracking import Tracker
from core.video import VideoInfo

EDGE_MARGIN_PX = 3
MATCHER_NAMES = {"superpoint": "SuperPoint", "sift": "SIFT", "orb": "ORB"}


class RegistrationConfig(StrictModel):
    """How keyframes are matched and placed on the map."""

    matcher: Literal["superpoint", "sift", "orb"] = "superpoint"
    """Keypoints for the mosaic: SuperPoint (Qualcomm AI Hub ONNX, CPU), SIFT or ORB."""
    baseline: Literal["sift", "orb", "none"] = "sift"
    """A second matcher run on the same keyframes for comparison (``none``: skip it)."""
    keyframe_step: int = Field(5, ge=1)
    """Every N-th frame is a keyframe."""
    max_keypoints: int = Field(1000, ge=8)
    """SuperPoint keypoints kept per frame (the Qualcomm app's default, 1000)."""
    opencv_width: int = Field(640, ge=64)
    """SIFT / ORB run on the frame resized to this width (640, as wide as SuperPoint's input)."""
    ransac_px: float = Field(3.0, gt=0)
    """RANSAC inlier threshold, in pixels of the original frame."""
    min_inliers: int = Field(15, ge=4)
    """A keyframe pair with fewer inliers repeats the previous step instead (a fallback)."""


class MosaicConfig(StrictModel):
    scale: float = Field(1.0, gt=0, le=4)
    """Mosaic pixels per pixel of the first keyframe."""
    max_megapixels: float = Field(40.0, gt=0)
    """Keyframes that would grow the mosaic beyond this are left out (a runaway chain)."""


class ObjectsConfig(StrictModel):
    detect: bool = True
    """Detect and map vehicles (``false``: the mosaic only, much faster on a CPU)."""
    min_track_frames: int = Field(8, ge=1)
    """Frames a track needs before it is put on the map."""
    parked_travel: float = Field(0.5, gt=0)
    """A track that stays within this many vehicle lengths of its median map position is
    parked."""
    merge_distance: float = Field(0.6, gt=0)
    """Parked tracks closer than this many vehicle lengths, never seen in the same frame, are
    one vehicle."""


class CropConfig(StrictModel):
    """The part of the frame to use, as one box (the shape ``python -m core.draw`` edits)."""

    units: Literal["relative", "pixel"] = "relative"
    boxes: list[tuple[float, float, float, float]] = Field(min_length=1, max_length=1)
    """``[[x1, y1, x2, y2]]``: left, top, right, bottom."""

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = self.boxes[0]
        if self.units == "relative":
            x1, x2, y1, y2 = x1 * width, x2 * width, y1 * height, y2 * height
        x1, y1 = max(0, round(x1)), max(0, round(y1))
        x2, y2 = min(width, round(x2)), min(height, round(y2))
        if x2 - x1 < 32 or y2 - y1 < 32:
            raise ValueError(f"crop {self.boxes[0]} leaves less than 32x32 pixels")
        return x1, y1, x2, y2


class DroneMosaicConfig(ProjectConfig):
    """``config.yaml`` schema."""

    crop: CropConfig | None = None
    """Use only this part of every frame (``null``: all of it)."""
    registration: RegistrationConfig = Field(default_factory=RegistrationConfig)
    mosaic: MosaicConfig = Field(default_factory=MosaicConfig)
    objects: ObjectsConfig = Field(default_factory=ObjectsConfig)
    page: SurveyPage | None = None
    """Also write the street sheet, ``<stem>_survey.html`` (``survey_page.py``)."""


def _add_time(seconds: dict[str, float], key: str, started: float) -> None:
    seconds[key] = seconds.get(key, 0.0) + time.perf_counter() - started


class Registration:
    """One matcher's keyframe chain and mosaic."""

    def __init__(self, extractor, config: RegistrationConfig, mosaic: MosaicConfig) -> None:
        self.extractor = extractor
        self.config = config
        self.chain = TransformChain(config.min_inliers)
        self.canvas = MosaicCanvas(mosaic.scale, max_megapixels=mosaic.max_megapixels)
        self.previous = None

    @property
    def name(self) -> str:
        return self.extractor.name

    @property
    def label(self) -> str:
        return MATCHER_NAMES.get(self.name, self.name)

    def register(self, keyframes: list[tuple[int, np.ndarray]], seconds: dict) -> None:
        """Extract, match and place ``keyframes`` (index, frame); add their time to
        ``seconds`` under the matcher's name, ``<name>_matching`` and ``mosaic``."""
        started = time.perf_counter()
        features = self.extractor.extract([frame for _, frame in keyframes])
        _add_time(seconds, self.name, started)
        for (index, frame), current in zip(keyframes, features, strict=True):
            started = time.perf_counter()
            if self.previous is None:
                keyframe = self.chain.add(index)
            else:
                ref, new = self.extractor.match(self.previous, current)
                step, inliers = fit_similarity(ref, new, self.config.ransac_px)
                keyframe = self.chain.add(index, step, len(ref), int(inliers.sum()))
            self.previous = current
            _add_time(seconds, f"{self.name}_matching", started)
            started = time.perf_counter()
            self.canvas.add(frame, keyframe.transform)
            _add_time(seconds, "mosaic", started)

    def inliers(self) -> list[int]:
        return [k.inliers for k in self.chain.keyframes[1:]]

    def summary(self, frame_wh: tuple[int, int]) -> dict:
        path = self.chain.centres(frame_wh)
        last = self.chain.keyframes[-1].transform if len(self.chain) else np.eye(3)
        scale, angle, _, _ = similarity_params(last)
        x0, y0, x1, y1 = self.canvas.covered_box()
        return {
            "matcher": self.name,
            "keyframes": len(self.chain),
            "fallbacks": len(self.chain.fallbacks),
            "fallback_frames": self.chain.fallbacks,
            "inliers": inlier_stats(self.inliers()),
            "scale_drift": round(scale, 4),
            "rotation_deg": round(angle, 2),
            "path_px": round(float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()), 1)
            if len(path) > 1 else 0.0,
            "mosaic_wh": [x1 - x0, y1 - y0],
            "keyframes_left_out": self.canvas.refused,
        }


def crop_canvas(registration: Registration) -> tuple[np.ndarray, np.ndarray]:
    """The painted part of the mosaic and the canvas position of its top-left corner."""
    x0, y0, x1, y1 = registration.canvas.covered_box()
    image = registration.canvas.image
    if image is None or x1 <= x0:
        return np.zeros((1, 1, 3), np.uint8), np.zeros(2)
    return image[y0:y1, x0:x1].copy(), np.array([x0, y0], float)


class DroneMosaicPipeline:
    """Implements ``core.runner.FramePipeline``.

    ``segmenter``, ``extractor`` and ``baseline`` can be injected (tests use fakes); by
    default they are built from the config. ``baseline=None`` with ``registration.baseline``
    set builds it; pass ``baseline=False`` to run without one.
    """

    def __init__(self, config: DroneMosaicConfig, segmenter: Segmenter | None = None,
                 extractor=None, baseline=None) -> None:
        self.config = config
        reg = config.registration
        self.segmenter = None
        if config.objects.detect:
            self.segmenter = segmenter or build_segmenter(config.model)
        self.class_names = self.segmenter.class_names if self.segmenter is not None else {}
        self.extractor = extractor or build_extractor(reg.matcher, top_k=reg.max_keypoints,
                                                      width=reg.opencv_width)
        if baseline is None and reg.baseline not in ("none", reg.matcher):
            baseline = build_extractor(reg.baseline, top_k=reg.max_keypoints,
                                       width=reg.opencv_width)
        self.baseline_extractor = baseline or None

    # --- the runner's interface --------------------------------------------------------

    def start(self, info: VideoInfo) -> None:
        self.info = info
        self.crop = None if self.config.crop is None else \
            self.config.crop.to_pixels(info.width, info.height)
        if self.crop is None:
            self.frame_wh = info.resolution_wh
        else:
            x1, y1, x2, y2 = self.crop
            self.frame_wh = (x2 - x1, y2 - y1)
        reg, mosaic = self.config.registration, self.config.mosaic
        self.main = Registration(self.extractor, reg, mosaic)
        self.base = Registration(self.baseline_extractor, reg, mosaic) \
            if self.baseline_extractor is not None else None
        self.tracker = Tracker(info.fps, self.config.tracker)
        self.log = TrackLog()
        self.pending: list[tuple[int, np.ndarray]] = []
        self.batch = max(1, getattr(self.extractor, "batch", 1))
        self.next_keyframe = 0
        self.seconds: dict[str, float] = {}
        self.objects: list[MapObject] = []
        self.length = 0.0
        self.kind_of_track: dict[int, tuple[str, int]] = {}
        self.final = False
        self.last_index = -1
        self.sheet = None if self.config.page is None else \
            SurveyRecorder(self.config.page, info, self.frame_wh)
        self.layout = video_layout(info.height, self.frame_wh)
        self._panel_cache: tuple[int, np.ndarray, float, np.ndarray] | None = None
        self.box_annotator = sv.OrientedBoxAnnotator(
            color=sv.ColorPalette.from_hex(["#ffe600", "#ff3cff", "#c8c8c8"]),
            thickness=max(2, round(2 * self.layout.unit)), color_lookup=sv.ColorLookup.CLASS)

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        self.last_index = index
        if self.crop is not None:
            x1, y1, x2, y2 = self.crop
            frame = np.ascontiguousarray(frame[y1:y2, x1:x2])
        tracked = self._detect(frame, index)
        if index >= self.next_keyframe:
            self.pending.append((index, frame.copy()))
            self.next_keyframe = index + self.config.registration.keyframe_step
            if len(self.pending) >= self.batch:
                self._register_pending()
        return self._compose(frame, index, tracked)

    def table(self) -> list[dict]:
        self._finalise()
        summary = self.summary()
        main = summary["registration"]
        rows = [
            {"item": "mosaic (px)", "value": "x".join(map(str, main["mosaic_wh"]))},
            {"item": f"keyframes ({self.main.label})",
             "value": f"{main['keyframes']} ({main['fallbacks']} fallbacks)"},
            {"item": f"median inliers {self.main.label}", "value": main["inliers"]["median"]},
        ]
        if self.base is not None:
            base = summary["baseline"]
            rows.append({"item": f"median inliers {self.base.label}",
                         "value": base["inliers"]["median"]})
        rows.append({"item": "scale drift", "value": main["scale_drift"]})
        if self.segmenter is not None:
            objects = summary["objects"]
            by_class = ", ".join(f"{n} {name}" for name, n in objects["parked_by_class"].items())
            rows += [
                {"item": "parked vehicles", "value": f"{objects['parked']} ({by_class})"
                 if by_class else objects["parked"]},
                {"item": "moving vehicles (approx.)", "value": objects["moving_tracks"]},
                {"item": "detections summed per frame", "value": objects["detections_summed"]},
            ]
        return rows

    def summary(self) -> dict:
        self._finalise()
        reg = self.config.registration
        result = {
            "transform": "similarity",
            "settings": {
                "matcher": reg.matcher, "baseline": reg.baseline,
                "keyframe_step": reg.keyframe_step, "max_keypoints": reg.max_keypoints,
                "opencv_width": reg.opencv_width, "ransac_px": reg.ransac_px,
                "min_inliers": reg.min_inliers, "mosaic_scale": self.config.mosaic.scale,
                "crop_px": list(self.crop) if self.crop is not None else None,
            },
            "registration": self.main.summary(self.frame_wh),
        }
        if self.base is not None:
            result["baseline"] = self.base.summary(self.frame_wh)
        if self.segmenter is not None:
            parked = [o for o in self.objects if o.kind == "parked"]
            moving = [o for o in self.objects if o.kind == "moving"]
            by_class: dict[str, int] = {}
            for obj in parked:
                name = self.class_names.get(obj.class_id, str(obj.class_id))
                by_class[name] = by_class.get(name, 0) + 1
            model = self.config.model
            result["objects"] = {
                "model": {"weights": model.weights, "imgsz": model.imgsz,
                          "confidence": model.confidence, "classes": model.classes,
                          "device": self.segmenter.device},
                "parked": len(parked),
                "parked_by_class": dict(sorted(by_class.items())),
                "moving_tracks": len(moving),
                "moving_note": "approximate: one entry per track; a moving vehicle the tracker "
                               "loses and finds again is listed twice",
                "tracks": len(self.log.tracks),
                "detections_summed": self.log.detections_summed,
                "vehicle_length_px": round(self.length, 1),
                "min_track_frames": self.config.objects.min_track_frames,
                "parked_travel_lengths": self.config.objects.parked_travel,
                "merge_distance_lengths": self.config.objects.merge_distance,
            }
        result["seconds"] = {key: round(value, 2) for key, value in self.seconds.items()}
        return result

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        self._finalise()
        extras: dict[str, Path] = {}
        mosaic, offset = crop_canvas(self.main)
        plain = output_dir / f"{stem}_mosaic_plain.png"
        cv2.imwrite(str(plain), mosaic)
        annotated = self.map_image(self.main, mosaic, offset, objects=True)
        extras["mosaic"] = output_dir / f"{stem}_mosaic.png"
        cv2.imwrite(str(extras["mosaic"]), annotated)
        extras["mosaic_plain"] = plain
        if self.base is not None:
            base_image, base_offset = crop_canvas(self.base)
            extras["comparison"] = output_dir / f"{stem}_comparison.png"
            cv2.imwrite(str(extras["comparison"]), self.comparison(base_image, base_offset))
        extras["inliers"] = output_dir / f"{stem}_inliers.png"
        cv2.imwrite(str(extras["inliers"]), self.chart())
        extras["keyframes"] = write_table(output_dir / f"{stem}_keyframes.csv",
                                          self.keyframe_rows(offset))
        if self.segmenter is not None:
            path = output_dir / f"{stem}_objects.csv"
            rows = self.object_rows(offset)
            if rows:
                extras["objects"] = write_table(path, rows)
            else:
                with path.open("w", newline="", encoding="utf-8") as handle:
                    handle.write(",".join(OBJECT_COLUMNS) + "\n")
                extras["objects"] = path
        if self.sheet is not None:
            written = self.write_sheet(output_dir / f"{stem}_survey.html", mosaic, offset)
            extras.update({"survey" if key == "page" else "survey video": path
                           for key, path in written.items()})
        return extras

    def write_sheet(self, out: Path, mosaic: np.ndarray, offset: np.ndarray) -> dict[str, Path]:
        """The street sheet: the plain map with everything on it to click."""
        canvas, chain = self.main.canvas, self.main.chain
        shift = np.array([[1, 0, -offset[0]], [0, 1, -offset[1]], [0, 0, 1.0]])
        places = np.array([(shift @ canvas.canvas_transform(chain.at(frame)))[:2]
                           for frame in range(self.sheet.frames)])
        names = self.class_names or dict(enumerate(self.config.model.classes or ["vehicle"]))
        return self.sheet.write(
            out, mosaic, places, chain.keyframes, self.objects, self.length * canvas.scale,
            lambda points: canvas.to_canvas(points) - offset, names,
            self.config.registration.min_inliers, self.config.objects.merge_distance)

    # --- per frame ----------------------------------------------------------------------

    def _detect(self, frame: np.ndarray, index: int) -> sv.Detections:
        if self.segmenter is None:
            if self.sheet is not None:
                self.sheet.add(frame, index, sv.Detections.empty(), None)
            return sv.Detections.empty()
        started = time.perf_counter()
        detections = self.segmenter.predict(frame)
        tracked = self.tracker.update(detections)
        _add_time(self.seconds, "detection", started)
        if self.sheet is not None:
            self.sheet.add(frame, index, tracked, detections)
        self.log.count_detections(index, len(detections))
        if len(tracked):
            # A box cut by the frame edge is shorter than the car and its centre is off: the
            # map places a car by its whole sightings when it has some (logic.placing_points).
            margin = EDGE_MARGIN_PX
            width, height = self.frame_wh
            xyxy = tracked.xyxy
            whole = (xyxy[:, 0] > margin) & (xyxy[:, 1] > margin) & \
                (xyxy[:, 2] < width - margin) & (xyxy[:, 3] < height - margin)
            corners = tracked.data.get(CORNERS)
            if corners is not None and len(corners) == len(tracked):
                corners = np.asarray(corners, float)
                sides = np.linalg.norm(np.roll(corners, -1, axis=1) - corners, axis=2)
                lengths = sides.max(axis=1)
                centres = corners.mean(axis=1)
            else:
                lengths = np.maximum(xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1])
                centres = (xyxy[:, :2] + xyxy[:, 2:]) / 2
            self.log.add(index, centres, lengths, tracked.tracker_id, tracked.class_id,
                         tracked.confidence, whole)
        return tracked

    def _register_pending(self) -> None:
        if not self.pending:
            return
        self.main.register(self.pending, self.seconds)
        if self.base is not None:
            self.base.register(self.pending, self.seconds)
        self.pending = []
        self._update_objects()

    def _update_objects(self) -> None:
        if self.segmenter is None or not len(self.main.chain):
            return
        objects = self.config.objects
        tracks = self.log.on_map(self.main.chain.at)
        self.objects, self.length = build_map_objects(
            tracks, min_frames=objects.min_track_frames, parked_travel=objects.parked_travel,
            merge_distance=objects.merge_distance)
        self.kind_of_track = {tid: (obj.kind, obj.id) for obj in self.objects
                              for tid in obj.track_ids}

    def _finalise(self) -> None:
        if self.final:
            return
        self._register_pending()
        self._update_objects()
        self.final = True

    # --- drawing ------------------------------------------------------------------------

    def _compose(self, frame: np.ndarray, index: int, tracked: sv.Detections) -> np.ndarray:
        """One frame of the annotated video (see ``render.VideoLayout``): the camera view with
        its boxes top left, the counts and colour key under it, the growing map on the right.
        The baseline matcher is not in the video; it is in the comparison PNG and the chart."""
        layout = self.layout
        out = np.full((layout.size[1], layout.size[0], 3), 24, np.uint8)
        vx, vy, vw, vh = layout.view
        factor = vw / frame.shape[1]
        view = cv2.resize(frame, (vw, vh), interpolation=cv2.INTER_AREA if factor < 1
                          else cv2.INTER_LINEAR)
        if len(tracked):
            status = np.full(len(tracked), 2)
            labels = []
            for i, tid in enumerate(tracked.tracker_id):
                kind, number = self.kind_of_track.get(int(tid), ("", 0))
                status[i] = 0 if kind == "parked" else 1 if kind == "moving" else 2
                labels.append(f"P{number}" if kind == "parked" else
                              f"M{number}" if kind == "moving" else "")
            xyxy = tracked.xyxy * factor
            if CORNERS in tracked.data:
                shown = sv.Detections(xyxy=xyxy, class_id=status,
                                      data={CORNERS: np.asarray(tracked.data[CORNERS]) * factor})
                view = self.box_annotator.annotate(view, shown)
            scale = 0.6 * layout.unit
            for (x0, y0, _, _), label, s in zip(xyxy, labels, status, strict=True):
                if label:
                    colour = PARKED_BGR if s == 0 else MOVING_BGR
                    outlined(view, label, (int(x0), int(y0) - 4), scale, colour, 1)
        out[vy:vy + vh, vx:vx + vw] = view
        rows: list[tuple[str, object]] = [
            ("keyframes", len(self.main.chain)),
            (f"inliers {self.main.label}", self._last_inliers(self.main))]
        key = [("camera path", "line", PATH_BGR), ("camera now", "box", FOOTPRINT_BGR)]
        if self.segmenter is not None:
            parked = sum(o.kind == "parked" for o in self.objects)
            moving = sum(o.kind == "moving" for o in self.objects)
            rows += [("parked so far", parked), ("moving (approx.)", moving)]
            key += [("parked vehicle P", "ring", PARKED_BGR),
                    ("moving vehicle M", "dot", MOVING_BGR)]
        ix, iy, iw, ih = layout.info
        draw_info(out[iy:iy + ih, ix:ix + iw], f"t = {index / self.info.fps:.1f} s", rows, key,
                  layout.unit)
        mx, my, mw, mh = layout.map
        out[my:my + mh, mx:mx + mw] = self._map_panel(index)
        return out

    @staticmethod
    def _last_inliers(registration: Registration) -> str | tuple[str, tuple[int, int, int]]:
        """Inliers of the latest keyframe pair; red when that pair fell back."""
        keyframes = registration.chain.keyframes
        if len(keyframes) < 2:
            return "-"
        last = keyframes[-1]
        return (str(last.inliers), FALLBACK_BGR) if last.fallback else str(last.inliers)

    def _map_panel(self, index: int) -> np.ndarray:
        """The map so far, as large as the panel allows: camera path, vehicles found so far
        (rings, no labels at this size) and the camera's current footprint."""
        _, _, width, height = self.layout.map
        unit = self.layout.unit
        panel = np.full((height, width, 3), 24, np.uint8)
        top, margin = round(46 * unit), round(10 * unit)
        cv2.putText(panel, f"Map so far ({self.main.label}, similarity)",
                    (margin, round(32 * unit)), FONT, 0.8 * unit, WHITE,
                    max(1, round(2 * unit)), cv2.LINE_AA)
        canvas = self.main.canvas
        if canvas.frames == 0:
            cv2.putText(panel, "waiting for the first keyframes", (margin, top + 40),
                        FONT, 0.7 * unit, (200, 200, 200), 1, cv2.LINE_AA)
            return panel
        room_w, room_h = width - 2 * margin, height - top - margin
        if self._panel_cache is None or self._panel_cache[0] != canvas.version:
            mosaic, offset = crop_canvas(self.main)
            small, factor = fit_into(mosaic, room_w, room_h)
            self._panel_cache = (canvas.version, small, factor, offset)
        _, small, factor, offset = self._panel_cache
        view = small.copy()

        def to_view(points_map: np.ndarray) -> np.ndarray:
            return (canvas.to_canvas(points_map) - offset) * factor

        path = to_view(self.main.chain.centres(self.frame_wh))
        stroke = max(2, round(3 * unit))
        draw_path(view, path, thickness=stroke, every=10)
        if self.segmenter is not None:
            draw_objects(view, self.objects, to_view, self.length * canvas.scale * factor,
                         labels=False, scale=1.5 * unit)
        footprint = to_view(transform_points(self.main.chain.at(index),
                                             frame_corners(*self.frame_wh)))
        cv2.polylines(view, [np.round(footprint).astype(np.int32)], True, FOOTPRINT_BGR,
                      stroke, cv2.LINE_AA)
        # Pinned to the side the flight started from, so the drawn part stays put as it grows.
        vh, vw = view.shape[:2]
        x0 = margin + anchored(room_w - vw, float(path[0][0]) / max(1, vw))
        y0 = top + anchored(room_h - vh, float(path[0][1]) / max(1, vh))
        panel[y0:y0 + vh, x0:x0 + vw] = view
        return panel

    def map_image(self, registration: Registration, mosaic: np.ndarray, offset: np.ndarray,
                  objects: bool) -> np.ndarray:
        """The mosaic with the camera path (and the vehicles when ``objects``)."""
        image = mosaic.copy()
        canvas = registration.canvas

        def to_image(points_map: np.ndarray) -> np.ndarray:
            return canvas.to_canvas(points_map) - offset

        thickness = max(2, round(min(image.shape[:2]) / 500))
        draw_path(image, to_image(registration.chain.centres(self.frame_wh)), thickness)
        legend = [("camera path (ring = start)", PATH_BGR)]
        if objects and self.segmenter is not None:
            draw_objects(image, self.objects, to_image, self.length * canvas.scale,
                         scale=max(1.0, min(image.shape[:2]) / 1000))
            legend += [("P: parked vehicle", PARKED_BGR),
                       ("M: moving vehicle, track (approx.)", MOVING_BGR)]
        draw_legend(image, legend, scale=0.5)
        return image

    def comparison(self, base_image: np.ndarray, base_offset: np.ndarray) -> np.ndarray:
        """Main mosaic beside the baseline's, both with their camera path."""
        main_image, main_offset = crop_canvas(self.main)
        panels = []
        for registration, image, offset in ((self.main, main_image, main_offset),
                                            (self.base, base_image, base_offset)):
            info = registration.summary(self.frame_wh)
            drawn = self.map_image(registration, image, offset, objects=False)
            median = info["inliers"]["median"]
            panels.append(titled(
                pad_to_width(side_by_side([drawn], height=900), 560),
                f"{registration.label} + RANSAC similarity",
                f"median inliers {median if median is not None else '-'}, fallbacks "
                f"{info['fallbacks']}, scale drift {info['scale_drift']:.3f}"))
        return side_by_side(panels, height=max(p.shape[0] for p in panels))

    def chart(self) -> np.ndarray:
        keyframes = self.main.chain.keyframes[1:]
        times = [k.frame / self.info.fps for k in keyframes]
        series = [(self.main.label, self.main.inliers(), (200, 90, 20))]
        if self.base is not None:
            series.append((self.base.label, self.base.inliers(), (40, 160, 40)))
        return inlier_chart(times, series, self.config.registration.min_inliers,
                            "Inliers per keyframe pair (log scale)")

    # --- tables -------------------------------------------------------------------------

    def keyframe_rows(self, offset: np.ndarray) -> list[dict]:
        fps = self.info.fps
        canvas = self.main.canvas
        centres = canvas.to_canvas(self.main.chain.centres(self.frame_wh)) - offset
        base = {k.frame: k for k in self.base.chain.keyframes} if self.base is not None else {}
        rows = []
        for keyframe, (x, y) in zip(self.main.chain.keyframes, centres, strict=True):
            scale, angle, _, _ = similarity_params(keyframe.transform)
            row = {"time_s": round(keyframe.frame / fps, 3), "frame": keyframe.frame,
                   f"matches_{self.main.name}": keyframe.matches,
                   f"inliers_{self.main.name}": keyframe.inliers,
                   "fallback": int(keyframe.fallback)}
            if self.base is not None:
                other = base.get(keyframe.frame)
                row[f"inliers_{self.base.name}"] = other.inliers if other else ""
                row[f"fallback_{self.base.name}"] = int(other.fallback) if other else ""
            row.update({"scale": round(scale, 4), "angle_deg": round(angle, 2),
                        "map_x": round(float(x), 1), "map_y": round(float(y), 1)})
            rows.append(row)
        return rows

    def object_rows(self, offset: np.ndarray) -> list[dict]:
        fps = self.info.fps
        canvas = self.main.canvas
        rows = []
        for obj in self.objects:
            (x, y), = canvas.to_canvas([[obj.x, obj.y]]) - offset
            rows.append({
                "id": f"{'P' if obj.kind == 'parked' else 'M'}{obj.id}",
                "kind": obj.kind,
                "class": self.class_names.get(obj.class_id, str(obj.class_id)),
                "map_x": round(float(x), 1), "map_y": round(float(y), 1),
                "first_seen_s": round(obj.first_frame / fps, 2),
                "last_seen_s": round(obj.last_frame / fps, 2),
                "frames": obj.frames,
                "tracks": " ".join(str(t) for t in obj.track_ids),
                "travelled_px": round(obj.travelled * canvas.scale, 1),
                "approximate": int(obj.kind == "moving"),
            })
        return rows


OBJECT_COLUMNS = ["id", "kind", "class", "map_x", "map_y", "first_seen_s", "last_seen_s",
                  "frames", "tracks", "travelled_px", "approximate"]
