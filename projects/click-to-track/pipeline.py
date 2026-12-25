"""Click to track: pick objects on the first frame -> SAM 2.1 follows each one's mask through
the video -> lost intervals, suspect frames, trails.

No class name is involved: an object is whatever was boxed or clicked. The model
(``sam2_video.py``) keeps a memory of every object's past masks and segments it again on each
new frame; ``logic.py`` measures the masks and decides which frames deserve a look.

Frames come from ``core.runner`` one at a time, like in every other project; the wrapper feeds
them to SAM 2's video predictor in order (see ``sam2_video.py`` for why not ``source=path``).
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import supervision as sv
from logic import (
    INCLUDE,
    ClickedCorrection,
    LostInterval,
    MaskStats,
    ObjectLog,
    ObjectSpec,
    PixelPrompt,
    SuspectRules,
    build_objects,
    check_box,
    check_point,
    mask_stats,
)
from pydantic import Field, field_validator, model_validator
from review_page import write as write_page

from core.annotate import FONT, SceneAnnotator, draw_panel, text_scale
from core.config import ModelConfig, ProjectConfig, StrictModel, Units
from core.review_table import LayerClip, ReviewPage, pack_masks
from core.runner import write_table
from core.video import VideoInfo, VideoWriter

DEFAULT_PALETTE = ["#ffb020", "#e040e0", "#30c0f0", "#60d060", "#f05050", "#a080ff"]
FLAG_SECONDS = 1.0
"""How long a suspect flag or a correction stays marked on the video."""


class VideoObjectModel(Protocol):
    """What the pipeline needs from the model (``sam2_video.Sam2Video``; a fake in tests)."""

    device: str

    def start(self, objects: list[PixelPrompt], num_frames: int | None) -> None: ...

    def step(self, frame: np.ndarray,
             corrections: list[tuple[int, PixelPrompt]] = ()) -> np.ndarray: ...


# --- config ---------------------------------------------------------------------------------


MODEL_DEFAULTS = {"backend": "sam2-video", "weights": "sam2.1_t.pt", "imgsz": 512}
"""SAM 2.1 tiny at 512 px; a ``model:`` section in the config only needs what it changes."""


class ClickConfig(StrictModel):
    object: int = Field(ge=1)
    include: list[tuple[float, float]] = Field(default_factory=list)
    exclude: list[tuple[float, float]] = Field(default_factory=list)


class ObjectsConfig(StrictModel):
    """The objects to follow, picked on the first frame."""

    units: Units = "relative"
    boxes: list[tuple[float, float, float, float]] = Field(default_factory=list)
    """One object per box, numbered 1, 2 ... in order."""
    clicks: list[ClickConfig] = Field(default_factory=list)
    names: list[str] = Field(default_factory=list)

    @field_validator("names")
    @classmethod
    def _ascii(cls, names: list[str]) -> list[str]:
        if not all(name.isascii() for name in names):
            raise ValueError("object names must be ASCII (they are drawn with OpenCV fonts)")
        return [name.strip() for name in names]

    @model_validator(mode="after")
    def _check(self) -> ObjectsConfig:
        self.boxes = [check_box(box, self.units) for box in self.boxes]
        for click in self.clicks:
            click.include = [check_point(point, self.units) for point in click.include]
            click.exclude = [check_point(point, self.units) for point in click.exclude]
        self.specs()  # every object has a box or an include point
        if len(self.names) > len(self.specs()):
            raise ValueError(f"{len(self.names)} names for {len(self.specs())} objects")
        return self

    def specs(self) -> list[ObjectSpec]:
        return build_objects(self.boxes, [(c.object, c.include, c.exclude) for c in self.clicks])


class CorrectionConfig(StrictModel):
    """Re-prompt ``object`` on ``frame`` (units of ``objects.units``)."""

    frame: int = Field(ge=1)
    object: int = Field(ge=1)
    box: tuple[float, float, float, float] | None = None
    include: list[tuple[float, float]] = Field(default_factory=list)
    exclude: list[tuple[float, float]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _needs_prompt(self) -> CorrectionConfig:
        if self.box is None and not self.include:
            raise ValueError("a correction needs a box or an include point")
        return self


class SuspectConfig(StrictModel):
    jump: float = Field(0.25, gt=0)
    area: float = Field(2.0, gt=1)
    reappear: float = Field(0.5, gt=0)
    min_area: int = Field(100, ge=0)
    size_window: int = Field(15, ge=1)

    def rules(self) -> SuspectRules:
        return SuspectRules(**self.model_dump())


class DisplayConfig(StrictModel):
    trail_seconds: float = Field(2.0, ge=0)
    show_panel: bool = True
    mask_video: bool = True


class ClickToTrackConfig(ProjectConfig):
    """``config.yaml`` schema: shared fields, the objects, corrections, suspect rules, display."""

    model: ModelConfig = Field(default_factory=lambda: ModelConfig(**MODEL_DEFAULTS))
    objects: ObjectsConfig
    corrections: list[CorrectionConfig] = Field(default_factory=list)
    suspects: SuspectConfig = Field(default_factory=SuspectConfig)
    display: DisplayConfig = Field(default_factory=DisplayConfig)
    page: ReviewPage | None = None
    """Also write the mask check, ``<stem>_review.html`` (``review_page.py``)."""

    @field_validator("model", mode="before")
    @classmethod
    def _sam_defaults(cls, value):
        return {**MODEL_DEFAULTS, **value} if isinstance(value, dict) else value

    @model_validator(mode="after")
    def _check_corrections(self) -> ClickToTrackConfig:
        count = len(self.objects.specs())
        units = self.objects.units
        for item in self.corrections:
            if item.object > count:
                raise ValueError(f"correction on frame {item.frame} names object {item.object}, "
                                 f"but there are {count} objects")
            if item.box is not None:
                item.box = check_box(item.box, units)
            item.include = [check_point(point, units) for point in item.include]
            item.exclude = [check_point(point, units) for point in item.exclude]
        return self


def correction_prompts(config: ClickToTrackConfig, width: int,
                       height: int) -> list[tuple[int, int, PixelPrompt]]:
    """The config's corrections as ``(frame, object number, prompt in pixels)``."""
    units = config.objects.units
    return [(item.frame, item.object,
             ObjectSpec(box=item.box, include=list(item.include),
                        exclude=list(item.exclude)).to_pixels(units, width, height))
            for item in config.corrections]


# --- the pipeline ---------------------------------------------------------------------------


def hex_to_bgr(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    red, green, blue = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    return blue, green, red


class ClickToTrackPipeline:
    """Implements ``core.runner.FramePipeline``.

    ``prompts`` (pixels of the first frame) and ``corrections`` (``ClickedCorrection``, pixels)
    replace the config's objects and corrections; the app passes the clicks this way.
    """

    def __init__(self, config: ClickToTrackConfig, model: VideoObjectModel | None = None,
                 prompts: list[PixelPrompt] | None = None,
                 corrections: list[ClickedCorrection] | None = None) -> None:
        self.config = config
        if model is None:
            from sam2_video import Sam2Video  # loads torch / Ultralytics: not in the tests

            model = Sam2Video(config.model)
        self.model = model
        self.prompts = prompts
        self.clicked_corrections = corrections

    # --- set-up -----------------------------------------------------------------------------

    def start(self, info: VideoInfo) -> None:
        self.info = info
        width, height = info.resolution_wh
        if self.prompts is not None:
            objects = list(self.prompts)
        else:
            units = self.config.objects.units
            objects = [spec.to_pixels(units, width, height) for spec in self.config.objects.specs()]
        if not objects:
            raise ValueError("Pick at least one object to follow.")
        self.objects = objects
        names = self.config.objects.names if self.prompts is None else []
        self.names = [names[i] if i < len(names) and names[i] else f"object {i + 1}"
                      for i in range(len(objects))]
        if self.clicked_corrections is not None:
            corrections = [(c.frame, c.object, PixelPrompt(box=c.box))
                           for c in self.clicked_corrections]
        else:
            corrections = correction_prompts(self.config, width, height)
        for frame, number, _ in corrections:
            if not 1 <= number <= len(objects):
                raise ValueError(f"Correction on frame {frame} names object {number}, but there "
                                 f"are {len(objects)} objects")
        self.pending = sorted(corrections, key=lambda item: item[0])
        self.applied: list[dict] = []
        rules = self.config.suspects.rules()
        self.logs = [ObjectLog(number, rules) for number in range(1, len(objects) + 1)]
        self.rows: list[dict] = []
        self.suspects: list[dict] = []
        self.last_flag: dict[int, tuple[int, str]] = {}
        self.last_correction: dict[int, int] = {}
        palette = self.config.annotation.palette or DEFAULT_PALETTE
        self.hex_colours = [palette[i % len(palette)] for i in range(len(objects))]
        self.colours = [hex_to_bgr(value) for value in self.hex_colours]
        page = self.config.page
        self.clip = LayerClip(info, 1 + -(-len(objects) // 3), page.width, page.crf) \
            if page else None
        annotation = self.config.annotation.model_copy(update={
            "palette": palette, "color_by": "track", "show_traces": False, "show_boxes": False})
        self.annotator = SceneAnnotator.from_config(info.resolution_wh, annotation)
        self.flag_frames = max(1, round(FLAG_SECONDS * info.fps))
        self.trail_frames = round(self.config.display.trail_seconds * info.fps)
        self.prompt_image: np.ndarray | None = None
        self.model.start(objects, None if info.realtime else info.total_frames)
        self._mask_dir: Path | None = None
        self._mask_writer: VideoWriter | None = None
        if self.config.display.mask_video:  # as background-replace writes its matte video
            self._mask_dir = Path(tempfile.mkdtemp(prefix="click-to-track-"))
            self._mask_writer = VideoWriter(self._mask_dir / "masks.mp4", fps=info.fps)
            self._mask_writer.__enter__()

    # --- per frame --------------------------------------------------------------------------

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        due = []
        while self.pending and self.pending[0][0] <= index:
            asked, number, prompt = self.pending.pop(0)
            due.append((number - 1, prompt))
            self.last_correction[number] = index
            self.applied.append({"frame": asked, "applied_on_frame": index, "object": number,
                                 "box_px": None if prompt.box is None else
                                 [round(v, 1) for v in prompt.box]})
        if self.prompt_image is None:
            self.prompt_image = self._draw_prompts(frame)
        masks = self.model.step(frame, due)
        fps = self.info.fps
        visible: list[tuple[int, MaskStats]] = []
        for log, mask in zip(self.logs, masks, strict=True):
            stats = mask_stats(mask)
            flags = log.update(index, stats)
            for flag in flags:
                self.suspects.append({"frame": flag.frame, "time_s": round(flag.frame / fps, 3),
                                      "object": flag.object, "reason": flag.reason,
                                      "value": flag.value, "detail": flag.detail})
                self.last_flag[log.number] = (index, flag.reason)
            row = {"frame": index, "time_s": round(index / fps, 3), "object": log.number,
                   "visible": int(stats is not None),
                   "area_px": 0 if stats is None else stats.area,
                   "cx": "" if stats is None else round(stats.cx, 1),
                   "cy": "" if stats is None else round(stats.cy, 1),
                   "x1": "", "y1": "", "x2": "", "y2": "",
                   "suspect": ";".join(flag.reason for flag in flags)}
            if stats is not None:
                row.update(zip(("x1", "y1", "x2", "y2"), stats.box, strict=True))
                visible.append((log.number, stats))
            self.rows.append(row)
        if self._mask_writer is not None:
            self._mask_writer.write(self._mask_frame(masks))
        if self.clip is not None:
            self.clip.add(index, frame, *pack_masks(masks, self.info.resolution_wh,
                                                    len(self.logs)))
        return self._draw(frame, masks, visible, index)

    # --- drawing ----------------------------------------------------------------------------

    def _draw(self, frame: np.ndarray, masks: np.ndarray, visible: list[tuple[int, MaskStats]],
              index: int) -> np.ndarray:
        scene = frame
        if visible:
            numbers = [number for number, _ in visible]
            detections = sv.Detections(
                xyxy=np.array([stats.box for _, stats in visible], dtype=np.float32),
                mask=masks[[number - 1 for number in numbers]],
                class_id=np.zeros(len(visible), dtype=int),
                tracker_id=np.array(numbers, dtype=int))
            labels = [f"#{number} {self.names[number - 1]}" for number in numbers]
            scene = self.annotator.draw(frame, detections, labels,
                                        color_index=[number - 1 for number in numbers])
        else:
            scene = frame.copy()
        thickness = max(2, round(min(scene.shape[:2]) / 360))
        for log in self.logs:
            colour = self.colours[log.number - 1]
            for segment in log.trail_segments(index, self.trail_frames):
                if len(segment) > 1:
                    points = np.rint(np.array(segment)).astype(np.int32)
                    cv2.polylines(scene, [points], False, (0, 0, 0), thickness + 2, cv2.LINE_AA)
                    cv2.polylines(scene, [points], False, colour, thickness, cv2.LINE_AA)
        for number, stats in visible:
            centre = (round(stats.cx), round(stats.cy))
            cv2.circle(scene, centre, thickness * 2 + 1, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(scene, centre, thickness * 2, self.colours[number - 1], -1, cv2.LINE_AA)
            flagged = self.last_flag.get(number)
            if flagged is not None and index - flagged[0] < self.flag_frames:
                x1, y1, x2, y2 = stats.box
                cv2.rectangle(scene, (x1, y1), (x2, y2), (0, 0, 255), thickness, cv2.LINE_AA)
                scale = text_scale(scene) * 0.8
                cv2.putText(scene, f"check: {flagged[1]}", (x1, min(scene.shape[0] - 4,
                            y2 + round(22 * scale))), FONT, scale, (0, 0, 255), 2, cv2.LINE_AA)
        if self.config.display.show_panel:
            draw_panel(scene, self._panel_rows(index),
                       title=f"Tracking {len(self.logs)} picked object"
                             f"{'s' if len(self.logs) != 1 else ''} (SAM 2.1)")
        return scene

    def _panel_rows(self, index: int) -> list[list[str]]:
        rows = []
        for log in self.logs:
            name = f"#{log.number} {self.names[log.number - 1]}"
            corrected = self.last_correction.get(log.number)
            if corrected is not None and index - corrected < self.flag_frames:
                status = "corrected"
            elif log.is_lost:
                status = f"lost {(index - log.lost_since + 1) / self.info.fps:.1f} s"
            else:
                flagged = self.last_flag.get(log.number)
                status = ("check" if flagged is not None and index - flagged[0] < self.flag_frames
                          else "tracked")
            rows.append([name, status])
        return rows

    def _mask_frame(self, masks: np.ndarray) -> np.ndarray:
        height, width = masks.shape[1:] if len(masks) else self.info.resolution_wh[::-1]
        image = np.zeros((height, width, 3), dtype=np.uint8)
        for number, mask in enumerate(masks, start=1):
            image[mask] = self.colours[number - 1]
        return image

    def _draw_prompts(self, frame: np.ndarray) -> np.ndarray:
        """The first frame with every object's box and points, numbered."""
        image = frame.copy()
        thickness = max(2, round(min(image.shape[:2]) / 360))
        scale = text_scale(image)
        for number, prompt in enumerate(self.objects, start=1):
            colour = self.colours[number - 1]
            anchor = None
            if prompt.box is not None:
                x1, y1, x2, y2 = (round(v) for v in prompt.box)
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 0), thickness + 2)
                cv2.rectangle(image, (x1, y1), (x2, y2), colour, thickness)
                anchor = (x1, max(14, y1 - 6))
            for (x, y), label in zip(prompt.points, prompt.labels, strict=True):
                centre = (round(x), round(y))
                cv2.circle(image, centre, thickness * 3, (0, 0, 0), -1, cv2.LINE_AA)
                if label == INCLUDE:
                    cv2.circle(image, centre, thickness * 2, colour, -1, cv2.LINE_AA)
                else:
                    cv2.drawMarker(image, centre, (0, 0, 255), cv2.MARKER_TILTED_CROSS,
                                   thickness * 5, thickness, cv2.LINE_AA)
                anchor = anchor or (centre[0] + 8, centre[1] - 8)
            if anchor is not None:
                text = f"#{number} {self.names[number - 1]}"
                cv2.putText(image, text, anchor, FONT, scale, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(image, text, anchor, FONT, scale, colour, 2, cv2.LINE_AA)
        return image

    # --- results ----------------------------------------------------------------------------

    def _close(self) -> None:
        for log in self.logs:
            log.close()

    def lost_intervals(self) -> list[LostInterval]:
        self._close()
        return sorted((interval for log in self.logs for interval in log.lost),
                      key=lambda interval: (interval.start, interval.object))

    def table(self) -> list[dict]:
        self._close()
        fps = self.info.fps
        rows = []
        for log in self.logs:
            rows.append({
                "object": log.number, "name": self.names[log.number - 1],
                "visible": f"{log.visible_frames}/{log.frames}",
                "lost_intervals": len(log.lost),
                "lost_s": round(sum(i.frames for i in log.lost) / fps, 2),
                "suspect_frames": len({s.frame for s in log.suspects}),
                "median_area_px": int(np.median(log.areas)) if log.areas else 0,
                "path_px": round(log.path_px),
            })
        return rows

    def summary(self) -> dict:
        fps = self.info.fps
        model = self.config.model
        intervals = self.lost_intervals()
        width, height = self.info.resolution_wh
        objects = []
        for log, prompt in zip(self.logs, self.objects, strict=True):
            objects.append({
                "object": log.number, "name": self.names[log.number - 1],
                "prompt": {
                    "box_px": None if prompt.box is None else [round(v, 1) for v in prompt.box],
                    "include_px": [[round(x, 1), round(y, 1)] for (x, y), label in
                                   zip(prompt.points, prompt.labels, strict=True)
                                   if label == INCLUDE],
                    "exclude_px": [[round(x, 1), round(y, 1)] for (x, y), label in
                                   zip(prompt.points, prompt.labels, strict=True)
                                   if label != INCLUDE]},
                "frames": log.frames, "visible_frames": log.visible_frames,
                "lost_intervals": len(log.lost),
                "suspect_frames": len({s.frame for s in log.suspects}),
                "median_area_px": int(np.median(log.areas)) if log.areas else 0,
                "path_px": round(log.path_px, 1),
            })
        return {
            "model": {"backend": model.backend, "weights": model.weights, "imgsz": model.imgsz,
                      "device": self.model.device},
            "frame_size": [width, height],
            "objects": objects,
            "lost_intervals": [
                {"object": i.object, "start_frame": i.start, "end_frame": i.end,
                 "start_s": round(i.start / fps, 3), "end_s": round((i.end + 1) / fps, 3),
                 "frames": i.frames, "until_end": i.until_end} for i in intervals],
            "suspect_frames": self.suspects,
            "corrections": {
                "applied": self.applied,
                "not_reached": [{"frame": frame, "object": number} for frame, number, _
                                in self.pending],
            },
            "suspect_rules": self.config.suspects.model_dump(),
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        files = {
            "frames": write_table(output_dir / f"{stem}_frames.csv", self.rows),
        }
        suspects = output_dir / f"{stem}_suspects.csv"
        if self.suspects:
            write_table(suspects, self.suspects)
        else:
            with suspects.open("w", newline="", encoding="utf-8") as handle:
                handle.write("frame,time_s,object,reason,value,detail\n")
        files["suspects"] = suspects
        if self._mask_writer is not None and self._mask_dir is not None:
            self._mask_writer.__exit__(None, None, None)
            self._mask_writer = None
            target = output_dir / f"{stem}_masks.mp4"
            shutil.move(str(self._mask_dir / "masks.mp4"), target)
            shutil.rmtree(self._mask_dir, ignore_errors=True)
            files["masks"] = target
        if self.prompt_image is not None:
            target = output_dir / f"{stem}_prompts.jpg"
            cv2.imwrite(str(target), self.prompt_image)
            files["prompts"] = target
        if self.clip is not None and self.rows:
            self._close()
            files.update(write_page(
                output_dir / f"{stem}_review.html", self.config.page, self.clip, self.config,
                logs=self.logs, names=self.names, colours=self.hex_colours, rows=self.rows,
                prompts=self.objects, applied=self.applied, fps=self.info.fps,
                size_wh=self.info.resolution_wh, from_app=self.prompts is not None))
        return files

