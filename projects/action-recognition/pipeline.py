"""Action recognition: people -> 16-frame clips -> Kinetics-400 labels -> segments.

Frames are resampled to 15 fps. People are found with YOLO-pose and tracked on those sampled
frames only. Every ``hop`` sampled frames, the last 16 are cut into one clip per tracked
person (a still square around the person, so the motion stays in view) and classified by
ResNet-3D. When nobody is tracked, or with ``mode: frame``, the whole frame is used instead.
``logic.py`` turns the window labels into smoothed segments; this file holds the config schema
and draws the video.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import supervision as sv
from action_page import ActionPage, ActionRecorder
from logic import (
    SCENE,
    ActionTimeline,
    Resampler,
    SampleBuffer,
    SceneCutDetector,
    Segment,
    ShotIds,
    WindowResult,
    crop_square,
    grey_thumbnail,
    label_colour,
    label_text,
    main_labels,
    main_shot,
    muted_colour,
    pack_rows,
    person_boxes,
    resize_centre_crop,
    shot_frames,
    subject_spans,
    top_k,
)
from pydantic import Field

from core.annotate import BLACK, FONT, WHITE, draw_tag, text_scale
from core.config import ProjectConfig, StrictModel
from core.models import Segmenter, build_segmenter
from core.runner import write_table
from core.tracking import Tracker
from core.video import VideoInfo

WINDOW = 16
"""Frames per clip: the ONNX model's fixed input length."""
CROP = 112
GREY = (170, 170, 170)
CUT_COLOUR = (0, 215, 255)
"""Scene cuts on the timeline (yellow, BGR)."""


class ActionConfig(StrictModel):
    """How clips are cut, classified and smoothed."""

    mode: Literal["person", "frame"] = "person"
    """``person``: one clip per tracked person (the whole frame when nobody is tracked);
    ``frame``: always the whole frame, resized to 171x128 and centre-cropped, as in training."""
    sample_fps: float = Field(15.0, gt=0)
    """Frame rate the video is resampled to (the model's training clips are 15 fps)."""
    hop: int = Field(8, ge=1)
    """Sampled frames between two windows (8 at 15 fps = 0.53 s; windows overlap by half)."""
    min_track_samples: int = Field(8, ge=1, le=WINDOW)
    """A person is classified in a window only if tracked on this many of its 16 frames."""
    margin: float = Field(0.1, ge=0.0, le=1.0)
    """Space added around the person's box on each side, as a fraction of its longer side."""
    smoothing: int = Field(3, ge=1, le=7)
    """Majority vote over this many windows of the same subject, centred (1 = no smoothing).
    The label shown on the video waits for the ``smoothing // 2`` windows after it."""
    unsure_below: float = Field(0.5, ge=0.0, le=1.0)
    """A segment whose label has a mean probability below this is marked unsure (shown as
    ``? label 29%`` in a muted colour; kept in the JSON and CSV with ``unsure: true``)."""
    scene_cut_threshold: float | None = Field(20.0, ge=0.0)
    """Mean grey-level change (0-255, on a 64 x 36 copy) between two frames taken as a hard
    cut: the tracker restarts, so people in the new shot get new ids. ``None`` = off."""
    top_k: int = Field(5, ge=1, le=10)
    """Labels kept per window (CSV and video)."""
    max_buffer_side: int = Field(1280, ge=CROP)
    """Sampled frames are kept for one window; larger frames are stored scaled down to this."""


class DisplayConfig(StrictModel):
    """What the annotated video shows."""

    top5: bool = True
    """A card with the last window's top labels next to each person."""
    timeline: bool = True
    """A strip of the segments along the bottom."""
    timeline_rows: int = Field(3, ge=1, le=8)
    """At most this many rows in the strip. Subjects that are never on screen together
    share a row; when they do not all fit, the most recently seen ones are kept."""
    font_scale: float = Field(1.4, ge=0.5, le=3.0)
    """Size of all text, relative to ``core.annotate.text_scale`` (larger stays readable
    in a GIF scaled down to half width)."""
    live_timeline_seconds: float = Field(60.0, gt=0)
    """Span of the strip on a live source, whose length is unknown."""


class ActionRecognitionConfig(ProjectConfig):
    """``config.yaml`` schema: the shared project fields plus the action settings."""

    action: ActionConfig = Field(default_factory=ActionConfig)
    display: DisplayConfig = Field(default_factory=DisplayConfig)
    page: ActionPage | None = None
    """Also write the action page, ``<stem>_actions.html`` (``action_page.py``)."""


class ActionRecognitionPipeline:
    """Implements ``core.runner.FramePipeline``.

    ``segmenter`` (the person detector) and ``classifier`` (anything with ``labels`` and
    ``predict(clip) -> probabilities``, see ``classifier.ActionClassifier``) can be passed in,
    so tests and the app can swap or reuse them.
    """

    def __init__(self, config: ActionRecognitionConfig, segmenter: Segmenter | None = None,
                 classifier=None) -> None:
        self.config = config
        if segmenter is None and config.action.mode == "person":
            segmenter = build_segmenter(config.model)
        self.segmenter = segmenter
        if classifier is None:
            from classifier import ActionClassifier

            classifier = ActionClassifier()
        self.classifier = classifier

    # ------------------------------------------------------------------ frame loop

    def start(self, info: VideoInfo) -> None:
        action = self.config.action
        self.fps = info.fps
        self.duration = info.duration if not info.realtime else None
        self.resampler = Resampler(info.fps, action.sample_fps)
        self.rate = info.fps / self.resampler.step
        """Sampled frames per second (the source's own rate if it is within 0.5 fps)."""
        self.buffer = SampleBuffer(WINDOW)
        self.scale = min(1.0, action.max_buffer_side / max(info.width, info.height))
        self.tracker = Tracker(self.rate, self.config.tracker)
        self.timeline = ActionTimeline(hop_s=action.hop / self.rate, smoothing=action.smoothing,
                                       unsure_below=action.unsure_below)
        self.cuts = SceneCutDetector(action.scene_cut_threshold)
        self.ids = ShotIds()
        self.shot = 0
        self.window = 0
        self.people = sv.Detections.empty()
        self.now = 0.0
        page = self.config.page
        self.page = None if page is None else ActionRecorder(page, info)
        self._segments_cache: tuple[tuple[int, int], list] = ((-1, -1), [])

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        self.now = index / self.fps
        if self.page is not None:
            self.page.add(frame, index)
        if self.cuts.update(grey_thumbnail(frame)):
            self._new_shot()
        repeats = self.resampler.take(index)
        if repeats:
            boxes: dict[int, tuple] = {}
            if self.config.action.mode == "person":
                self.people = self.tracker.update(self.segmenter.predict(frame))
                if len(self.people):
                    self.people.tracker_id = np.array(
                        [self.ids.map(t) for t in self.people.tracker_id], dtype=int)
                    boxes = {int(t): tuple(b * self.scale)
                             for t, b in zip(self.people.tracker_id, self.people.xyxy,
                                             strict=True)}
                if self.page is not None:
                    self.page.see(self.now, self.people)
            stored = frame if self.scale == 1.0 else cv2.resize(
                frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
            for _ in range(repeats):
                self.buffer.add(stored, boxes, self.now, shot=self.shot)
                if self.buffer.full and (self.buffer.count - WINDOW) % self.config.action.hop == 0:
                    self._classify()
        return self._draw(frame)

    def _new_shot(self) -> None:
        """A hard cut: restart the tracker, so everyone after it gets a new id."""
        self.shot += 1
        self.timeline.add_cut(self.now)
        self.tracker.reset()
        self.ids.new_shot()
        self.people = sv.Detections.empty()

    def _classify(self) -> None:
        action = self.config.action
        frames, times = list(self.buffer.frames), list(self.buffer.times)
        shots = list(self.buffer.shots)
        start_s, end_s = times[0], times[-1]
        mid_s = (start_s + end_s) / 2
        crops = (person_boxes(self.buffer.boxes, action.min_track_samples, action.margin)
                 if action.mode == "person" else {})
        # A window across a cut: each clip only shows its own shot, the other shot's frames
        # replaced by the nearest frame of its own (see logic.shot_frames).
        views: list[tuple[str, np.ndarray, tuple | None, int]] = []
        for track_id, box in crops.items():
            shot = self.buffer.shot_of(track_id)
            clip = np.stack([crop_square(frames[i], box, CROP) for i in shot_frames(shots, shot)])
            views.append((f"#{track_id}", clip, tuple(round(v / self.scale, 1) for v in box),
                          shot))
        if not views:
            shot = main_shot(shots)
            clip = np.stack([resize_centre_crop(frames[i]) for i in shot_frames(shots, shot)])
            views.append((SCENE, clip, None, shot))
        for subject, clip, box, shot in views:
            probabilities = self.classifier.predict(clip)
            top = top_k(probabilities, self.classifier.labels, action.top_k)
            self.timeline.add(WindowResult(self.window, subject, start_s, mid_s, end_s,
                                           tuple(top), box, shot))
        self.timeline.end_window(self.window)
        self.window += 1

    # ------------------------------------------------------------------ drawing

    def _current(self) -> dict[str, Segment]:
        """Each subject's newest final segment so far: the label the video shows, with its
        mean probability up to now and whether that makes it unsure."""
        return {segment.subject: segment for segment in self._segments()}

    def _shown(self, subject: str, current: dict[str, Segment]
               ) -> tuple[str | None, tuple[int, int, int], bool]:
        """Text of ``subject``'s label on the video, its colour and whether it is unsure."""
        latest = self.timeline.latest(subject)
        if latest is None:
            return None, GREY, False
        label = latest[1]
        segment = current.get(subject)
        if segment is None or segment.label != label:   # cannot happen; be safe
            return label, label_colour(label), False
        colour = label_colour(label)
        if segment.unsure:
            colour = muted_colour(colour)
        return label_text(label, segment.mean_probability, segment.unsure), colour, segment.unsure

    def _draw(self, frame: np.ndarray) -> np.ndarray:
        scene = frame.copy()
        scale = text_scale(scene) * self.config.display.font_scale
        thickness = max(2, round(min(scene.shape[:2]) / 360))
        current = self._current()
        cards: list[tuple[str, tuple[int, int, int, int] | None]] = []
        tags: list[tuple[int, int, int, int]] = []
        if len(self.people):
            for track_id, xyxy in zip(self.people.tracker_id, self.people.xyxy, strict=True):
                subject = f"#{int(track_id)}"
                text, colour, unsure = self._shown(subject, current)
                x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
                cv2.rectangle(scene, (x1, y1), (x2, y2), BLACK, thickness + 2, cv2.LINE_AA)
                cv2.rectangle(scene, (x1, y1), (x2, y2), colour, max(1, thickness - unsure),
                              cv2.LINE_AA)
                tags.append(_box_label(scene, f"{subject} {text or '...'}", (x1, y1), colour,
                                       scale))
                cards.append((subject, (x1, y1, x2, y2)))
        newest_scene = self.timeline.newest(SCENE)
        if newest_scene is not None and newest_scene.window == self.timeline.last_window:
            cards.append((SCENE, None))

        if self.config.display.top5:
            # a card avoids every person's box and label tag except its own person's
            people = [(b, tag) for (_, b), tag in zip(cards, tags, strict=False)]
            placed: list[tuple[int, int, int, int]] = []
            for subject, box in cards:
                self._draw_card(scene, subject, box, scale, people, placed, current)
        header = (f"ResNet-3D Kinetics-400 | "
                  f"{'person crops' if self.config.action.mode == 'person' else 'whole frame'}"
                  f" | t={self.now:.1f}s")
        drawn = self.config.display.timeline and self._draw_timeline(scene, scale, header)
        if not drawn:
            _outlined(scene, header, (round(12 * scale / 0.6), scene.shape[0] - round(12 * scale)),
                      scale * 0.8)
        return scene

    def _draw_card(self, scene: np.ndarray, subject: str, box, scale: float,
                   people: list, placed: list, current: dict[str, Segment]) -> None:
        """The subject's smoothed label and its last window's top labels, on a dark card.

        A person's card goes beside their box (right, else left, else inside), where it
        covers neither another person nor another card if possible; the whole-frame card
        sits in the top-left corner.
        """
        newest = self.timeline.newest(subject)
        if newest is None:
            return
        text, title_colour, unsure = self._shown(subject, current)
        title = f"{subject}: {text or '...'}"
        if text is None or unsure:   # a muted colour is too dark on the card
            title_colour = WHITE if text is None else GREY
        small = scale * 0.6
        rows = [(f"{p * 100:3.0f}% {name}", p, label_colour(name)) for name, p in newest.top]
        lines = [title, "last window:"] + [r[0] for r in rows]
        thickness = max(1, round(small * 1.8))
        sizes = [cv2.getTextSize(t, FONT, small, thickness)[0] for t in lines]
        line_h = round(max(h for _, h in sizes) * 1.7)
        pad = round(6 * scale)
        width = max(w for w, _ in sizes) + 2 * pad
        height = line_h * len(lines) + pad
        frame_h, frame_w = scene.shape[:2]
        if box is None:
            x0, y0 = round(12 * scale / 0.6), round(12 * scale / 0.6)
        else:
            x1, y1, x2, y2 = box
            others = [r for b, tag in people if b != box for r in (b, tag)] + placed
            candidates = [(x2 + pad, y1), (x1 - pad - width, y1), (x2 - width - pad, y1 + pad),
                          (x1 + pad, y1 + pad)]
            fits = [(x, y) for x, y in candidates if 0 <= x and x + width <= frame_w]
            clear = [(x, y) for x, y in fits
                     if not any(_overlap((x, y, x + width, y + height), o) for o in others)]
            x0, y0 = (clear or fits or [(x2 + pad, y1)])[0]
            x0 = int(min(max(0, x0), frame_w - width))
            y0 = int(min(max(0, y0), frame_h - height))
        placed.append((x0, y0, x0 + width, y0 + height))
        region = scene[y0:y0 + height, x0:x0 + width]
        cv2.addWeighted(np.zeros_like(region), 0.65, region, 0.35, 0, dst=region)
        baseline = y0 + line_h - round(pad / 2)
        _text(scene, title, (x0 + pad, baseline), small, title_colour, thickness + 1)
        baseline += line_h
        _text(scene, "last window:", (x0 + pad, baseline), small, GREY, thickness)
        bar_w = width - 2 * pad
        for text, probability, colour in rows:
            baseline += line_h
            top = baseline - line_h + round(line_h * 0.3)
            cv2.rectangle(scene, (x0 + pad, top),
                          (x0 + pad + max(2, round(bar_w * probability)), baseline + 3),
                          tuple(int(c * 0.55) for c in colour), -1)
            _text(scene, text, (x0 + pad + 2, baseline), small, WHITE, thickness)

    def _segments(self) -> list[Segment]:
        """Final segments so far, recomputed only when a new window arrived."""
        if self._segments_cache[0] != (self.window, len(self.timeline.cuts_s)):
            self._segments_cache = ((self.window, len(self.timeline.cuts_s)),
                                    self.timeline.segments(final_only=True))
        return self._segments_cache[1]

    def _draw_timeline(self, scene: np.ndarray, scale: float, header: str) -> bool:
        """The strip of segments along the bottom, ``header`` and a legend on its first line,
        the scene cuts as dashed yellow lines and a white cursor at the current time.

        Subjects never on screen together share a row (see ``logic.pack_rows``); each
        subject's id starts its first segment. Unsure segments are muted and start with
        ``?``. Returns False when there is nothing to draw yet.
        """
        segments = self._segments()
        frame_h, frame_w = scene.shape[:2]
        rows = pack_rows(subject_spans(segments), self.config.display.timeline_rows)
        if not rows:
            return False
        if self.duration:
            t0, t1 = 0.0, self.duration
        else:
            t1 = max(self.now, self.config.display.live_timeline_seconds)
            t0 = t1 - self.config.display.live_timeline_seconds
        small = scale * 0.7
        thickness = max(1, round(small * 1.8))
        text_h = cv2.getTextSize("Ag", FONT, small, thickness)[0][1]
        row_h = round(text_h * 2.0)
        margin = round(text_h * 0.6)
        top = frame_h - margin - row_h * (len(rows) + 1) - margin
        region = scene[top:frame_h, :]
        cv2.addWeighted(np.zeros_like(region), 0.6, region, 0.4, 0, dst=region)
        header_y = top + margin + round(row_h * 0.7)
        _text(scene, header, (margin, header_y), small, WHITE, thickness)
        self._draw_legend(scene, header_y, text_h, small, thickness, margin)
        top += row_h
        left, right = margin, frame_w - margin

        def x_of(t: float) -> int:
            return round(left + (right - left) * (min(max(t, t0), t1) - t0) / (t1 - t0))

        first = {}
        for segment in segments:
            first.setdefault(segment.subject, segment)
        for row, subjects in enumerate(rows):
            y0 = top + margin + row * row_h
            y1 = y0 + row_h - 4
            for segment in segments:
                if segment.subject not in subjects or segment.end_s < t0:
                    continue
                xa, xb = x_of(segment.start_s), x_of(segment.end_s)
                colour = label_colour(segment.label)
                if segment.unsure:
                    colour = muted_colour(colour)
                cv2.rectangle(scene, (xa + 1, y0), (max(xa + 1, xb - 1), y1), colour, -1)
                text = ("? " if segment.unsure else "") + segment.label
                if first[segment.subject] is segment:
                    text = f"{segment.subject} {text}"
                while text and cv2.getTextSize(text, FONT, small, thickness)[0][0] > xb - xa - 6:
                    text = text[:-1]
                if len(text) >= 2:
                    blue, green, red = colour
                    ink = BLACK if 0.114 * blue + 0.587 * green + 0.299 * red > 140 else WHITE
                    _text(scene, text, (xa + 3, y1 - round((row_h - 4 - text_h) / 2)), small,
                          ink, thickness)
        dash = max(4, round(row_h / 4))
        for cut in self.timeline.cuts_s:
            if t0 <= cut <= t1:
                x = x_of(cut)
                for y in range(top + margin // 2, frame_h - margin // 2, 2 * dash):
                    cv2.line(scene, (x, y), (x, min(y + dash, frame_h - margin // 2)),
                             CUT_COLOUR, max(2, thickness), cv2.LINE_AA)
        cursor = x_of(self.now)
        cv2.line(scene, (cursor, top + margin // 2), (cursor, frame_h - margin // 2), WHITE,
                 max(2, thickness), cv2.LINE_AA)
        return True

    def _draw_legend(self, scene: np.ndarray, baseline: int, text_h: int, small: float,
                     thickness: int, margin: int) -> None:
        """Right end of the header line: what a dashed yellow line and a grey ``?`` mean."""
        unsure = f"? = below {self.config.action.unsure_below * 100:.0f}%"
        cut = "scene cut"
        frame_w = scene.shape[1]
        gap = round(text_h * 1.2)
        unsure_w = cv2.getTextSize(unsure, FONT, small, thickness)[0][0]
        cut_w = cv2.getTextSize(cut, FONT, small, thickness)[0][0]
        x = frame_w - margin - unsure_w
        _text(scene, unsure, (x, baseline), small, muted_colour(WHITE, keep=0.6), thickness)
        x -= gap + cut_w
        _text(scene, cut, (x, baseline), small, CUT_COLOUR, thickness)
        x -= round(text_h * 0.8)
        cv2.line(scene, (x, baseline - text_h), (x, baseline), CUT_COLOUR, max(2, thickness),
                 cv2.LINE_AA)

    # ------------------------------------------------------------------ results

    def segments(self) -> list:
        return self.timeline.segments()

    def table(self) -> list[dict]:
        return [segment.row() for segment in self.segments()]

    def window_table(self) -> list[dict]:
        return self.timeline.window_rows(self.config.action.top_k)

    def summary(self) -> dict:
        action = self.config.action
        calls = getattr(self.classifier, "calls", None)
        seconds = getattr(self.classifier, "seconds", None)
        segments = self.segments()
        return {
            "classifier": {
                "model": getattr(self.classifier, "name", type(self.classifier).__name__),
                "labels": len(self.classifier.labels),
                "clips_classified": calls,
                "ms_per_clip": round(1000 * seconds / calls, 1) if calls else None,
            },
            "detector": None if self.segmenter is None else {
                "weights": self.config.model.weights,
                "confidence": self.config.model.confidence,
                "device": self.segmenter.device,
            },
            "action": action.model_dump(),
            "sampled_fps": round(self.rate, 3),
            "window_seconds": round(WINDOW / self.rate, 3),
            "hop_seconds": round(action.hop / self.rate, 3),
            "windows": self.window,
            "scene_cuts_s": [round(t, 2) for t in self.timeline.cuts_s],
            "unsure": {
                "below": action.unsure_below,
                "segments": sum(s.unsure for s in segments),
                "windows": sum(s.windows for s in segments if s.unsure),
                "of_segments": len(segments),
                "of_windows": sum(s.windows for s in segments),
            },
            "subjects": main_labels(segments),
            "segments": [segment.row() for segment in segments],
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """Write the per-window top-k table and the page next to the standard outputs."""
        path = output_dir / f"{stem}_windows.csv"
        rows = self.window_table()
        if rows:
            write_table(path, rows)
        else:   # no window (video shorter than one clip): still write the header
            columns = ["time_s", "window", "subject", "shot", "start_s", "end_s"]
            for rank in range(1, self.config.action.top_k + 1):
                columns += [f"label_{rank}", f"prob_{rank}"]
            with path.open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(",".join([*columns, "smoothed", "unsure", "crop_x1", "crop_y1",
                                       "crop_x2", "crop_y2"]) + "\n")
        files = {"windows": path}
        if self.page is not None:
            files |= self.page.finish(output_dir, stem, self.segments(), self.timeline.results,
                                      self.timeline.cuts_s, self.classifier.labels,
                                      self.config.action.unsure_below)
        return files


# ---------------------------------------------------------------------- text helpers


def _overlap(a: tuple, b: tuple) -> bool:
    """Do two ``(x1, y1, x2, y2)`` rectangles overlap?"""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _text(frame: np.ndarray, text: str, origin: tuple[int, int], scale: float,
          colour: tuple[int, int, int], thickness: int) -> None:
    cv2.putText(frame, text, origin, FONT, scale, colour, thickness, cv2.LINE_AA)


def _outlined(frame: np.ndarray, text: str, origin: tuple[int, int], scale: float) -> None:
    thickness = max(1, round(scale * 2))
    cv2.putText(frame, text, origin, FONT, scale, BLACK, thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, origin, FONT, scale, WHITE, thickness, cv2.LINE_AA)


def _box_label(frame: np.ndarray, text: str, corner: tuple[int, int],
               colour: tuple[int, int, int], scale: float) -> tuple[int, int, int, int]:
    """``text`` on a filled tag just above a box's top-left corner (inside if no room).
    Returns the tag's rectangle (about: ``draw_tag`` keeps it inside the frame)."""
    thickness = max(1, round(scale * 1.6))
    (width, height), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    pad = round(5 * scale) + 1
    centre_y = corner[1] - height // 2 - pad - baseline
    if centre_y - height < 0:
        centre_y = corner[1] + height // 2 + pad
    centre_x = corner[0] + width // 2 + pad
    draw_tag(frame, text, (centre_x, centre_y), color=colour, scale=scale)
    return (centre_x - width // 2 - pad, centre_y - height // 2 - pad,
            centre_x + width // 2 + pad, centre_y + height // 2 + baseline + pad)
