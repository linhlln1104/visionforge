"""Hand gestures: palms -> 21 landmarks per hand -> gesture class -> tracked, smoothed labels,
a gesture timeline per hand and debounced commands.

The networks run in ``gesture_model.py``; every number is decided in ``logic.py``. This file
holds the config schema and decides what the output video looks like.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from gesture_model import SLUG, HandGestureModel
from logic import (
    COMMAND_COLUMNS,
    GESTURES,
    HAND_CONNECTIONS,
    RULE,
    SEGMENT_COLUMNS,
    GestureAnalytics,
    HandState,
    SceneCutDetector,
    ThumbRule,
    count_fingers,
)
from pydantic import Field, model_validator
from remote_page import RemotePage, RemoteRecorder

from core.annotate import BLACK, FONT, WHITE, PanelAnchor, draw_panel, text_scale
from core.config import ProjectConfig, StrictModel
from core.runner import write_table
from core.video import VideoInfo

# One colour per gesture (BGR), used for the skeleton, the label and the timeline.
GESTURE_COLOURS: dict[str, tuple[int, int, int]] = {
    "None": (170, 170, 170),
    "Closed_Fist": (70, 70, 230),
    "Open_Palm": (80, 200, 80),
    "Pointing_Up": (230, 220, 40),
    "Thumb_Down": (0, 140, 255),
    "Thumb_Up": (235, 150, 40),
    "Victory": (220, 90, 220),
    "ILoveYou": (0, 220, 255),
}


class HandsConfig(StrictModel):
    """How hands are found (see ``gesture_model.HandGestureModel``)."""

    mode: Literal["track", "detect"] = "track"
    """``track``: also re-run the landmark network where each hand was on the last frame
    (MediaPipe's own tracking; finds hands the palm detector misses). ``detect``: palm
    detector only, every frame on its own (faster)."""
    tiles: bool = False
    """Also run the palm detector on a left and a right square tile (crowds of small hands;
    about twice the CPU time)."""
    palm_score: float = Field(0.75, ge=0.0, le=1.0)
    """Palm detector threshold (MediaPipe's default 0.75). ``--confidence`` sets it."""
    nms_iou: float = Field(0.3, ge=0.0, le=1.0)
    landmark_score: float = Field(0.9, ge=0.0, le=1.0)
    """Landmark network's hand-presence score below which a crop is dropped. 0.9 removes
    faces and sleeves the tracker would otherwise keep following."""
    duplicate_iou: float = Field(0.5, ge=0.0, le=1.0)
    """Two hands whose landmark boxes overlap more than this are one hand."""
    mirrored: bool = False
    """True for a mirrored view (a selfie-style preview): left and right are swapped."""
    threads: int | None = Field(None, ge=1)
    """ONNX Runtime threads (default: its own choice; VISIONFORGE_ORT_THREADS overrides)."""


class ThumbRuleConfig(StrictModel):
    """The hand-written fallback for thumbs the classifier calls None (``logic.ThumbRule``)."""

    enabled: bool = True
    """Off: every label is the classifier's."""
    max_tilt_deg: float = Field(60.0, ge=0.0, le=90.0)
    """The thumb (MCP joint -> tip) must be within this angle of straight up or down."""
    min_beyond: float = Field(0.4, ge=0.0)
    """Thumb tip above (below) every point of the four long fingers by this many hand lengths
    (wrist -> middle-finger base)."""
    min_reach: float = Field(0.5, ge=0.0)
    """Thumb tip at least this many hand lengths from where a folded thumb rests."""
    max_fold: float = Field(1.2, gt=0.0)
    """A long finger is folded if its tip is at most this many times as far from the wrist as
    its middle joint."""

    def rule(self) -> ThumbRule | None:
        if not self.enabled:
            return None
        return ThumbRule(max_tilt_deg=self.max_tilt_deg, min_beyond=self.min_beyond,
                         min_reach=self.min_reach, max_fold=self.max_fold)


class GesturesConfig(StrictModel):
    smoothing_seconds: float = Field(0.3, ge=0.0)
    """Classifier probabilities are averaged per hand over this window."""
    label_margin: float = Field(0.1, ge=0.0, le=1.0)
    """A hand's label changes only when another gesture's average beats it by this much."""
    max_missed_seconds: float = Field(0.5, ge=0.0)
    """A hand keeps its number through a gap this long."""
    min_hand_seconds: float = Field(0.3, ge=0.0)
    """Hands seen for less than this (and without a command) are left out of the tables."""
    fingers: bool = True
    """Count the stretched-out fingers (rules on the landmarks; approximate)."""
    scene_cut_threshold: float | None = Field(20.0, ge=0.0)
    """Mean grey-level change (0-255, on a 64 x 36 copy) taken as a cut in an edited video:
    every hand ends there. ``null`` switches it off."""
    thumb_rule: ThumbRuleConfig = Field(default_factory=ThumbRuleConfig)
    """Where the classifier says None, a landmark rule may say Thumb_Up / Thumb_Down."""


class CommandsConfig(StrictModel):
    hold_seconds: float = Field(0.5, ge=0.0)
    """A gesture must be held this long before its command fires."""
    cooldown_seconds: float = Field(1.0, ge=0.0)
    """At least this long between two commands of the same hand."""
    map: dict[str, str] = Field(default_factory=dict)
    """Gesture -> command name. Gestures left out fire nothing."""

    @model_validator(mode="after")
    def _validate(self) -> CommandsConfig:
        unknown = sorted(set(self.map) - set(GESTURES))
        if unknown:
            raise ValueError(f"unknown gestures {unknown} in commands.map; use {list(GESTURES)}")
        return self


class DisplayConfig(StrictModel):
    timeline_seconds: float = Field(8.0, gt=0)
    """Length of the per-hand gesture timeline at the bottom of the video."""
    max_timeline_rows: int = Field(6, ge=0)
    panel: PanelAnchor = "top-left"
    command_banner_seconds: float = Field(1.5, ge=0)


class HandGesturesConfig(ProjectConfig):
    """``config.yaml`` schema. The shared ``model`` section is not used: the three networks
    are fixed (``core.qaihub`` slug ``mediapipe_hand_gesture``)."""

    hands: HandsConfig = Field(default_factory=HandsConfig)
    gestures: GesturesConfig = Field(default_factory=GesturesConfig)
    commands: CommandsConfig = Field(default_factory=CommandsConfig)
    display: DisplayConfig = Field(default_factory=DisplayConfig)
    page: RemotePage | None = None
    """Also write the remote control page, ``<stem>_remote.html`` (``remote_page.py``)."""


class HandGesturesPipeline:
    """Implements ``core.runner.FramePipeline``."""

    def __init__(self, config: HandGesturesConfig, model: HandGestureModel | None = None) -> None:
        self.config = config
        hands = config.hands
        self.model = model or HandGestureModel(
            palm_score=hands.palm_score, nms_iou=hands.nms_iou,
            landmark_score=hands.landmark_score, duplicate_iou=hands.duplicate_iou,
            threads=hands.threads)

    def start(self, info: VideoInfo) -> None:
        gestures, commands = self.config.gestures, self.config.commands
        self.fps = info.fps
        self.analytics = GestureAnalytics(
            info.fps, smoothing_seconds=gestures.smoothing_seconds,
            max_missed_seconds=gestures.max_missed_seconds,
            hold_seconds=commands.hold_seconds, cooldown_seconds=commands.cooldown_seconds,
            commands=commands.map, mirrored=self.config.hands.mirrored,
            min_hand_seconds=gestures.min_hand_seconds, label_margin=gestures.label_margin,
            thumb_rule=gestures.thumb_rule.rule())
        self.cuts = SceneCutDetector(gestures.scene_cut_threshold)
        self.previous = []
        self.count_rows: list[dict] = []
        self.last_seen: dict[int, int] = {}
        self.frames = 0
        self.remote = RemoteRecorder(self.config.page, info) if self.config.page else None

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36),
                           interpolation=cv2.INTER_AREA)
        if self.cuts.update(small):
            # New shot: every hand found from here on is a new hand. The old hands' regions
            # are still searched (as MediaPipe would), but a hand found there must pass the
            # landmark score like any other and gets a new number.
            self.analytics.scene_cut(index)
        previous = self.previous if self.config.hands.mode == "track" else []
        hands, _ = self.model.find_hands(rgb, previous, tiles=self.config.hands.tiles)
        self.previous = hands
        fingers = ([count_fingers(h.landmarks) for h in hands] if self.config.gestures.fingers
                   else None)
        states = self.analytics.update(hands, index, fingers)
        for state in states:
            self.last_seen[state.hand] = index
        self.frames += 1
        self._count(states, index)
        if self.remote is not None:
            self.remote.add(frame, index, [hand.landmarks for hand in hands], states,
                            self.analytics.commands.hold_frames)

        scene = frame.copy()
        for hand, state in zip(hands, states, strict=True):
            self._draw_hand(scene, hand.landmarks, state)
        self._draw_panel(scene, states, index)
        self._draw_timeline(scene, index)
        self._draw_commands(scene, index)
        return scene

    def _count(self, states: list[HandState], index: int) -> None:
        row = {"time_s": round(index / self.fps, 3), "frame": index, "hands": len(states)}
        for gesture in GESTURES:
            row[gesture] = sum(s.label == gesture for s in states)
        row["by_rule"] = sum(s.source == RULE for s in states)
        row["commands"] = sum(s.command is not None for s in states)
        self.count_rows.append(row)

    # ------------------------------------------------------------------ drawing

    def _draw_hand(self, scene: np.ndarray, landmarks: np.ndarray, state: HandState) -> None:
        colour = GESTURE_COLOURS[state.label]
        points = np.rint(landmarks[:, :2]).astype(int)
        size = float(max(np.ptp(points[:, 0]), np.ptp(points[:, 1]), 1))
        thickness = int(np.clip(size / 45, 1, 4))
        for a, b in HAND_CONNECTIONS:
            cv2.line(scene, tuple(points[a]), tuple(points[b]), BLACK, thickness + 2, cv2.LINE_AA)
            cv2.line(scene, tuple(points[a]), tuple(points[b]), colour, thickness, cv2.LINE_AA)
        for point in points:
            cv2.circle(scene, tuple(point), thickness + 1, WHITE, -1, cv2.LINE_AA)

        scale = text_scale(scene) * 0.75
        label_scale = text_scale(scene)          # as large as the panel: readable in the GIF
        # A label from the thumb rule says so instead of a score (see logic.ThumbRule).
        tail = "(rule)" if state.source == RULE else f"{state.score:.2f}"
        text = f"#{state.hand} {state.side} {state.label} {tail}"
        x1, y1 = int(points[:, 0].min()), int(points[:, 1].min())
        _label(scene, text, (x1, y1 - 6), colour, label_scale)
        if state.fingers is not None:
            wrist = points[0]
            _badge(scene, str(state.fingers), (int(wrist[0]), int(wrist[1]) + 4), scale)

    def _draw_panel(self, scene: np.ndarray, states: list[HandState], index: int) -> None:
        events = self.analytics.commands.events
        rows = []
        for gesture in GESTURES:
            now = sum(s.label == gesture for s in states)
            fired = sum(e.gesture == gesture for e in events)
            if now or fired:
                rows.append([gesture, now, fired, self.config.commands.map.get(gesture, "-")])
        if not rows:
            rows = [["-", 0, 0, "-"]]
        title = f"t={index / self.fps:.1f}s  hands {len(states)}  commands {len(events)}"
        draw_panel(scene, rows, title=title, header=["gesture", "now", "cmds", "command"],
                   anchor=self.config.display.panel)

    def _draw_timeline(self, scene: np.ndarray, index: int) -> None:
        """One bar per recently seen hand: its gestures over the last few seconds."""
        display = self.config.display
        if display.max_timeline_rows == 0:
            return
        window = round(display.timeline_seconds * self.fps)
        since = index - window
        cuts = self.analytics.scene_cuts
        shot_start = max(since, cuts[-1] if cuts else since)   # only hands of this shot
        recent = sorted((h for h, last in self.last_seen.items() if last >= shot_start),
                        key=lambda h: -self.last_seen[h])[: display.max_timeline_rows]
        if not recent:
            return
        recent.sort()
        height, width = scene.shape[:2]
        scale = text_scale(scene) * 0.85
        row_h = max(12, round(height / 28))
        label_w = round(height / 9)
        bar_w = round(width * 0.4)
        pad = 8
        x0 = pad
        y0 = height - pad - row_h * len(recent) - row_h      # one row for the time axis
        panel = scene[y0 - pad:height - pad + 2, x0 - 4:x0 + label_w + bar_w + 8]
        cv2.addWeighted(np.zeros_like(panel), 0.6, panel, 0.4, 0, dst=panel)
        bar_x = x0 + label_w
        for row, hand in enumerate(recent):
            y = y0 + row * row_h
            side = self.analytics.side(hand)
            cv2.putText(scene, f"#{hand} {side}", (x0, y + row_h - 6), FONT, scale, WHITE,
                        1, cv2.LINE_AA)
            cv2.rectangle(scene, (bar_x, y + 3), (bar_x + bar_w, y + row_h - 3), (60, 60, 60), -1)
            for segment in self.analytics.timeline.recent(hand, since):
                start = max(segment.start, since)
                a = bar_x + round((start - since) / window * bar_w)
                b = bar_x + round((segment.end + 1 - since) / window * bar_w)
                cv2.rectangle(scene, (a, y + 3), (max(a + 1, b), y + row_h - 3),
                              GESTURE_COLOURS[segment.gesture], -1)
        axis_y = y0 + len(recent) * row_h + row_h - 6
        cv2.putText(scene, f"-{display.timeline_seconds:g}s", (bar_x, axis_y), FONT, scale,
                    WHITE, 1, cv2.LINE_AA)
        (now_w, _), _ = cv2.getTextSize("now", FONT, scale, 1)
        cv2.putText(scene, "now", (bar_x + bar_w - now_w, axis_y), FONT, scale, WHITE, 1,
                    cv2.LINE_AA)

    def _draw_commands(self, scene: np.ndarray, index: int) -> None:
        """The commands fired in the last moment, as a banner at the top right."""
        keep = round(self.config.display.command_banner_seconds * self.fps)
        recent = [e for e in self.analytics.commands.events if index - e.frame < keep][-4:]
        if not recent:
            return
        scale = text_scale(scene) * 0.9
        width = scene.shape[1]
        y = 12
        for event in reversed(recent):
            rule = " (rule)" if event.source == RULE else ""
            text = f"#{event.hand} {event.gesture}{rule} -> {event.command}"
            (w, h), base = cv2.getTextSize(text, FONT, scale, 2)
            x = width - w - 24
            colour = GESTURE_COLOURS[event.gesture]
            cv2.rectangle(scene, (x - 8, y), (x + w + 8, y + h + base + 12), colour, -1)
            cv2.putText(scene, text, (x, y + h + 6), FONT, scale, _text_colour(colour), 2,
                        cv2.LINE_AA)
            y += h + base + 18

    # ------------------------------------------------------------------ results

    def table(self) -> list[dict]:
        return self.analytics.gesture_table()

    def summary(self) -> dict:
        hands, commands = self.config.hands, self.config.commands
        hand_rows = self.analytics.hand_rows()
        return {
            "model": {
                "qaihub_slug": SLUG,
                "parts": ["palm_detector", "hand_landmark_detector",
                          "canned_gesture_classifier"],
                "device": self.model.device,
                **hands.model_dump(),
            },
            "gestures": self.config.gestures.model_dump(),
            "commands_config": commands.model_dump(),
            "hands_found": len(hand_rows),
            "scene_cuts_s": [round(i / self.fps, 2) for i in self.analytics.scene_cuts],
            "commands_fired": len(self.analytics.commands.events),
            "per_gesture": self.analytics.gesture_table(),
            "hands": hand_rows,
            "commands": self.analytics.command_rows(),
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """Gesture segments, commands and per-frame counts next to the standard outputs."""
        files = {
            "gestures": (output_dir / f"{stem}_gestures.csv", self.analytics.segment_rows(),
                         SEGMENT_COLUMNS),
            "commands": (output_dir / f"{stem}_commands.csv", self.analytics.command_rows(),
                         COMMAND_COLUMNS),
            "counts": (output_dir / f"{stem}_counts.csv", self.count_rows,
                       ("time_s", "frame", "hands", *GESTURES, "by_rule", "commands")),
        }
        for path, rows, columns in files.values():
            if rows:
                write_table(path, rows)
            else:  # still write the header, so the file always has the same shape
                with open(path, "w", encoding="utf-8", newline="\n") as handle:
                    handle.write(",".join(columns) + "\n")
        paths = {label: path for label, (path, _, _) in files.items()}
        if self.remote is not None:
            paths |= self.remote.write(
                output_dir / f"{stem}_remote.html", self.config.commands,
                self.analytics.scene_cuts, self.analytics.commands.events)
        return paths


def _text_colour(colour: tuple[int, int, int]) -> tuple[int, int, int]:
    blue, green, red = colour
    return BLACK if 0.114 * blue + 0.587 * green + 0.299 * red > 140 else WHITE


def _label(scene: np.ndarray, text: str, origin: tuple[int, int],
           colour: tuple[int, int, int], scale: float) -> None:
    """Text on a filled box of ``colour`` whose bottom-left is at ``origin`` (kept inside)."""
    (w, h), base = cv2.getTextSize(text, FONT, scale, 1)
    height, width = scene.shape[:2]
    x = min(max(0, origin[0]), max(0, width - w - 6))
    y = min(max(h + base + 4, origin[1]), height - 2)
    cv2.rectangle(scene, (x, y - h - base - 4), (x + w + 6, y), colour, -1)
    cv2.putText(scene, text, (x + 3, y - base - 1), FONT, scale, _text_colour(colour), 1,
                cv2.LINE_AA)


def _badge(scene: np.ndarray, text: str, centre: tuple[int, int], scale: float) -> None:
    """A small dark disc with white text (the approximate finger count)."""
    (w, h), _ = cv2.getTextSize(text, FONT, scale, 1)
    radius = max(w, h) // 2 + 5
    height, width = scene.shape[:2]
    cx = min(max(radius, centre[0]), width - radius - 1)
    cy = min(max(radius, centre[1] + radius), height - radius - 1)
    cv2.circle(scene, (cx, cy), radius, (40, 40, 40), -1, cv2.LINE_AA)
    cv2.circle(scene, (cx, cy), radius, WHITE, 1, cv2.LINE_AA)
    cv2.putText(scene, text, (cx - w // 2, cy + h // 2), FONT, scale, WHITE, 1, cv2.LINE_AA)

