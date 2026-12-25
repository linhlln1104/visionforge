"""A whole training on one recording: pose of every picture -> sets of every exercise -> page.

The decisions are in ``workout.py``, the page in ``session_page.py``. The sets are known only when
the whole recording has been seen, so this is an offline pipeline: it measures first and draws the
counter into the video afterwards.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field, model_validator
from session_page import PageMaker, SessionPage
from workout import ANGLES, FEATURES, ExerciseSet, Range, Rule, features, find_sets, pick_person

from core.annotate import draw_panel, draw_skeleton
from core.config import ProjectConfig, StrictModel
from core.models import KEYPOINTS, Segmenter, build_segmenter
from core.offline import OfflinePipeline, replay_frames
from core.runner import write_table
from core.video import VideoInfo

SKELETON = (239, 72, 150)                   # BGR, the violet of the pages
REP_COLUMNS = ("set", "exercise", "repetition", "start_s", "far_s", "end_s", "way", "side", "check")


class ExerciseRule(StrictModel):
    """One exercise, see ``workout.Rule``."""

    signal: str
    towards: Literal["low", "high"]
    swing: float = Field(gt=0)
    sides: Literal["both", "one", "alternate"] = "both"
    rest: dict[str, Range] = Field(default_factory=dict)
    far: dict[str, Range] = Field(default_factory=dict)
    most: dict[str, Range] = Field(default_factory=dict)
    still: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _known(self) -> ExerciseRule:
        unknown = {self.signal, *self.rest, *self.far, *self.most, *self.still} - set(FEATURES)
        if unknown:
            raise ValueError(f"unknown measurements {sorted(unknown)}; use {sorted(FEATURES)}")
        for name, (low, high) in [*self.rest.items(), *self.far.items(), *self.most.items()]:
            if low > high:
                raise ValueError(f"{name}: the lower limit {low} is above the upper one {high}")
        if self.sides != "both" and self.signal not in (*ANGLES, "hand"):
            raise ValueError(f"{self.signal} is not measured left and right; use sides: both")
        return self

    def rule(self) -> Rule:
        return Rule(**self.model_dump())


class SetRules(StrictModel):
    """What makes a set (``workout.find_sets``)."""

    least: int = Field(4, ge=3)
    """Fewer repetitions than this in a row are not a set."""
    pause_s: float = Field(7.0, gt=0)
    """A longer pause ends a set."""
    min_joint_confidence: float = Field(0.4, ge=0, le=1)
    analyse_fps: float = Field(15.0, gt=0)
    """Pictures looked at per second, at most."""


class WorkoutConfig(ProjectConfig):
    """``config-workout.yaml``."""

    exercises: dict[str, ExerciseRule] = Field(min_length=1)
    sets: SetRules = Field(default_factory=SetRules)
    page: SessionPage | None = None


class WorkoutPipeline(OfflinePipeline):
    def __init__(self, config: WorkoutConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)

    # ---- the first pass ----

    def start(self, info: VideoInfo) -> None:
        self.info = info
        self.every = max(1, round(info.fps / self.config.sets.analyse_fps))
        self.fps = info.fps / self.every
        self.joints: list[np.ndarray] = []
        self.frames = 0
        self.box: np.ndarray | None = None
        self.found: list[ExerciseSet] = []

    def observe(self, frame: np.ndarray, index: int, time_s: float) -> None:
        self.frames = index + 1
        if index % self.every:
            return
        people = self.segmenter.predict(frame)
        keypoints = people.data.get(KEYPOINTS) if len(people) else None
        chosen = None
        if keypoints is not None:
            chosen = pick_person(people.xyxy, people.confidence, self.box)
        if chosen is None:
            self.joints.append(np.full((17, 3), np.nan))
            return
        self.box = people.xyxy[chosen]
        self.joints.append(np.asarray(keypoints[chosen], dtype=float))

    # ---- the second pass ----

    def render(self, source: Path) -> Iterator[np.ndarray]:
        sets = self.config.sets
        joints = np.stack(self.joints)
        seen = features(joints, self.fps, sets.min_joint_confidence)
        rules = {name: rule.rule() for name, rule in self.config.exercises.items()}
        self.found = find_sets(seen, rules, self.fps, sets.least, sets.pause_s)
        page = self.config.page
        self.maker = None if page is None else PageMaker(
            page, self.info, self.every, joints, seen, rules, self.found,
            sets.min_joint_confidence)
        for index, frame in enumerate(replay_frames(source, self.frames)):
            if self.maker is not None:
                self.maker.add(frame, index)
            yield self._draw(frame, index // self.every, joints)

    def _draw(self, frame: np.ndarray, k: int, joints: np.ndarray) -> np.ndarray:
        scene = frame.copy()
        pose = np.nan_to_num(joints[k])
        draw_skeleton(scene, pose[None], colors=[SKELETON],
                      min_confidence=self.config.sets.min_joint_confidence)
        current = next((s for s in self.found if s.start <= k <= s.end + self.fps), None)
        if current is None:
            before = [s for s in self.found if s.end < k]
            title = "rest" if before else "no set yet"
            rows = [["-", "-", 0]]
            if before:
                rows = [["last", before[-1].exercise, len(before[-1].reps)]]
        else:
            done = sum(rep.end <= k for rep in current.reps)
            title = current.exercise
            rows = [["now", current.exercise, done]]
        draw_panel(scene, rows, title=title, header=["", "exercise", "reps"], anchor="top-left")
        return scene

    # ---- results ----

    def table(self) -> list[dict]:
        """One row per set."""
        rows = []
        for number, found in enumerate(self.found, 1):
            times = [(rep.end - rep.start) / self.fps for rep in found.reps]
            rows.append({
                "set": number, "exercise": found.exercise, "repetitions": len(found.reps),
                "start_s": round(found.start / self.fps, 1),
                "end_s": round(found.end / self.fps, 1),
                "seconds_per_repetition": round(float(np.median(times)), 2), "side": found.side,
                "to_check": len(found.maybe) + sum(bool(rep.odd) for rep in found.reps)})
        return rows

    def rep_rows(self) -> list[dict]:
        """One row per repetition; those not counted are at the end of their set."""
        rows = []
        for number, found in enumerate(self.found, 1):
            for n, rep in enumerate([*found.reps, *found.maybe], 1):
                counted = n <= len(found.reps)
                rows.append(dict(zip(REP_COLUMNS, (
                    number, found.exercise, n if counted else "not counted",
                    round(rep.start / self.fps, 2), round(rep.peak / self.fps, 2),
                    round(rep.end / self.fps, 2), round(rep.swing, 2), rep.side, rep.odd),
                    strict=True)))
        return rows

    def summary(self) -> dict:
        per: dict[str, dict[str, int]] = {}
        for found in self.found:
            entry = per.setdefault(found.exercise, {"sets": 0, "repetitions": 0})
            entry["sets"] += 1
            entry["repetitions"] += len(found.reps)
        return {
            "model": {"backend": self.config.model.backend, "weights": self.config.model.weights,
                      "confidence": self.config.model.confidence, "device": self.segmenter.device},
            "rules": self.config.sets.model_dump(),
            "exercises": per,
            "totals": {"sets": len(self.found),
                       "repetitions": sum(len(found.reps) for found in self.found),
                       "to_check": sum(row["to_check"] for row in self.table())},
            "person_seen_share": round(float(np.mean(
                [np.isfinite(j).any() for j in self.joints])), 3),
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        path = output_dir / f"{stem}_reps.csv"
        rows = self.rep_rows()
        if rows:
            write_table(path, rows)
        else:
            path.write_text(",".join(REP_COLUMNS) + "\n", encoding="utf-8")
        files = {"reps": path}
        if self.maker is not None:
            made = self.maker.finish(output_dir / f"{stem}_training.html")
            files["training"] = made.pop("page")
            if "video" in made:
                files["training video"] = made["video"]
        return files
