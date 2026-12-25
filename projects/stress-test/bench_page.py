"""The decision bench of the stress test: is this camera's picture good enough
(``core/bench.py``).

Every level of every degradation is an option, the undamaged picture is the one they are held
against, and each degradation is a row of the grid. A run hands over a :class:`Part`: the small
video, the boxes and the pictures of its levels, without the model. ``write_page`` puts the parts
of one or more runs together, so a benchmark over all clips needs no more memory than one run.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from logic import DEGRADATIONS, axis_label

from core.bench import (
    BenchPage,
    Condition,
    Event,
    Option,
    Outcome,
    Recorder,
    Scene,
    around,
    jpeg,
    write_bench,
)
from core.video import VideoInfo

if TYPE_CHECKING:
    from pipeline import LevelRun, StressTestPipeline

CLEAN = "clean"
WORDS = {
    "blur": ("Out of focus", "Blur in pixels at 720 lines: a soft or dirty lens."),
    "lowlight": ("Dark", "Share of the clip's light, gained back up with the noise that brings."),
    "noise": ("Noise", "Noise alone, in steps of 256."),
    "resolution": ("Fewer lines", "A camera or stream with fewer lines, scaled back up."),
    "jpeg": ("Compression", "JPEG quality of every picture: a stand-in for a low bitrate."),
    "framerate": ("Fewer pictures", "The counter gets one picture in 2, in 3, ..."),
}
LOOK_WIDTH, CLOSE_WIDTH, CROP_WIDTH = 480, 320, 256


def option_id(degradation: str, value: float) -> str:
    return f"{degradation}/{value:g}"


def level_name(degradation: str, value: float) -> str:
    """The short name in the grid: ``4 px``, ``1/64 light``, ``240 lines``, ``1 in 5``."""
    number = axis_label(degradation, value)
    return {"blur": f"{number} px", "lowlight": f"{number} light", "noise": f"noise {number}",
            "resolution": f"{number} lines", "jpeg": f"quality {value:g}",
            "framerate": f"1 in {value:g}"}[degradation]


class LevelRecorder(Recorder):
    """Keeps, while the clip runs, the boxes of every level, one picture of what each level got,
    whole and close up (all of the first crossing), and a part of the picture around every
    crossing: what the counter saw where the undamaged run, or the level itself, counted."""

    def __init__(self, page: BenchPage, info: VideoInfo, runs: Sequence[LevelRun]) -> None:
        super().__init__(page, info)
        self.runs = list(runs)
        self.rows: dict[LevelRun, list[np.ndarray]] = {run: [] for run in runs}
        self.crops: dict[LevelRun, dict[tuple[int, int], bytes]] = {run: {} for run in runs}
        self.looks: dict[LevelRun, bytes] = {}
        self.closes: dict[LevelRun, bytes] = {}
        self._got: dict[LevelRun, np.ndarray] = {}
        self._counted = dict.fromkeys(runs, 0)

    def see(self, frame: np.ndarray, index: int, pictures: Mapping[LevelRun, np.ndarray]) -> None:
        """After every level has seen ``frame``. ``pictures``: what each one got; a level that
        got none at this frame still has its last one."""
        self._got.update(pictures)
        clean = self.runs[0]
        first = None
        for run in pictures:
            tracked = run.latest
            if len(tracked):
                self.rows[run].append(np.column_stack(
                    [np.full(len(tracked), index), tracked.tracker_id, tracked.xyxy]))
            events = run.counter.events[self._counted[run]:]
            self._counted[run] += len(events)
            for event in events:
                box = tracked.xyxy[tracked.tracker_id == event.tracker_id][:1]
                if not len(box):
                    continue
                key = (event.frame_index, event.tracker_id)
                if run is clean and first is None:
                    first = box[0]
                for other in (self.runs[1:] if run is clean else [run]):
                    self.crops[other][key] = self._crop(other, box[0])
        counting = first is not None
        if not self.looks or (counting and not self.told):
            self.looks = {run: jpeg(picture, LOOK_WIDTH) for run, picture in self._got.items()}
            if counting:
                self.closes = {run: self._crop(run, first, CLOSE_WIDTH) for run in self._got}
        self.add(frame, index, telling=counting)

    def _crop(self, run: LevelRun, box: np.ndarray, width: int = CROP_WIDTH) -> bytes:
        left, top, right, bottom = around(box, self.info.width, self.info.height)
        return jpeg(self._got[run][top:bottom, left:right], width, 68)

    def boxes(self, run: LevelRun) -> np.ndarray:
        rows = self.rows[run]
        return np.concatenate(rows) if rows else np.zeros((0, 6))


@dataclass
class Part:
    """One clip under one degradation, ready for the page."""

    scene: Scene
    condition: Condition
    options: list[Option]


def part(pipeline: StressTestPipeline) -> Part:
    """What a finished run adds to the page. With several seeds the first one is shown, and the
    counts of all of them as a range."""
    config, page, recorder = pipeline.config, pipeline.config.page, pipeline.bench
    name = config.clip if config.clip in page.scenes else config.source.stem
    spec, outcomes = pipeline.spec, {}
    label, about = WORDS[spec.name]
    options, levels = [Option(CLEAN, "Undamaged", note="the clip as it is")], []
    rows = pipeline.results()["levels"]
    for run, row in zip(pipeline.runs, rows, strict=True):
        if not run.clean and run.seed != pipeline.seeds[0]:
            continue
        key = CLEAN if run.clean else option_id(spec.name, run.value)
        changed = {(e["frame_index"], e["tracker_id"]) for e in [*row["lost"], *row["appeared"]]}
        repeats = [r["count"] for r in rows if not r["clean"] and r["value"] == run.value]
        facts = {"Found in a picture": f"{row['detections_per_frame']:g} on average",
                 "Mean score": row["mean_confidence"], "Ids given": row["ids"]}
        outcomes[key] = Outcome(
            row["count"], {"in": row["in"], "out": row["out"]},
            events=[Event(e["frame_index"], e["tracker_id"], e["direction"])
                    for e in row["events"]],
            tracks=recorder.boxes(run), step=run.step,
            spread=(min(repeats), max(repeats)) if len(repeats) > 1 else None,
            facts={label: str(value) for label, value in facts.items() if value is not None},
            look=b"" if run.clean else recorder.looks.get(run, b""),
            close=recorder.closes.get(run, b""),
            looks={key: crop for key, crop in recorder.crops[run].items() if key in changed})
        if not run.clean:
            short = level_name(spec.name, run.value)
            options.append(Option(key, short, short=f"{label} {short}"))
            levels.append((key, short))
    truth = config.truth
    scene = recorder.scene(
        name, page.text(name), outcomes, tolerance=config.event_tolerance_seconds,
        truth=None if truth is None else truth.count,
        truth_source="" if truth is None else truth.source, lines=[pipeline.line])
    return Part(scene, Condition(spec.name, label, levels, about), options)


def together(parts: Sequence[Part]) -> tuple[list[Option], list[Scene], list[Condition]]:
    """One scene per clip with every level that ran on it, one row per degradation."""
    options: dict[str, Option] = {}
    scenes: dict[str, Scene] = {}
    levels: dict[str, dict[str, str]] = {}
    conditions: dict[str, Condition] = {}
    for item in parts:
        for option in item.options:
            options.setdefault(option.id, option)
        known = scenes.get(item.scene.id)
        scenes[item.scene.id] = item.scene if known is None else replace(
            known, outcomes={**item.scene.outcomes, **known.outcomes})
        conditions.setdefault(item.condition.name, item.condition)
        levels.setdefault(item.condition.name, {}).update(item.condition.levels)
    rows = []
    for name in (name for name in DEGRADATIONS if name in conditions):
        # Mild to severe also when the runs had different levels.
        mild_first = sorted(levels[name].items(), key=lambda level: abs(
            float(level[0].split("/", 1)[1]) - DEGRADATIONS[name].clean))
        rows.append(replace(conditions[name], levels=mild_first))
    return list(options.values()), list(scenes.values()), rows


def write_page(out: Path, page: BenchPage, parts: Sequence[Part]) -> dict[str, Path]:
    """The page over the parts of one or more runs."""
    options, scenes, conditions = together(parts)
    return write_bench(out, page, options, [], scenes, conditions, CLEAN)
