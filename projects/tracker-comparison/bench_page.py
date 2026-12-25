"""The decision bench of the tracker comparison: which tracker to take, and why
(``core/bench.py``).

Every tracker with every settings is an option, every clip a scene. All of them got the same
boxes from the detector, so two of them side by side differ only in what the tracker did. The
trackers' own times come from the figures published in the README; those of the run itself are
shown with ``run_times``, for a machine that does nothing else.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from logic import CountKeeper, anchor_points, gate_index

from core.bench import BenchPage, Event, Measure, Option, Outcome, Scene, write_bench

if TYPE_CHECKING:
    from pipeline import TrackerComparisonPipeline

MEASURES = [
    Measure("breaks", "Broken ids", digits=0, total="sum",
            source="Probable breaks: a new id appears within 1 s where a lost one would be"),
    Measure("ids", "Ids given", digits=0, total="sum",
            source="Different ids in the whole recording, short ones too"),
]
RUN_TIME = Measure("run_ms", "Time in this run", "ms",
                   source="Mean time of the tracker alone, per picture, in this run. The load of "
                          "the machine is not known")


class TrackerBench(BenchPage):
    """The ``page:`` section."""

    run_times: bool = False
    """Also show the times of this run. Only on a machine that does nothing else."""

    def other_video(self, note: str = "") -> TrackerBench:
        """No published figure holds for another recording: the times of the run are all there
        is."""
        return super().other_video(note).model_copy(update={"run_times": True})


def option_id(kind: str, settings: str) -> str:
    return f"{kind}/{settings}"


def boxes(keeper: CountKeeper) -> np.ndarray:
    """Every tracked box as a row: frame, id, corners."""
    rows = [np.column_stack([track[:, 0], np.full(len(track), number), track[:, 1:5]])
            for number, track in keeper.table.tracks().items()]
    return np.concatenate(rows) if rows else np.zeros((0, 6))


def arrival(gate_per_box: Sequence[int], frames: Sequence[float], min_frames: int) -> int:
    """The frame in which a track reached the last gate it visited (``logic.gate_visits``)."""
    last_gate, reached, start = -1, 0, 0
    for index in range(1, len(gate_per_box) + 1):
        if index < len(gate_per_box) and gate_per_box[index] == gate_per_box[start]:
            continue
        gate = gate_per_box[start]
        if gate >= 0 and index - start >= min_frames and gate != last_gate:
            last_gate, reached = gate, start
        start = index
    return int(frames[reached])


def events(keeper: CountKeeper, gate_names: Sequence[str]) -> list[Event]:
    """What a tracker counted, with the moment. A movement counts when the vehicle reaches its
    last gate, an object without a line or gates when its id is old enough."""
    if keeper.kind == "line":
        return [Event(e["frame_index"], e["tracker_id"], e["direction"]) for e in keeper.events()]
    result = []
    for event in keeper.events():
        number = event["tracker_id"]
        track = keeper.table.track(number)
        if keeper.kind == "distinct":
            result.append(Event(int(track[keeper.distinct_min_frames - 1, 0]), number))
            continue
        points = anchor_points(track[:, 1:5], keeper.gate_anchor)
        gates = [gate_index(point, keeper.gates) for point in points]
        result.append(Event(
            arrival(gates, track[:, 0], keeper.gate_min_frames), number,
            f"{gate_names[event['origin']]}->{gate_names[event['destination']]}"))
    return result


def options(pipeline: TrackerComparisonPipeline) -> list[Option]:
    """Every tracker with every settings, in the order of the command line."""
    several = len(pipeline.config.settings) > 1
    result = []
    for run in pipeline.runs:
        label = f"{run.label}, {run.settings}" if several else run.label
        note = ("the settings of the clip's own project" if run.settings == "matched"
                else "the library's own settings")
        result.append(Option(option_id(run.kind, run.settings), label,
                             short=label.replace(",", ""), note=note))
    return result


def scene(pipeline: TrackerComparisonPipeline) -> Scene:
    """One clip with what every tracker did on it."""
    config, page = pipeline.config, pipeline.config.page
    name = config.clip if config.clip in page.scenes else config.source.stem
    gate_names = [gate.name for gate in config.count.gates or []]
    outcomes = {}
    for result in pipeline.results():
        run = result["run"]
        key = option_id(run.kind, run.settings)
        values, sources = page.published_values(name, key)
        values |= {"breaks": len(result["breaks"]), "ids": result["ids"]}
        if page.run_times and result["timing"]["mean_ms"] is not None:
            values["run_ms"] = result["timing"]["mean_ms"]
        length = result["track_seconds"]["median"]
        facts = {"An id lives": "" if length is None else f"{length} s in the middle",
                 "Ids under half a second": result["short_ids"],
                 "Ids that start inside the picture": result["mid_starts"]}
        counted = events(run.keeper, gate_names)
        parts = result["directions"] or {}
        if not parts:
            for event in counted:
                if event.kind:
                    parts[event.kind] = parts.get(event.kind, 0) + 1
        outcomes[key] = Outcome(
            result["count"], parts, values, sources, counted, boxes(run.keeper),
            facts={label: str(value) for label, value in facts.items() if value != ""})
    truth = config.truth
    return pipeline.bench.scene(
        name, page.text(name), outcomes, tolerance=config.measures.event_tolerance_seconds,
        truth=None if truth is None else truth.count,
        truth_source="" if truth is None else truth.source,
        by_place=config.count.kind == "distinct",
        lines=[pipeline.line] if pipeline.line is not None else [],
        areas=[gate.tolist() for gate in pipeline.gates])


def share(pipeline: TrackerComparisonPipeline) -> tuple[list[Option], Scene]:
    """What a finished run adds to the page: after this its model can go."""
    return options(pipeline), scene(pipeline)


def write_page(out: Path, page: TrackerBench, shares: Sequence[tuple[list[Option], Scene]]
               ) -> dict[str, Path]:
    """The page over one or more runs with the same trackers."""
    measures = [*page.published_measures(), *MEASURES, *([RUN_TIME] if page.run_times else [])]
    found = {option.id: option for several, _ in shares for option in several}
    return write_bench(out, page, list(found.values()), measures, [one for _, one in shares])
