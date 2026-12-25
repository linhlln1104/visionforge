"""The decision bench of the model comparison: which size to take, and why (``core/bench.py``).

Every model is an option, every clip a scene. What the run measured goes in as it is: the counts
with their events, the ids, the tracked boxes. Times are different: a run on a busy machine says
little about speed, so the page shows the published figures of the ``page:`` section, each with
where it was measured, and the times of the run itself only with ``run_times``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from logic import TrackTable, model_size

from core.bench import BenchPage, Event, Measure, Option, Outcome, Scene, write_bench

if TYPE_CHECKING:
    from pipeline import ModelComparisonPipeline

MEASURES = [
    Measure("breaks", "Broken ids", digits=0, total="sum",
            source="Probable breaks: a new id appears within 1 s where a lost one would be"),
    Measure("mb", "Download", "MB", source="Size of the weights file"),
]
RUN_TIME = Measure("run_ms", "Time in this run", "ms",
                   source="Median time of the model call in this run. The load of the machine is "
                          "not known")


class ModelBench(BenchPage):
    """The ``page:`` section."""

    run_times: bool = False
    """Also show the times of this run. Only on a machine that does nothing else."""

    def other_video(self, note: str = "") -> ModelBench:
        """No published figure holds for another recording: the times of the run are all there
        is."""
        return super().other_video(note).model_copy(update={"run_times": True})


def option_id(weights: str) -> str:
    """``yolo26s-seg.pt`` -> ``s``; another checkpoint keeps its name."""
    return model_size(weights) or weights


def boxes(table: TrackTable) -> np.ndarray:
    """Every tracked box as a row: frame, id, corners."""
    rows = [np.column_stack([track[:, 0], np.full(len(track), number), track[:, 1:5]])
            for number, track in table.tracks().items()]
    return np.concatenate(rows) if rows else np.zeros((0, 6))


def events(counted: Sequence[dict], tracks: np.ndarray) -> list[Event]:
    """What a model counted. A movement can have several linked ids: the one that is in the
    picture at that moment is shown."""
    result = []
    for event in counted:
        frame, number = event["frame_index"], event["tracker_id"]
        here = set(tracks[tracks[:, 0] == frame][:, 1].astype(int))
        linked = [i for i in event.get("tracker_ids", []) if i in here]
        result.append(Event(frame, linked[-1] if linked else number, event["direction"]))
    return result


def options(pipeline: ModelComparisonPipeline) -> list[Option]:
    """Every model that ran, in the order of the command line."""
    names = [(run, run.label.split("(")[-1].rstrip(")")) for run in pipeline.runs]
    return [Option(option_id(run.weights), name.capitalize(), note=run.weights)
            for run, name in names]


def scene(pipeline: ModelComparisonPipeline) -> Scene:
    """One clip with what every model did on it."""
    config, page = pipeline.config, pipeline.config.page
    name = config.clip if config.clip in page.scenes else config.source.stem
    outcomes = {}
    for result in pipeline.results():
        run = result["run"]
        key = option_id(run.weights)
        tracks = boxes(run.keeper.table)
        values, sources = page.published_values(name, key)
        values["breaks"] = result["breaks"]
        if result["weights_mb"] is not None:
            values["mb"] = result["weights_mb"]
        if page.run_times and result["timing"]["model"]["median_ms"] is not None:
            values["run_ms"] = result["timing"]["model"]["median_ms"]
        detections = result["detections"]
        facts = {"Found in a picture": f"{detections['per_frame_mean']} on average",
                 "Middle score": detections["score_median"], "Ids given": result["ids"],
                 "Ids under half a second": result["short_ids"]}
        outcomes[key] = Outcome(
            result["count"], result["directions"], values, sources,
            events(result["events"], tracks), tracks,
            facts={label: str(value) for label, value in facts.items() if value is not None})
    truth = config.truth
    return pipeline.bench.scene(
        name, page.text(name), outcomes, tolerance=config.measures.event_tolerance_seconds,
        truth=None if truth is None else truth.count,
        truth_source="" if truth is None else truth.source,
        lines=[pipeline.line] if pipeline.line is not None else [],
        areas=[gate.tolist() for gate in pipeline.gates])


def share(pipeline: ModelComparisonPipeline) -> tuple[list[Option], Scene]:
    """What a finished run adds to the page: after this its models can go."""
    return options(pipeline), scene(pipeline)


def write_page(out: Path, page: ModelBench, shares: Sequence[tuple[list[Option], Scene]]
               ) -> dict[str, Path]:
    """The page over one or more runs with the same models."""
    measures = [*page.published_measures(), *MEASURES, *([RUN_TIME] if page.run_times else [])]
    found = {option.id: option for several, _ in shares for option in several}
    return write_bench(out, page, list(found.values()), measures, [one for _, one in shares])
