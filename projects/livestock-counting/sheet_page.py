"""The count sheet of a passing: every animal that crossed the line as a small picture, the line
over time, how many are missing of those expected, corrections and a spot check
(``core/tally.py``).

Animals walk side by side, so the doubts that matter are two on the line at once and one that was
lost just before it; the shared recorder notes both. Without a line the different animals seen are
listed, an estimate that id switches inflate.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from core.counting import LineCounter
from core.tally import TallyPage, TallyRecorder
from core.video import VideoInfo

MANY = {"sheep": "sheep"}


def noun(names: Mapping[int, str]) -> tuple[str, str]:
    """One kind of animal is called by its name, several are animals."""
    if len(names) != 1:
        return "animal", "animals"
    name = next(iter(names.values()))
    return name, MANY.get(name, f"{name}s")


def make_recorder(info: VideoInfo, page: TallyPage, names: Mapping[int, str],
                  counter: LineCounter | None, min_frames: int) -> TallyRecorder:
    return TallyRecorder(info, page, names, counter, min_frames=min_frames)


def write_page(out: Path, recorder: TallyRecorder, animals: Mapping[int, int] | None
               ) -> dict[str, Path]:
    """``animals``: track -> class of those that count when there is no line."""
    one, many = noun(recorder.names)
    return recorder.write(out, counted=animals, noun=(one, many),
                          expect=f"{many.capitalize()} expected", fields=("Gate", "From", "To"))
