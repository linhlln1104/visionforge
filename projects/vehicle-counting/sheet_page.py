"""The count sheet: every vehicle that crossed the line as a small picture, the line over time, the
doubtful ones first, corrections and a spot check (``core/tally.py``).

The shared recorder already notes what matters on a road: two vehicles on the line at once, a track
that was lost there, a class the model was not sure of. Nothing is decided here.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from core.counting import LineCounter
from core.tally import TallyPage, TallyRecorder
from core.video import VideoInfo


def make_recorder(info: VideoInfo, page: TallyPage, names: Mapping[int, str],
                  counter: LineCounter) -> TallyRecorder:
    return TallyRecorder(info, page, names, counter)


def write_page(out: Path, recorder: TallyRecorder) -> dict[str, Path]:
    return recorder.write(out, noun=("vehicle", "vehicles"), fields=("Place",))
