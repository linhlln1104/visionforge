"""The count sheet: every counted piece as a small picture beside the examples it was found by, the
belt under the line over time, batches, corrections and a spot check (``core/tally.py``).

All pieces of one product are about the same size at the line, so one that is much larger may be two
that touch: the page asks about it. The score is how much the piece looks like the examples.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from core.counting import LineCounter
from core.logbook import photo
from core.tally import TallyPage, TallyRecorder, cutout
from core.video import VideoInfo


def plural(word: str) -> str:
    """Good enough for the names of products: bar, box, cherry."""
    if word.endswith(("s", "x", "ch", "sh")):
        return word + "es"
    if word.endswith("y") and word[-2:-1] not in ("a", "e", "o", "u"):
        return word[:-1] + "ies"
    return word + "s"


def make_recorder(info: VideoInfo, page: TallyPage, label: str, counter: LineCounter | None,
                  min_frames: int) -> TallyRecorder:
    return TallyRecorder(info, page, {0: label}, counter, min_frames=min_frames, same_size=True,
                         score_label="Likeness")


def write_page(out: Path, recorder: TallyRecorder, label: str, objects: Iterable[int] | None,
               reference: np.ndarray | None, examples: np.ndarray) -> dict[str, Path]:
    """``objects``: the tracks that count when there is no line. ``examples``: boxes on the
    ``reference`` image."""
    caption = "shown as example" + ("s" if len(examples) > 1 else "")
    shown = [] if reference is None else [
        (caption, photo(cutout(reference, box)[0], 200)) for box in examples[:3]]
    many = plural(label)
    return recorder.write(
        out, counted=None if objects is None else dict.fromkeys(objects, 0), noun=(label, many),
        batch=f"{many.capitalize()} per batch", fields=("Product", "Batch"), shown=shown)
