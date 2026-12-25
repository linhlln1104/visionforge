"""The count sheet of a crate or a tree: every fruit that was counted as a small picture, its mark
in the moving video, a missed one added with a click, and a spot check (``core/tally.py``).

Without a line the fruit stays where it is and the camera moves (``still``): the page then carries a
fruit that a person added along with its neighbours. With a line it is the count of a conveyor.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from core.counting import LineCounter
from core.tally import TallyPage, TallyRecorder
from core.video import VideoInfo


def noun(names: Mapping[int, str]) -> tuple[str, str]:
    """One kind of fruit is called by its name; several are "fruit"."""
    if len(names) != 1:
        return "fruit", "fruit"
    name = next(iter(names.values()))
    if name.endswith("y"):
        return name, f"{name[:-1]}ies"
    return name, name + ("es" if name.endswith(("s", "x", "ch", "sh", "mango", "tomato")) else "s")


def make_recorder(info: VideoInfo, page: TallyPage, names: Mapping[int, str],
                  counter: LineCounter | None, min_frames: int) -> TallyRecorder:
    return TallyRecorder(info, page, names, counter, min_frames=min_frames, still=counter is None)


def write_page(out: Path, recorder: TallyRecorder, fruit: Mapping[int, int] | None
               ) -> dict[str, Path]:
    """``fruit``: track -> class of those that count when there is no line."""
    one, many = noun(recorder.names)
    return recorder.write(out, counted=fruit, noun=(one, many),
                          expect=f"{many.capitalize()} expected", fields=("Tree or crate",))
