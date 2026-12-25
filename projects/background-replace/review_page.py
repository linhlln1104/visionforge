"""The check of a cut-out: before and after on the same frame, the matte, the cut-out on another
background chosen in the page, and the seconds in which the outline was restless
(``core/review_table.py``).

The doubts come from the numbers of ``<name>_frames.csv``: the outline jumps although the picture
stands still, an object in the hands joins or leaves, the subject is lost. A hand that is cut off
the same way on every frame moves nothing and is not in the list; the page says so and lets a
person mark such a moment themselves. The list is saved as a table with the times, for whoever
repairs the matte.
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from logic import FrameStats

from core.logbook import Curve, photo
from core.review_table import (
    Answer,
    Backdrop,
    LayerClip,
    Mask,
    Masks,
    ReviewPage,
    Stretch,
    View,
    run_command,
    write_review,
)

JUMP_TIMES, JUMP_PX = 4.0, 0.5
"""The outline jumps when it moves this many times more than usual (the median of the video) where
the picture stands still, and at least this many pixels."""
JOIN_S = 0.5
"""Doubts this close in time are one stretch to look at."""


@dataclass
class Doubt:
    """What happened between ``first`` and ``last`` (positions in the list of frames)."""

    first: int
    last: int
    jumps: dict[int, float] = field(default_factory=dict)
    objects: list[tuple[int, str, bool]] = field(default_factory=list)
    """``(position, name, joined)``; ``False``: it left."""
    lost: int = 0
    people: bool = False

    def reason(self) -> str:
        parts = []
        for name in dict.fromkeys(name for _, name, _ in self.objects):
            joined = [j for _, other, j in self.objects if other == name]
            if len(joined) > 2:
                parts.append(f"the {name} comes and goes ({len(joined)} changes)")
            elif len(joined) == 2:
                parts.append(f"the {name} comes and goes" if joined[0] else
                             f"the {name} is missing for a while")
            else:
                parts.append(f"the {name} {'joins' if joined[0] else 'leaves'}")
        if self.jumps:
            times = f"{len(self.jumps)} times, up to" if len(self.jumps) > 1 else "by"
            parts.append(f"the outline jumps {times} {max(self.jumps.values()):.1f} px")
        if self.lost:
            parts.append(f"nobody found on {self.lost} frame{'s' if self.lost > 1 else ''}")
        elif self.people:
            parts.append("the number of people changes")
        return "; ".join(parts)

    def moments(self) -> list[tuple[int, str]]:
        found = {}
        for n, name, joined in self.objects:
            found.setdefault(n, []).append(f"{name} {'in' if joined else 'out'}")
        for n, pixels in self.jumps.items():
            found.setdefault(n, []).append(f"{pixels:.1f} px")
        return [(n, ", ".join(labels)) for n, labels in sorted(found.items())]


def jump_level(stats: Sequence[FrameStats]) -> float:
    measured = [s.flicker for s in stats if s.flicker is not None]
    return max(JUMP_PX, JUMP_TIMES * statistics.median(measured)) if measured else JUMP_PX


def doubts(stats: Sequence[FrameStats], fps: float) -> list[Doubt]:
    level = jump_level(stats)
    found: list[Doubt] = []

    def at(n: int) -> Doubt:
        if found and n - found[-1].last <= JOIN_S * fps:
            found[-1].last = n
        else:
            found.append(Doubt(max(0, n - 1), n))  # a change shows on the frame before it too
        return found[-1]

    for n, now in enumerate(stats):
        if now.subjects == 0:
            at(n).lost += 1
        if n == 0:
            continue
        before = stats[n - 1]
        if now.flicker is not None and now.flicker >= level:
            at(n).jumps[n] = now.flicker
        if now.subjects and before.subjects and now.subjects != before.subjects:
            at(n).people = True
        old, new = Counter(before.held), Counter(now.held)
        for names, joined in ((new - old, True), (old - new, False)):
            for name in sorted(names.elements()):
                at(n).objects.append((n, name, joined))
    return found


def write(out: Path, page: ReviewPage, clip: LayerClip, stats: Sequence[FrameStats], fps: float,
          source: Path, summary: dict, backdrop: np.ndarray | None, colour: str
          ) -> dict[str, Path]:
    """``clip``: the layers original, result and matte. ``backdrop``: the picture the page starts
    with behind the cut-out, otherwise ``colour``."""
    stretches = []
    for number, doubt in enumerate(doubts(stats, fps), start=1):
        worst = max(doubt.jumps, key=doubt.jumps.get) if doubt.jumps else doubt.first
        index = stats[worst].index
        own = stats[doubt.first:doubt.last + 1]
        most = max((s.flicker for s in own if s.flicker is not None), default=None)
        held = sorted({name for s in own for name in s.held})
        stretches.append(Stretch(
            id=f"s{stats[doubt.first].index}", title=f"Stretch {number}",
            first=stats[doubt.first].index, last=stats[doubt.last].index, at=index,
            doubt=doubt.reason(), picture=clip.small(index, layer=1),
            facts={"Outline": "-" if most is None else f"{most:.2f} px",
                   "In the hands": ", ".join(held) or "nothing"},
            moments=[(stats[n].index, label) for n, label in doubt.moments()[:12]]))
    level = jump_level(stats)
    mean = summary["flicker_px_mean"]
    return write_review(
        out, page, clip, source=source.name, stretches=stretches,
        noun=("stretch", "stretches"), markable=True,
        views=[View("Original"), View("New background", layer=1), View("Matte", layer=2),
               View("Cut-out", show="cutout"), View("Another background", show="swap")],
        masks=Masks(2, [Mask("Matte")]),
        curves=[Curve("Movement of the outline where the picture stands still", "px",
                      [(s.index / fps, s.flicker) for s in stats], digits=2,
                      marks=[(level, "a jump")])],
        answers=[Answer("Fine"), Answer("Do again", settles=False)],
        backdrop=Backdrop(
            b"" if backdrop is None else photo(backdrop, 960), colour,
            run_command("background-replace", source, '--background colour --colour "{colour}"'),
            run_command("background-replace", source, '--background image --image "{file}"')),
        facts=[(f"{summary['frames_with_subject']} of {len(stats)}", "frames with a subject"),
               ("-" if mean is None else f"{mean:.2f} px", "movement of the outline, mean"),
               (f"{100 * summary['matte_share_mean']:.1f} %", "of the picture kept, mean")],
        blind="A hand cut off on every frame moves nothing and is not in this list: watch it once "
              "and mark what you see. Object names are the model's.")
