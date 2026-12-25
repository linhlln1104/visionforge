"""The decision table for a coloured film: one record per shot, before and after on the same
frame, and what to do with it - keep the colour, make it softer, leave the shot black and white
(``core/review_table.py``).

The doubts are the program's own measurements: colour that jumps from one coloured frame to the
next, frames that stayed grey, a shot that was coloured from a cleaned copy. Whether a colour is
*right* nothing here can say: they are all invented, and the page repeats that on every list it
saves.

The saved decisions are carried out on the next run (``decisions:`` in the config).
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path

from core.logbook import Curve
from core.review_table import (
    Answer,
    GivenAnswer,
    LayerClip,
    Review,
    ReviewPage,
    Stretch,
    View,
    run_command,
    write_review,
)

KEEP, SOFTER, GREY = "Keep", "Softer", "Black and white"
STATEMENT = "The colours are invented by the model, not recovered from the film."
JUMP = 1.5
"""A coloured frame whose colour differs this many times more from the one before than is usual
in this film (the median) is a jump."""


def given_for(review: Review | None, frame: int) -> GivenAnswer | None:
    """What was decided about the shot that starts on ``frame``."""
    return next((given for given in (review.answers if review else [])
                 if given.first <= frame <= given.last), None)


def strength_of(given: GivenAnswer | None, softer: float) -> float:
    """How much of the colour a shot keeps."""
    return {SOFTER: softer, GREY: 0.0}.get(given.answer if given else "", 1.0)


def check_decisions(review: Review) -> None:
    unknown = {given.answer for given in review.answers} - {KEEP, SOFTER, GREY, ""}
    if unknown or review.boxes:
        raise ValueError("decisions: this review was saved by the page of another project")


def usual_change(rows: Sequence[Mapping]) -> float:
    """The film's usual change of colour between two coloured frames; shots left black and white
    have none."""
    changes = [row["flicker_smoothed"] for row in rows if row.get("flicker_smoothed")]
    return statistics.median(changes) if changes else 0.0


def doubts(rows: Sequence[Mapping], usual: float, prepared_from: float | None
           ) -> tuple[str, list[int]]:
    """Why a person should look at a shot (its ``rows``, one per frame), and the frames on which
    the colour jumps."""
    jumps = [row["frame"] for row in rows
             if usual and row.get("flicker_smoothed", 0.0) >= JUMP * usual]
    reasons = []
    if jumps:
        most = max(row.get("flicker_smoothed", 0.0) for row in rows) / usual
        times = f"{len(jumps)} times, up to" if len(jumps) > 1 else "once, by"
        reasons.append(f"the colour jumps {times} {most:.1f} times the usual change")
    if grey := sum(row["grey"] for row in rows):
        reasons.append(f"{grey} of {len(rows)} frames stayed grey")
    if prepared_from is not None:
        reasons.append("it came out grey and was coloured from a cleaned copy")
    return "; ".join(reasons), jumps


def shot_facts(shot, rows: Sequence[Mapping]) -> dict[str, str]:
    shown = [row["colourfulness"] for row in rows]
    mean = sum(shown) / len(shown)
    model = sum(row["colourfulness_untamed"] for row in rows) / len(rows)
    return {
        "Frames": str(shot.frames),
        "Coloured by the model": str(shot.keyframes),
        "Colourfulness": f"{mean:.1f}, from {min(shown):.0f} to {max(shown):.0f}"
        if max(shown) >= 0.5 else "none",
        "Toned down": f"{100 * (1 - mean / model):.0f} %" if model > 0 else "0 %",
        "Input": "as filmed" if shot.prepared_from_s is None else "cleaned copy",
    }


def write(out: Path, page: ReviewPage, clip: LayerClip, shots: Sequence, rows: Sequence[Mapping],
          fps: float, source: Path, decisions: Review | None) -> dict[str, Path]:
    usual = usual_change(rows)
    stretches, curve = [], []
    for shot in shots:
        own = [row for row in rows if row["shot"] == shot.index]
        doubt, jumps = doubts(own, usual, shot.prepared_from_s)
        given = given_for(decisions, shot.start_frame)
        at = jumps[0] if jumps else (shot.start_frame + shot.end_frame) // 2
        stretches.append(Stretch(
            id=f"shot{shot.start_frame}", title=f"Shot {shot.index}", first=shot.start_frame,
            last=shot.end_frame, at=at, doubt=doubt, facts=shot_facts(shot, own),
            picture=clip.small(at, layer=1), moments=[(frame, "") for frame in jumps[:12]],
            answer=given.answer if given else "", note=given.note if given else "",
            applied=(given.answer or KEEP) if given else ""))
        curve += [(shot.start_frame / fps, None)]
        curve += [(row["frame"] / fps, row["flicker_smoothed"]) for row in own
                  if "flicker_smoothed" in row]
    return write_review(
        out, page, clip, source=source.name, stretches=stretches, noun=("shot", "shots"),
        views=[View("The film"), View("Coloured", layer=1)],
        curves=[Curve("Change of colour from one coloured frame to the next", "", curve,
                      marks=[(JUMP * usual, "a jump")] if usual else [])],
        answers=[Answer(KEEP), Answer(SOFTER, settles=False, mix=0.5, redo=True),
                 Answer(GREY, settles=False, mix=0.0, redo=True)],
        facts=[(f"{sum(row['keyframe'] for row in rows)} of {len(rows)}",
                "frames coloured by the model, the others take their colour"),
               (f"{sum(row['colourfulness'] for row in rows) / len(rows):.1f}",
                "colourfulness on average")],
        statement=STATEMENT, again=run_command("archive-restore", source, "--decisions {file}"),
        blind="A wrong colour looks as sure as a right one: nothing here knows the real ones.")
