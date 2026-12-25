"""The training log: one record per repetition with its picture, clip, depth and tempo, and the
tries that did not count, with the reason, in the shared logbook (``core/logbook.py``).

While the video runs, :class:`AngleLog` keeps the angles the pipeline measured. Afterwards
:func:`attempts` splits them at the rest position, by the same two thresholds as the counter in
``logic.py``: a movement the counter counted is a repetition, the others get the reason why not.
The page never counts by itself.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from logic import Measurement, Rep
from pydantic import Field

from core.finder import Clip
from core.logbook import (
    Curve,
    Entry,
    LogbookPage,
    People,
    Result,
    Sessions,
    Total,
    Value,
    closeup,
    photo,
    write_logbook,
)
from core.video import read_frame

if TYPE_CHECKING:
    from pipeline import ExercisePreset

COUNTED, MISSED = "counted", "not counted"
CAVEAT = ("The angle is measured in the picture, so film from the side. The page says how deep and "
          "how fast, not whether the form is right.")
CLOSE_DEG = 5.0
"""A repetition that passed the threshold by less than this is worth a look."""
UNSEEN_SECONDS = 0.2
"""So is one during which the joints were not seen for this long."""
CURVES = 3


class TrainingPage(LogbookPage):
    """The page's texts, and when a new set begins."""

    set_rest_s: float = Field(20.0, gt=0)
    """A rest at least this long between two repetitions of a person starts their next set."""


@dataclass(frozen=True)
class Sample:
    """One person on one frame; ``angle`` is ``None`` when it was not measured."""

    frame: int
    angle: float | None
    box: tuple[float, ...] | None = None
    side: str | None = None


class AngleLog:
    """Every person's angle, frame by frame."""

    def __init__(self) -> None:
        self.people: dict[int, list[Sample]] = {}

    def add(self, index: int, measurements: Sequence[Measurement], boxes: np.ndarray) -> None:
        for m, box in zip(measurements, boxes, strict=True):
            self.people.setdefault(m.tracker_id, []).append(
                Sample(index, m.angle, tuple(float(v) for v in box), m.side))
        for samples in self.people.values():  # not in this picture: the curve breaks here
            if samples[-1].frame != index and samples[-1].angle is not None:
                samples.append(Sample(index, None))


@dataclass(frozen=True)
class Attempt:
    """One movement away from the rest position."""

    start: int
    end: int
    peak: Sample
    """The frame furthest from the rest position."""
    rep: Rep | None = None
    reason: str = ""
    """Why it was not counted."""


def far_enough(angle: float, preset: ExercisePreset) -> str:
    """The angle next to the threshold a repetition has to pass."""
    word, side, limit = ("deep", "under", preset.flexed_angle) if preset.rest == "extended" \
        else ("far", "over", preset.extended_angle)
    digits = 1 if abs(angle - limit) < 1 else 0  # never "110°, a repetition needs under 110°"
    return f"{word} enough: {angle:.{digits}f}°, a repetition needs {side} {limit:g}°"


def attempts(samples: Sequence[Sample], reps: Sequence[Rep], preset: ExercisePreset,
             fps: float) -> list[Attempt]:
    """The movements of one person: the counted ones, and those that did not count.

    A movement that turns back before it is halfway between the two thresholds is somebody
    shifting their weight and is left out, and so is a shallow one that is too fast.
    """
    sign = 1.0 if preset.rest == "extended" else -1.0
    rest, away = sorted((sign * preset.extended_angle, sign * preset.flexed_angle), reverse=True)
    counted = {rep.end_frame: rep for rep in reps}
    found: list[Attempt] = []

    def close(before: Sample | None, moving: list[Sample], after: Sample | None) -> None:
        peak = min(moving, key=lambda s: sign * s.angle)
        start, end = (before or moving[0]).frame, (after or moving[-1]).frame
        rep = counted.get(end) if after else None
        if rep is not None:
            found.append(Attempt(rep.start_frame, end, peak, rep))
            return
        depth, seconds = sign * peak.angle, (end - start) / fps
        if depth > (rest + away) / 2 or (before is None and after is None):
            return
        if before is None:
            reason = "already under way when first seen"
        elif after is None:
            reason = "not seen to the end"
        elif depth > away:
            if seconds < preset.min_rep_seconds:
                return
            reason = f"not {far_enough(peak.angle, preset)}"
        else:
            reason = (f"too fast: {seconds:.1f} s, a repetition takes at least "
                      f"{preset.min_rep_seconds:g} s")
        found.append(Attempt(start, end, peak, reason=reason))

    before: Sample | None = None
    moving: list[Sample] = []
    for sample in samples:
        if sample.angle is None:
            continue
        if sign * sample.angle < rest:
            moving.append(sample)
            continue
        if moving:
            close(before, moving, sample)
        before, moving = sample, []
    if moving:
        close(before, moving, None)
    return found


def unseen_seconds(samples: Sequence[Sample], start: int, end: int, fps: float) -> float:
    """How long the angle was not measured between two frames."""
    total, last, hole = 0, None, False
    for sample in samples:
        if not start <= sample.frame <= end:
            continue
        if sample.angle is None:
            hole = True
            continue
        if hole and last is not None:
            total += sample.frame - last - 1
        last, hole = sample.frame, False
    return total / fps


def doubt(attempt: Attempt, samples: Sequence[Sample], preset: ExercisePreset,
          fps: float) -> str:
    """Why a person should look at it, by what the counter itself measured."""
    if attempt.rep is None:
        return attempt.reason
    limit = preset.flexed_angle if preset.rest == "extended" else preset.extended_angle
    angle = attempt.rep.deepest_angle
    if abs(angle - limit) < CLOSE_DEG:
        return f"only just {far_enough(angle, preset)}"
    unseen = unseen_seconds(samples, attempt.start, attempt.end, fps)
    if unseen >= UNSEEN_SECONDS:
        return f"the {preset.joints[1]} was not seen for {unseen:.1f} s of it"
    return ""


def facts(attempt: Attempt, before: Attempt | None, preset: ExercisePreset,
          fps: float) -> dict[str, str]:
    there, back = (preset.flexed_label, preset.extended_label) if preset.rest == "extended" \
        else (preset.extended_label, preset.flexed_label)
    out = {}
    if attempt.rep is not None:
        out["Range of motion"] = f"{attempt.rep.range_of_motion:.0f}°"
        out[f"Going {there}"] = f"{(attempt.peak.frame - attempt.start) / fps:.1f} s"
        out[f"Going {back}"] = f"{(attempt.end - attempt.peak.frame) / fps:.1f} s"
    if before is not None:
        out["Rest before"] = f"{(attempt.start - before.end) / fps:.1f} s"
    if attempt.peak.side:
        out["Measured at"] = f"{attempt.peak.side} {preset.joints[1]}"
    return out


def set_numbers(moves: Sequence[Attempt], rest_s: float, fps: float) -> list[int]:
    """The set (1, 2, ...) of every movement of one person, in order of time."""
    numbers: list[int] = []
    for place, move in enumerate(moves):
        rested = place > 0 and (move.start - moves[place - 1].end) / fps >= rest_s
        numbers.append((numbers[-1] if numbers else 1) + rested)
    return numbers


def write_page(out: Path, page: TrainingPage, exercise: str, preset: ExercisePreset, log: AngleLog,
               reps: dict[int, Sequence[Rep]], fps: float, frames: int, video: Path) -> Path:
    """``reps``: the counted repetitions of everyone in the tables. ``video``: the annotated one,
    where the pictures come from."""
    bent = preset.rest == "extended"  # the far point is the smallest angle, else the largest
    deepest, joint = "Deepest" if bent else "Widest", preset.joints[1]
    name = exercise.replace("-", " ").capitalize()
    clips = [Clip(name, video, frames / fps)] if video.is_file() else []

    entries = []
    for person, counted in reps.items():
        samples, before = log.people.get(person, []), None
        moves = attempts(samples, counted, preset, fps)
        sets = set_numbers(moves, page.set_rest_s, fps)
        for number, attempt in enumerate(moves):
            rep, peak = attempt.rep, attempt.peak
            pictures = [(f"{deepest} point", photo(closeup(read_frame(video, peak.frame),
                                                           peak.box)))] if clips else []
            entries.append(Entry(
                f"{person}-{number}", f"{name} {rep.number}" if rep else f"{name} attempt",
                start=attempt.start / fps, end=attempt.end / fps, at=(peak.frame + 0.5) / fps,
                value=peak.angle, result=COUNTED if rep else MISSED,
                doubt=doubt(attempt, samples, preset, fps),
                group=(f"Person #{person}, set {sets[number]}" if len(reps) > 1
                       else f"Set {sets[number]}"),
                pictures=pictures, facts=facts(attempt, before, preset, fps),
                clip=0 if clips else None))
            before = attempt
    entries.sort(key=lambda entry: entry.start)

    # The chart has room for three people: those with the most repetitions.
    drawn = sorted(sorted(reps, key=lambda person: (-len(reps[person]), person))[:CURVES])
    marks = [(preset.extended_angle, f"{preset.extended_label}: over {preset.extended_angle:g}"),
             (preset.flexed_angle, f"{preset.flexed_label}: under {preset.flexed_angle:g}")]
    curves = [Curve(
        f"{joint.capitalize()} angle" if len(drawn) == 1 else f"Person #{person}", "degrees",
        [(s.frame / fps, s.angle) for s in log.people.get(person, [])],
        marks=marks if place == 0 else (), chart=f"{joint.capitalize()} angle", digits=0)
        for place, person in enumerate(drawn)]

    totals = [
        Total("Repetitions", "count", COUNTED), Total("Sets", "groups"),
        Total("Did not count", "count", MISSED),
        Total(f"{deepest} {joint} angle", "min" if bent else "max", COUNTED),
        Total(f"Least {'deep' if bent else 'wide'}", "max" if bent else "min", COUNTED),
        Total("Time per repetition", "mean_time", COUNTED),
        Total("Slowest one", "longest", COUNTED)]
    page = page.model_copy(update={"note": f"{page.note} {CAVEAT}".strip()})
    return write_logbook(
        out, page, frames / fps, entries, clips=clips, curves=curves, totals=totals,
        results=[Result(COUNTED, True), Result(MISSED, False)],
        value=Value(f"{deepest} {joint} angle", "°", digits=0),
        group="Set", noun=("repetition", "repetitions"), addable=True,
        lanes="group" if len({entry.group for entry in entries}) > 1 else "",
        people=People("Person"), sessions=Sessions("training", "trainings"))
