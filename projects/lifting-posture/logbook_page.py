"""The posture log: one record per bend with its clip and a picture of the deepest moment, the
trunk angle over time, and the bends a person should look at first, in the shared logbook
(``core/logbook.py``).

It is made for whoever plans the place, so the records are not grouped or ranked by person: a
person's number (``P1``) is only given to find them in the video. Every number and every doubt
comes from :class:`logic.PostureAnalytics`; nothing is decided here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from logic import Bend, BendClass, BendSettings, PostureAnalytics, View

from core.finder import Clip
from core.logbook import (
    Curve,
    Entry,
    LogbookPage,
    Result,
    Sessions,
    Span,
    Total,
    Value,
    closeup,
    photo,
    write_logbook,
)
from core.video import read_frame

CAVEAT = ("A demonstration of pose estimation, not a medical or safety assessment. The angles are "
          "read from the picture and are only right when filmed from the side.")
CLOSE_DEG = 6.0
"""A knee this close to the limit of its class could belong to the other one. 16 of the 17
hand-labelled trunk angles of the sample were within 6 degrees (README)."""
UNSEEN_SECONDS = 0.2
NOT_COUNTED = "not counted"
"""A bend during which the angle was lost: a person has to say what it was."""
SEEN_FROM = {View.SIDE: "the side", View.THREE_QUARTER: "an angle", View.UNKNOWN: "not clear"}
LANES = ("Trunk angle of one person", "of a second at the same time", "of a third")

Box = Sequence[float]


def rows_by_person(analytics: PostureAnalytics) -> dict[int, list[dict]]:
    people: dict[int, list[dict]] = {}
    for row in analytics.angle_rows():
        people.setdefault(row["person"], []).append(row)
    return people


def lanes(people: Mapping[int, Sequence[dict]]) -> list[list[int]]:
    """People who are never in the picture at the same time share a curve."""
    found: list[list[int]] = []
    for person in sorted(people, key=lambda n: people[n][0]["frame"]):
        start = people[person][0]["frame"]
        lane = next((lane for lane in found if people[lane[-1]][-1]["frame"] < start), None)
        if lane is None:
            found.append([person])
        else:
            lane.append(person)
    return found


def points(rows: Sequence[dict], fps: float, max_gap: int) -> list[tuple[float, float | None]]:
    """The trunk angle of one lane; the curve breaks where nothing was measured."""
    curve: list[tuple[float, float | None]] = []
    last = None
    for row in rows:
        if last is not None and (row["person"] != last["person"]
                                 or row["frame"] - last["frame"] > max_gap):
            curve.append((last["frame"] / fps, None))
        curve.append((row["frame"] / fps, row["trunk_deg"]))
        last = row
    return curve


def blind_spans(rows: Sequence[dict], fps: float, max_gap: int) -> list[Span]:
    """Where people are in the picture and not one of them has an angle."""
    frames: dict[int, tuple[bool, bool]] = {}
    for row in rows:
        measured, frontal = frames.get(row["frame"], (False, False))
        frames[row["frame"]] = (measured or row["trunk_deg"] is not None,
                                frontal or row["view"] == str(View.FRONTAL))
    spans: list[Span] = []
    last = None
    for frame, (measured, frontal) in sorted(frames.items()):
        if measured:
            last = None
            continue
        label = "seen from the front" if frontal else "joints hidden"
        if last is not None and frame - last <= max_gap and spans[-1].label == label:
            spans[-1].end = (frame + 1) / fps
        else:
            spans.append(Span(frame / fps, (frame + 1) / fps, label))
        last = frame
    return [span for span in spans if span.end - span.start >= UNSEEN_SECONDS]


@dataclass(frozen=True)
class LostBend:
    """The program saw somebody bend (``bending`` in the angles) but measured too little of it to
    count it, because the joints were hidden or the person turned."""

    person: int
    first: int
    last: int
    peak: dict
    """The row with the largest angle that was measured."""


def lost_bends(rows: Sequence[dict], bends: Sequence[Bend], fps: float) -> list[LostBend]:
    """The bends of one person that were dropped for want of an angle."""
    found = []
    for bending, group in groupby(rows, key=lambda row: row["bending"]):
        run = list(group)
        measured = [row for row in run if row["trunk_deg"] is not None]
        first, last = run[0]["frame"], run[-1]["frame"]
        if bending and measured and (len(run) - len(measured)) / fps >= UNSEEN_SECONDS \
                and not any(b.start_frame <= last and b.end_frame >= first for b in bends):
            found.append(LostBend(run[0]["person"], first, last,
                                  max(measured, key=lambda row: row["trunk_deg"])))
    return found


def doubt(bend: Bend, rows: Sequence[dict], settings: BendSettings,
          names: Mapping[BendClass, str]) -> str:
    """Why a person should look at a bend, by the program's own signals (``rows``: all frames
    of that person): the ends, the view check, the hidden joints, the limits between classes."""
    reasons = []
    before = [row for row in rows if row["frame"] < bend.start_frame][-1:]
    after = [row for row in rows if row["frame"] > bend.end_frame][:1]
    if not before or before[0]["trunk_deg"] is None:
        reasons.append("the start was not seen")
    if not after or after[0]["trunk_deg"] is None:
        reasons.append("the end was not seen")
    if bend.view == View.THREE_QUARTER:
        reasons.append("seen at an angle, which reads too low")
    elif bend.view == View.UNKNOWN:
        reasons.append("the shoulders were hidden, so the view could not be checked")
    lost = sum(row["trunk_deg"] is None for row in rows
               if bend.start_frame <= row["frame"] <= bend.end_frame) / bend.fps
    if lost >= UNSEEN_SECONDS:
        reasons.append(f"no angle for {lost:.1f} s of it")
    knee = bend.knee_at_deepest
    if knee is None:
        reasons.append("the knees were not seen")
    else:
        for limit, over, under in (
                (settings.straight_knee_deg, BendClass.BENT_BACK, BendClass.SEMI_SQUAT),
                (settings.bent_knee_deg, BendClass.SEMI_SQUAT, BendClass.BENT_KNEES)):
            if abs(knee - limit) < CLOSE_DEG:
                other = under if bend.kind == over else over
                reasons.append(f"could be {names[other]}: the knee is at {round(knee, 1):g}°, "
                               f"the limit is {limit:g}°")
    return "; ".join(reasons)


def moments(bend: Bend) -> list[tuple[str, int]]:
    shots = [("Deepest moment", bend.deepest_frame)]
    if abs(bend.peak_frame - bend.deepest_frame) / bend.fps > 0.3:  # a squat: another moment
        shots.append(("Furthest forward", bend.peak_frame))
    return shots


def facts(bend: Bend, limit: float) -> dict[str, str]:
    def seconds(frames: int) -> str:
        return f"{frames / bend.fps:.1f} s" if frames else "none"

    knee = bend.knee_at_deepest
    return {f"Over {limit:g}°": seconds(bend.over_60_frames),
            f"Over {limit:g}°, knees straight": seconds(bend.risky_frames),
            "Knee at that moment": "not seen" if knee is None else f"{knee:.0f}°",
            "Seen from": SEEN_FROM.get(bend.view, str(bend.view)),
            "In the video": f"P{bend.person}"}


def write_page(out: Path, page: LogbookPage, analytics: PostureAnalytics,
               boxes: Mapping[tuple[int, int], Box], frames: int, video: Path,
               names: Mapping[BendClass, str]) -> Path:
    """``boxes``: ``(person, frame)`` -> box, for the frames of the bends. ``video``: the
    annotated one, where the pictures come from."""
    fps, settings, limit = analytics.fps, analytics.settings, analytics.settings.risky_trunk_deg
    people, bends = rows_by_person(analytics), analytics.bends()
    clips = [Clip("Bends", video, frames / fps)] if video.is_file() else []

    def pictures(person: int, shots: Sequence[tuple[str, int]]) -> list[tuple[str, bytes]]:
        return [(caption, photo(closeup(read_frame(video, frame), boxes.get((person, frame)))))
                for caption, frame in shots] if clips else []

    entries = [Entry(
        f"b{number}", f"Bend {number}", start=bend.start_s, end=bend.start_s + bend.duration_s,
        at=(bend.deepest_frame + 0.5) / fps, value=bend.peak_trunk, result=names[bend.kind],
        doubt=doubt(bend, people[bend.person], settings, names), facts=facts(bend, limit),
        pictures=pictures(bend.person, moments(bend)), clip=0 if clips else None)
        for number, bend in enumerate(bends, start=1)]
    lost = [bend for person, rows in people.items() for bend in lost_bends(
        rows, [bend for bend in bends if bend.person == person], fps)]
    entries += [Entry(
        f"l{number}", "Possible bend", start=bend.first / fps, end=(bend.last + 1) / fps,
        at=(bend.peak["frame"] + 0.5) / fps, value=bend.peak["trunk_deg"], result=NOT_COUNTED,
        doubt="the angle was lost during it, so it is not counted",
        facts={"In the video": f"P{bend.person}"},
        pictures=pictures(bend.person, [("Last angle seen", bend.peak["frame"])]),
        clip=0 if clips else None) for number, bend in enumerate(lost, start=1)]
    entries.sort(key=lambda entry: entry.start)

    low, high = analytics.band_edges
    marks = [(low, f"upright up to {low:g}"), (high, f"deep over {high:g}")]
    drawn = lanes(people)[:len(LANES)]
    curves = [Curve(
        "Trunk angle" if len(drawn) == 1 else LANES[place], "degrees",
        points([row for person in lane for row in people[person]], fps, analytics.max_gap_frames),
        marks=marks if place == 0 else (), chart="Trunk angle", digits=0)
        for place, lane in enumerate(drawn)]

    over = sum(bend.over_60_frames for bend in bends) / fps
    blind = sum(analytics.people[n].frames_frontal + analytics.people[n].frames_unmeasured
                for n in people) / fps
    totals = [
        Total("Bends", "count"), Total("With a bent back", "count", names[BendClass.BENT_BACK]),
        Total("Deepest trunk angle", "max"), Total(f"Over {limit:g}°", fixed=f"{over:.1f} s"),
        Total("Time in a bend", "time"), Total("No angle (shaded)", fixed=f"{blind:.1f} s")]
    page = page.model_copy(update={"note": f"{page.note} {CAVEAT}".strip()})
    return write_logbook(
        out, page, frames / fps, entries, clips=clips, curves=curves, totals=totals,
        results=[Result(name) for name in names.values()]
        + [Result(NOT_COUNTED, open=True, counts=False)], result_label="Class",
        value=Value("Deepest trunk angle", "°", digits=0), noun=("bend", "bends"),
        addable=True, sessions=Sessions("recording", "recordings"),
        spans=blind_spans([row for rows in people.values() for row in rows], fps,
                          analytics.max_gap_frames))
