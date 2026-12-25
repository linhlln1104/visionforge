"""The visit log: one record per visit of a zone with its length, a picture and its part of the
video, in the shared logbook (``core/logbook.py``).

``logic.py`` decides what a visit is and how long it lasted. While the video runs,
:class:`ZoneLog` only keeps where each person was first and last seen: that tells a visit seen from
beginning to end from one that was cut off, and somebody new from somebody the tracker lost before.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import supervision as sv
from logic import ZoneDwell

from core.finder import Clip
from core.logbook import (
    Curve,
    Entry,
    LogbookPage,
    Result,
    Total,
    Value,
    closeup,
    photo,
    write_logbook,
)
from core.video import read_frame

WHOLE, CUT, STAFF, TWICE = "whole visit", "cut off", "staff", "counted twice"
CAVEAT = ("A number on the video only helps to find somebody there, it is not an identity: whoever "
          "the program loses from view comes back under a new number.")
START_SECONDS = 0.2
"""A track needs two frames to begin: whoever is in a zone this early was there before."""
LINK_SECONDS = 3.0
"""Somebody who appears in the middle of a zone may be the one lost there this long before..."""
LINK_HEIGHTS = 1.0
"""...and no further away than this many times their height."""
STEADY = 0.8
"""A visit during which the feet were in the zone on fewer frames than this is worth a look."""
MINUTES_FROM = 300.0
"""When the longest visit is longer than this, stays are given in minutes."""


@dataclass(frozen=True)
class Look:
    """One person on one frame."""

    frame: int
    box: tuple[float, ...]
    confidence: float
    at_border: bool
    """Closer to a side or to the bottom of the picture than their own width: a few steps, about
    what the detector needs to notice somebody who walks in."""

    @property
    def feet(self) -> np.ndarray:
        return np.array([(self.box[0] + self.box[2]) / 2, self.box[3]])


class ZoneLog:
    """Where everybody was first and last seen, and the best picture of each stay."""

    def __init__(self, resolution_wh: tuple[int, int]) -> None:
        self.width, self.height = resolution_wh
        self.first: dict[int, Look] = {}
        self.last: dict[int, Look] = {}
        self.best: dict[tuple[str, int, int], Look] = {}
        """Per stay: zone, track number, first frame."""
        self.seen: dict[tuple[str, int, int], int] = {}
        self.frames: list[int] = []

    def add(self, index: int, tracked: sv.Detections, inside: Mapping[str, np.ndarray],
            zones: Mapping[str, ZoneDwell]) -> None:
        self.frames.append(index)
        looks = {}
        for i in range(len(tracked)):
            x0, y0, x1, y1 = box = tuple(float(v) for v in tracked.xyxy[i])
            border = min(x0, self.width - x1, self.height - y1) < x1 - x0 or y0 <= 1
            looks[i] = look = Look(index, box, float(tracked.confidence[i]), border)
            number = int(tracked.tracker_id[i])
            self.first.setdefault(number, look)
            self.last[number] = look
        for name, zone in zones.items():
            for i in np.flatnonzero(inside[name]):
                number, look = int(tracked.tracker_id[i]), looks[int(i)]
                stay = (name, number, zone.open[number].enter_frame)
                self.seen[stay] = self.seen.get(stay, 0) + 1
                best = self.best.get(stay)
                if best is None or ((not look.at_border, look.confidence)
                                    > (not best.at_border, best.confidence)):
                    self.best[stay] = look


def lost_before(visit: dict, visits: Sequence[dict], log: ZoneLog, fps: float) -> int | None:
    """The visit (its place in ``visits``) of somebody who was lost from view next to where this
    one appears, shortly before: it may be the same person."""
    here = log.first[visit["tracker_id"]]
    found = []
    for place, other in enumerate(visits):
        gone = log.last[other["tracker_id"]]
        gap = (here.frame - gone.frame) / fps
        near = np.hypot(*(here.feet - gone.feet)) <= LINK_HEIGHTS * (here.box[3] - here.box[1])
        if (0 < gap <= LINK_SECONDS and near and not gone.at_border
                and gone.frame == other["exit_frame"]):
            found.append((gap, place))
    return min(found)[1] if found else None


def coming(place: int, visits: Sequence[dict], log: ZoneLog, fps: float) -> tuple[str, str]:
    """How the visit began, and why that may be wrong."""
    visit = visits[place]
    first = log.first[visit["tracker_id"]]
    if visit["enter_frame"] == first.frame:
        if first.frame - log.frames[0] <= START_SECONDS * fps:
            return "was already there", "already there when the recording began"
        if first.at_border:
            return "walked into the picture", ""
        same = lost_before(visit, visits, log, fps)
        if same is None:
            return "first seen inside the zone", "first seen in the middle of the zone"
        return ("first seen inside the zone",
                f"may be the person of visit {same + 1}, lost from view just before")
    before = [n for n, other in enumerate(visits) if other["tracker_id"] == visit["tracker_id"]
              and other["enter_frame"] < visit["enter_frame"]]
    if before:
        other = visits[before[-1]]["zone"]
        return (f"back again after visit {before[-1] + 1}" if other == visit["zone"]
                else f"from {other}, visit {before[-1] + 1}"), ""
    return "from outside the zones", ""


def going(place: int, visits: Sequence[dict], log: ZoneLog) -> tuple[str, str]:
    """How the visit ended, and why that may be wrong."""
    visit = visits[place]
    last = log.last[visit["tracker_id"]]
    if visit["in_progress_at_end"]:
        return "was still there at the end", "still there when the recording ended"
    if visit["exit_frame"] == last.frame:
        return ("walked out of the picture", "") if last.at_border else (
            "lost from view", "lost from view inside the zone")
    after = [n for n, other in enumerate(visits) if other["tracker_id"] == visit["tracker_id"]
             and other["enter_frame"] > visit["enter_frame"]]
    if after:
        other = visits[after[0]]["zone"]
        return (f"left, back for visit {after[0] + 1}" if other == visit["zone"]
                else f"to {other}, visit {after[0] + 1}"), ""
    return "left the zones", ""


def people_in(zone: str, visits: Sequence[dict], frames: Sequence[int]) -> np.ndarray:
    """How many visits of ``zone`` were running on each of ``frames``. Whoever is hidden for a
    moment is still there, by the grace period of ``logic.py``."""
    change = np.zeros(len(frames) + 1, dtype=int)
    for visit in visits:
        if visit["zone"] == zone:
            change[bisect_left(frames, visit["enter_frame"])] += 1
            change[bisect_right(frames, visit["exit_frame"])] -= 1
    return np.cumsum(change)[:-1]


def write_page(out: Path, page: LogbookPage, visits: Sequence[dict],
               zones: Mapping[str, ZoneDwell], log: ZoneLog, fps: float, video: Path) -> Path:
    """``visits``: the records of the summary (``DwellAnalytics.visits``). ``video``: the annotated
    one, where the pictures come from."""
    length = (log.frames[-1] + 1) / fps
    clips = [Clip("Zones", video, length)] if video.is_file() else []
    stays = [(visit["exit_frame"] - visit["enter_frame"] + 1) / fps for visit in visits]
    unit, size = ("min", 60.0) if max(stays, default=0.0) > MINUTES_FROM else ("s", 1.0)

    entries = []
    for place, (visit, stay) in enumerate(zip(visits, stays, strict=True)):
        key = (visit["zone"], visit["tracker_id"], visit["enter_frame"])
        best = log.best[key]
        frames = (bisect_right(log.frames, visit["exit_frame"])
                  - bisect_left(log.frames, visit["enter_frame"]))
        steady = log.seen[key] / frames
        (came, unsure), (went, open_end) = (coming(place, visits, log, fps),
                                            going(place, visits, log))
        reasons = [reason for reason in (unsure, open_end) if reason]
        cut = bool(reasons)
        if cut:
            reasons[-1] += f": stayed at least {stay / size:.1f} {unit}"
        if steady < STEADY:
            reasons.append(f"seen in the zone only {100 * steady:.0f} % of the time")
        pictures = [("In the zone", photo(closeup(read_frame(video, best.frame), best.box, 1.5),
                                          640))] if clips else []
        entries.append(Entry(
            f"v{place + 1}", f"Visit {place + 1}", start=visit["enter_frame"] / fps,
            end=(visit["exit_frame"] + 1) / fps, at=(best.frame + 0.5) / fps, value=stay / size,
            result=CUT if cut else WHOLE, doubt="; ".join(reasons), group=visit["zone"],
            pictures=pictures, clip=0 if clips else None,
            facts={"Came": came, "Went": went, "Seen there": f"{100 * steady:.0f} % of the time",
                   "Number on the video": f"#{visit['tracker_id']}"}))

    # People per zone over time, at most three zones in one chart.
    counts = {name: people_in(name, visits, log.frames) for name in zones}
    curves = [Curve(name, "people", [(index / fps, int(n)) for index, n in
                                     zip(log.frames, counts[name], strict=True)],
                    chart="People in each zone" + (f" ({place // 3 + 1})" if place > 2 else ""),
                    digits=0) for place, name in enumerate(zones)]
    busiest = max(zones, key=lambda name: counts[name].max())
    totals = [
        Total("Visits", "count"), Total("Mean stay", "mean"),
        Total("Mean, whole visits only", "mean", WHOLE), Total("Longest stay", "max"),
        Total(f"Most at once ({busiest})", fixed=str(counts[busiest].max()))]
    passed = sum(zone.short_visits for zone in zones.values())
    if passed:
        totals.append(Total("Only passed through, not listed", fixed=str(passed)))
    note = f"{page.note} {CAVEAT}".strip()
    return write_logbook(
        out, page.model_copy(update={"note": note}), length, entries, clips=clips,
        curves=curves, totals=totals,
        results=[Result(WHOLE), Result(CUT), Result(STAFF, counts=False),
                 Result(TWICE, counts=False)],
        value=Value("Stay", unit, digits=1, fixable=True), result_label="Kind",
        lanes="group" if len(zones) > 1 else "", group="Zone", noun=("visit", "visits"),
        addable=True)
