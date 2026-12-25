"""The training session: the same lift done by several people, one after the other, for a trainer
who goes through it together with them.

Turned on by the ``session:`` section of the config (``config-training.yaml``), which says when
each lift starts, who does it and what is carried. :class:`SessionRecorder` keeps a copy of the
video and the joints while the pipeline runs; :func:`lifts` picks the lift of every part; and
``<stem>_session.html`` (``session.html``) shows the lifts, the people next to each other and two
lifts side by side. It opens with a double click and needs no server.

The posture log (``logbook_page.py``) is about a place and does not group by person; this page is
about people who practise and know that they are filmed.
"""

from __future__ import annotations

import base64
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from logbook_page import doubt, rows_by_person
from logic import Bend, BendClass, Measurement, PostureAnalytics
from pydantic import Field, model_validator

from core.config import StrictModel
from core.logbook import closeup, photo
from core.recording import PageClip, write_page
from core.video import VideoInfo

TEMPLATE = Path(__file__).with_name("session.html")
JOINTS = tuple(range(5, 17))
"""Shoulders, elbows, wrists, hips, knees and ankles (COCO numbers); the face is not needed."""
PHOTO_WIDTH = 360
LIFT_COLUMNS = ("lift", "person", "task", "class", "start_s", "end_s", "deepest_s",
                "peak_trunk_deg", "knee_at_deepest_deg", "over_60_s", "other_bends", "to_check")


class SessionPart(StrictModel):
    """One lift: from ``at`` until the next part."""

    at: float = Field(ge=0)
    """Seconds of the video."""
    person: str = Field(min_length=1, max_length=40)
    task: str = Field("", max_length=60)
    """What is carried from where to where. Only the same task is a fair comparison."""


class SessionPage(StrictModel):
    """The training session (``session.html``)."""

    title: str = "Lifting session"
    note: str = ""
    """Shown under the title: what the recording is, its licence. Web addresses become links."""
    parts: list[SessionPart] = Field(min_length=1)
    target_trunk_deg: float = Field(60.0, gt=0, le=180)
    """The page counts the lifts that stay at or under this trunk angle; a trainer can move it."""
    width: int = Field(960, ge=160)
    fps: float = Field(30.0, gt=0)
    crf: int = Field(27, ge=0, le=51)
    embed_mb: float = Field(40.0, ge=0)
    """A larger video is written next to the page instead of into it."""

    @model_validator(mode="after")
    def _in_order(self) -> SessionPage:
        times = [part.at for part in self.parts]
        if any(b <= a for a, b in zip(times, times[1:], strict=False)):
            raise ValueError("the parts of a session must start one after the other")
        return self


@dataclass(frozen=True)
class Lift:
    """What happened in one part. Without a ``bend`` the program found no lift in it."""

    number: int
    part: SessionPart
    first: int
    last: int
    track: int | None
    """The person of the analytics who did it."""
    bend: Bend | None
    others: int
    """Further bends in the part, such as leaning over to the place where the load goes."""


def fold(trunk: float | None, knee: float | None) -> float:
    """How far the body is folded, at the hips and the knees together: the measure
    :class:`logic.BendDetector` finds the deepest moment with."""
    return (trunk or 0.0) + 180.0 - (180.0 if knee is None else knee)


def lifts(analytics: PostureAnalytics, parts: Sequence[SessionPart], frames: int) -> list[Lift]:
    """The lift of a part is its deepest bend, whoever did it. Without one, the person who was
    measured longest stands for the part."""
    starts = [round(part.at * analytics.fps) for part in parts]
    found: list[list[Bend]] = [[] for _ in parts]
    for bend in analytics.bends():
        place = bisect_right(starts, bend.start_frame) - 1
        if place >= 0:
            found[place].append(bend)
    seen: list[dict[int, int]] = [{} for _ in parts]
    for row in analytics.angle_rows():
        place = bisect_right(starts, row["frame"]) - 1
        if place >= 0 and row["trunk_deg"] is not None:
            seen[place][row["person"]] = seen[place].get(row["person"], 0) + 1
    result = []
    for number, (part, start, end, bends, people) in enumerate(
            zip(parts, starts, [*starts[1:], frames], found, seen, strict=True), start=1):
        if start >= frames:  # the run was stopped before this part
            break
        bend = max(bends, key=lambda b: fold(b.trunk_at_deepest, b.knee_at_deepest),
                   default=None)
        track = bend.person if bend else max(people, key=people.__getitem__, default=None)
        result.append(Lift(number, part, start, min(end, frames) - 1, track, bend,
                           max(0, len(bends) - 1)))
    return result


def lift_rows(found: Sequence[Lift], analytics: PostureAnalytics,
              names: Mapping[BendClass, str]) -> list[dict]:
    """One row per part, the columns of ``LIFT_COLUMNS``."""
    people, rows = rows_by_person(analytics), []
    for lift in found:
        bend = lift.bend
        rows.append({
            "lift": lift.number, "person": lift.part.person, "task": lift.part.task,
            "class": "" if bend is None else str(bend.kind),
            "start_s": None if bend is None else round(bend.start_s, 2),
            "end_s": None if bend is None else round(bend.end_s, 2),
            "deepest_s": None if bend is None else round(bend.deepest_frame / bend.fps, 2),
            "peak_trunk_deg": None if bend is None else round(bend.peak_trunk, 1),
            "knee_at_deepest_deg": None if bend is None or bend.knee_at_deepest is None
            else round(bend.knee_at_deepest, 1),
            "over_60_s": None if bend is None else round(bend.over_60_frames / bend.fps, 2),
            "other_bends": lift.others,
            "to_check": "no lift was found" if bend is None
            else doubt(bend, people[bend.person], analytics.settings, names),
        })
    return rows


class SessionRecorder:
    """Collects what the page needs while the pipeline runs."""

    def __init__(self, page: SessionPage, info: VideoInfo, min_confidence: float) -> None:
        self.page = page
        self.info = info
        self.min_confidence = min_confidence
        self.clip = PageClip(info, page.width, page.fps, page.crf)
        self.starts = [round(part.at * info.fps) for part in page.parts]
        self.joints: dict[int, dict[int, list[int]]] = {}
        """person -> picture of the page's video -> x, y of every joint, 0, 0 where unsure."""
        self.deepest: dict[int, tuple[float, int, int, bytes]] = {}
        """part -> fold, person, frame and picture of the deepest moment so far."""

    def cuts(self, before: int, index: int) -> bool:
        """A part starts after picture ``before`` and not later than ``index``."""
        return any(before < start <= index for start in self.starts if start > 0)

    def add(self, frame: np.ndarray, index: int, measurements: Sequence[Measurement],
            keypoints: np.ndarray, boxes: np.ndarray) -> None:
        self.clip.add(frame, index)
        place = bisect_right(self.starts, index) - 1
        for m, joints, box in zip(measurements, keypoints, boxes, strict=True):
            if m.bending and place >= 0:
                depth = fold(m.trunk, m.knee)
                if place not in self.deepest or depth > self.deepest[place][0]:
                    self.deepest[place] = (depth, m.person, index,
                                           photo(closeup(frame, box), PHOTO_WIDTH))
            points = np.round(joints[list(JOINTS), :2] * self.clip.scale).astype(int)
            points[joints[list(JOINTS), 2] < self.min_confidence] = 0
            self.joints.setdefault(m.person, {})[index // self.clip.every] = points.ravel().tolist()

    def page_data(self, analytics: PostureAnalytics, frames: int,
                  names: Mapping[BendClass, str]) -> dict:
        """Everything the page shows."""
        page, every, fps = self.page, self.clip.every, self.info.fps
        found = lifts(analytics, page.parts, frames)
        angles: dict[int, dict[int, dict]] = {}
        for row in analytics.angle_rows():
            if row["frame"] % every == 0:
                angles.setdefault(row["person"], {})[row["frame"] // every] = row
        rows = []
        for lift, row in zip(found, lift_rows(found, analytics, names), strict=True):
            first, last = -(-lift.first // every), lift.last // every
            mine, joints = angles.get(lift.track, {}), self.joints.get(lift.track, {})
            bend, shot = lift.bend, self.deepest.get(lift.number - 1)
            shown = bend is not None and shot is not None \
                and shot[1:3] == (bend.person, bend.deepest_frame)
            rows.append({
                "id": f"l{lift.number}", "no": lift.number, "person": lift.part.person,
                "task": lift.part.task, "from": first, "to": last,
                "kind": "" if bend is None else names[bend.kind],
                "start": None if bend is None else bend.start_frame // every,
                "end": None if bend is None else bend.end_frame // every,
                "at": (first + last) // 2 if bend is None else bend.deepest_frame // every,
                "peak": row["peak_trunk_deg"], "knee": row["knee_at_deepest_deg"],
                "others": lift.others,
                "doubts": [text for text in row["to_check"].split("; ") if text],
                "photo": base64.b64encode(shot[3]).decode() if shown else "",
                "trunk": [mine[k]["trunk_deg"] if k in mine else None
                          for k in range(first, last + 1)],
                "bent": [mine[k]["knee_deg"] if k in mine else None
                         for k in range(first, last + 1)],
                "side": [(mine[k]["side"] or "")[:1] if k in mine else ""
                         for k in range(first, last + 1)],
                "joints": [joints.get(k, 0) for k in range(first, last + 1)],
            })
        return {
            "title": page.title, "note": page.note, "target": page.target_trunk_deg,
            "fps": round(self.clip.fps, 5), "pace": 1, "width": self.clip.width,
            "height": self.clip.height, "parts": [[0, round(max(frames, 1) / fps, 4), 0]],
            "start": 0, "kinds": [name for kind, name in names.items()
                                  if kind != BendClass.UNKNOWN],
            "lifts": rows,
        }

    def finish(self, out: Path, data: dict) -> dict[str, Path]:
        return write_page(TEMPLATE, out, data, self.clip.take(), self.page.embed_mb)
