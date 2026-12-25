"""The shooting practice: a whole session at one basket, for the player or the coach who goes
through it afterwards.

Turned on by the ``practice:`` section of the config (``config-workout.yaml``) for a camera that
stands still. :class:`PracticeRecorder` keeps a copy of the video and a small picture of the rim
while the pipeline runs; ``<stem>_practice.html`` (``practice.html``) shows the shots on the
video, where on the court they were taken from (with ``court:``, see ``court.py``), how the
session went, and a table. It opens with a double click and needs no server.

The shot log (``logbook_page.py``) is one question per shot. This page is about the session.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np
from court import Court, standing
from logbook_page import doubt, moment, why
from logic import MADE, NetLook, NetRules, Shot, ShotRules, net_curve
from pydantic import Field
from rim_watch import RimWatch

from core.config import StrictModel
from core.recording import PageClip, write_page
from core.video import VideoInfo

TEMPLATE = Path(__file__).with_name("practice.html")
CLOSE = (-1.3, 2.3, -1.4, 1.75)
"""The small picture of the rim, in rim units."""
CLOSE_CELL = 52
SHOT_COLUMNS = ("floor_x_m", "floor_y_m", "distance_m", "net", "to_check")


class PracticePage(StrictModel):
    """The shooting practice (``practice.html``)."""

    title: str = "Shooting practice"
    note: str = ""
    """Shown under the title: what the recording is, its licence. Web addresses become links."""
    rest_s: float = Field(30.0, gt=0)
    """A longer pause between two shots starts a new set."""
    goal: int = Field(0, ge=0)
    """Makes the player aims for; 0 for none. It can be changed on the page."""
    width: int = Field(960, ge=160)
    fps: float = Field(30.0, gt=0)
    crf: int = Field(27, ge=0, le=51)
    embed_mb: float = Field(40.0, ge=0)
    """A larger video is written next to the page instead of into it."""


def for_own_video(page: PracticePage | None) -> PracticePage | None:
    """The page for another video than the sample, which the note is about."""
    return None if page is None else page.model_copy(update={"note": ""})


def side(shot: Shot) -> str:
    """Where a miss went, as the camera saw it."""
    u = shot.cross_u
    if shot.result == MADE:
        return ""
    if u is None:
        return "off the rim"
    return "left" if u < 0 else "right" if u > 1 else "in front or behind"


def shooter_boxes(shot: Shot, people: Mapping[int, Mapping[int, Sequence[float]]], before: int,
                  ) -> list[Sequence[float]]:
    """The shooter's boxes in the ``before`` frames up to the release. ``people``: frame ->
    track -> box."""
    if shot.thrown is None or shot.shooter is None:
        return []
    last = shot.thrown
    return [people[f][shot.shooter] for f in range(last - before, last + 1)
            if shot.shooter in people.get(f, {})]


def floor_place(shot: Shot, court: Court | None,
                people: Mapping[int, Mapping[int, Sequence[float]]], before: int,
                ) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """``(feet in the picture, place on the floor)`` of the shooter; both None when the release
    or the feet were not seen, or when they are not on this court."""
    if court is None:
        return None, None
    feet = standing(shooter_boxes(shot, people, before), *court.size)
    place = None if feet is None else court.place(*feet)
    return (None, None) if place is None else (feet, place)


def doubts(shot: Shot, rules: ShotRules, fps: float, moved: float) -> list[str]:
    """What a person should look at."""
    found = [text] if (text := doubt(shot, rules, fps, moved)) else []
    if not any(p.seen for p in shot.points):
        found.append("The ball was not recognised, only something moving at the rim")
    return found


class PracticeRecorder:
    """Collects what the page needs while the pipeline runs."""

    def __init__(self, page: PracticePage, info: VideoInfo) -> None:
        self.page = page
        self.info = info
        self.clip = PageClip(info, page.width, page.fps, page.crf)
        self.rims: dict[int, bytes] = {}

    def add(self, frame: np.ndarray, index: int, rim: np.ndarray | None) -> None:
        self.clip.add(frame, index)
        if rim is not None:
            picture = RimWatch.cut_out(frame, rim, CLOSE, CLOSE_CELL)
            ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok:
                self.rims[index] = data.tobytes()

    def _rim(self, frame: int) -> str:
        nearest = min(self.rims, key=lambda f: abs(f - frame), default=None)
        return "" if nearest is None or abs(nearest - frame) > self.info.fps \
            else base64.b64encode(self.rims[nearest]).decode()

    def page_data(self, shots: Sequence[Shot], court: Court | None, rules: ShotRules,
                  net_rules: NetRules, nets: Mapping[int, NetLook],
                  people: Mapping[int, Mapping[int, Sequence[float]]],
                  rim: np.ndarray | None, frames: int, before: int) -> dict:
        """Everything the page shows; frames and pixels are those of the page's video."""
        page, clip, fps = self.page, self.clip, self.info.fps

        def at(frame: int) -> int:
            return min(frame, frames - 1) // clip.every

        def spot(x: float, y: float) -> list[int]:
            return [round(x * clip.scale), round(y * clip.scale)]

        rows = []
        for shot in shots:
            passed = moment(shot)
            feet, place = floor_place(shot, court, people, before)
            start, end = shot.arrival - round(0.4 * fps), shot.decided + round(1.1 * fps)
            curve = net_curve(nets, shot.arrival, start, end, net_rules)
            first = min([shot.arrival, *(p.frame for p in shot.points[:1]),
                         *([] if shot.thrown is None else [shot.thrown])])
            rows.append({
                "id": f"s{shot.number}", "no": shot.number, "result": shot.result,
                "at": at(shot.arrival), "rim": at(passed), "from": at(first),
                "to": at(shot.decided), "why": why(shot), "doubts":
                    doubts(shot, rules, fps, net_rules.moved),
                "bounce": "bounce" in shot.reason, "side": side(shot),
                "net": None if shot.net is None else round(shot.net, 2),
                "curve": [None if v is None else round(v, 2) for v in curve[::clip.every]],
                "curveFrom": start // clip.every,
                "place": None if place is None else [round(v, 1) for v in place],
                "feet": None if feet is None else spot(*feet),
                "path": [[at(p.frame), *spot(p.x, p.y), int(p.seen)] for p in shot.points],
                "photos": [self._rim(shot.arrival - round(0.35 * fps)), self._rim(passed),
                           self._rim(passed + round(0.27 * fps))],
            })
        plan = None
        if court is not None:
            c = court.config
            plan = {"area": c.area, "hoop": c.hoop, "lines": c.lines, "bands": c.bands}
        return {
            "title": page.title, "note": page.note, "rest": page.rest_s, "goal": page.goal,
            "fps": round(clip.fps, 5), "pace": 1, "width": clip.width, "height": clip.height,
            "parts": [[0, round(max(frames, 1) / fps, 4), 0]], "start": 0, "court": plan,
            "moved": net_rules.moved, "rim": None if rim is None
            else [spot(*point) for point in np.asarray(rim)], "shots": rows,
        }

    def finish(self, out: Path, data: dict) -> dict[str, Path]:
        return write_page(TEMPLATE, out, data, self.clip.take(), self.page.embed_mb)
