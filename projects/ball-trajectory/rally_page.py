"""The rally review: the rally as contacts and flights that a coach can name and correct.

Turned on by the ``page:`` section of the config. :class:`RallyRecorder` keeps a copy of the video
while it runs; at the end the flights of ``logic.py`` go into ``<stem>_rally.html``
(``rally.html``): every flight as an arc over the picture, the rally as a line of contacts, a record
for each contact and flight, and the pattern of the rally once the contacts have a name. It opens
with a double click and needs no server.

What the program is unsure about comes from its own signals (:func:`doubts`): a second player in
reach of the ball, a flight in which the ball was hardly found, and the stretches in which it was
not found at all (:func:`gaps`), where a contact may be missing.
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np
from court import CourtConfig
from logic import CONTACT, Flight
from pydantic import Field

from core.config import StrictModel
from core.recording import PageClip, write_page
from core.video import VideoInfo

TEMPLATE = Path(__file__).with_name("rally.html")
PHOTO_WH = (132, 132)
PHOTO_STEP_S = 0.2
"""The three pictures of a contact are this far apart."""


class RallyPage(StrictModel):
    """The rally review page (``rally.html``)."""

    title: str = ""
    note: str = ""
    """Shown under the title: what the recording is, its licence. Web addresses become links."""
    kinds: list[str] = Field(default_factory=lambda: ["Serve", "Receive", "Set", "Spike", "Block",
                                                      "Free ball"], min_length=1)
    """Names for a contact. One called "Serve" begins a new rally."""
    found_share: float = Field(0.5, ge=0, le=1)
    """A contact is put before the person when the ball was found on a smaller share of the
    pictures of the flight before or after it."""
    court: CourtConfig | None = None
    """The floor in metres: places of players and contacts on a plan (``court.py``)."""
    width: int = Field(1280, ge=160)
    fps: float = Field(30.0, gt=0)
    crf: int = Field(27, ge=0, le=51)
    embed_mb: float = Field(40.0, ge=0)
    """A larger video is written next to the page instead of into it."""


def runs(flights: Sequence[Flight]) -> list[list[Flight]]:
    """Flights that follow each other through contacts: one stretch in which the ball was not
    lost."""
    found: list[list[Flight]] = []
    for flight in flights:
        last = found[-1][-1] if found else None
        if (last is not None and last.shot == flight.shot and last.end.kind == CONTACT
                and last.end.frame == flight.start.frame):
            found[-1].append(flight)
        else:
            found.append([flight])
    return found


def in_reach(x: float, y: float, boxes: np.ndarray, ids: Sequence[int], reach: float) -> list[int]:
    """Everybody whose box is within ``reach`` x its own height of the ball, the nearest first."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    dx = np.maximum(np.maximum(boxes[:, 0] - x, 0), x - boxes[:, 2])
    dy = np.maximum(np.maximum(boxes[:, 1] - y, 0), y - boxes[:, 3])
    away = np.hypot(dx, dy)
    return [int(ids[k]) for k in np.argsort(away, kind="stable")
            if away[k] <= reach * (boxes[k, 3] - boxes[k, 1])]


def doubts(before: Flight, after: Flight, near: Sequence[int], found_share: float) -> list[str]:
    """Why the contact between two flights may be wrong, in plain words."""
    reasons = []
    others = [player for player in near if player != before.end.player]
    if before.end.player is not None and others:
        names = " and ".join(f"#{player}" for player in others)
        reasons.append(f"{names} {'was' if len(others) == 1 else 'were'} within reach too")
    for flight, where in ((before, "before"), (after, "after")):
        found = sum(point.detected for point in flight.points)
        if found < found_share * len(flight.points):
            reasons.append(f"The ball was found on only {found} of the {len(flight.points)} "
                           f"pictures of the flight {where} it")
    return reasons


def gaps(flights: Sequence[Flight], shots: Sequence[tuple[int, int]], longest: int
         ) -> list[tuple[int, int]]:
    """Stretches of a shot longer than ``longest`` frames without the ball: between two runs, or
    before the first and after the last one."""
    found = []
    for first, last in shots:
        edges = [first]
        for run in runs([f for f in flights if first <= f.start.frame <= last]):
            edges += [run[0].start.frame, run[-1].end.frame]
        edges.append(last)
        found += [(a, b) for a, b in zip(edges[::2], edges[1::2], strict=True) if b - a > longest]
    return found


class RallyRecorder:
    """Collects what the page needs while the pipeline runs."""

    def __init__(self, page: RallyPage, info: VideoInfo) -> None:
        self.page = page
        self.info = info
        self.clip = PageClip(info, page.width, page.fps, page.crf)

    def add(self, frame: np.ndarray, index: int) -> None:
        self.clip.add(frame, index)

    def page_data(self, records: Sequence, flights: Sequence[Flight], *, reach: float,
                  bridge: int, scale: float | None, scale_note: str,
                  picture: Callable[[int], np.ndarray | None]) -> dict:
        """Everything the page shows, in pixels and pictures of its video. ``records`` are the
        pipeline's ``FrameRecord``; ``picture(frame)`` gives a frame back, or nothing."""
        page, fps, every = self.page, self.info.fps, self.clip.every
        by_frame = {record.frame: record for record in records}
        shots: dict[int, list[int]] = {}
        for record in records:
            shots.setdefault(record.shot, [record.frame, record.frame])[1] = record.frame
        bounds = [(first, last) for first, last in shots.values()]
        length = (records[-1].frame + 1 if records else 0) / fps
        contacts = []
        for run in runs(flights):
            for before, after in zip(run, run[1:], strict=False):
                end, record = before.end, by_frame[before.end.frame]
                near = in_reach(end.x, end.y, record.people, record.ids, reach)
                contacts.append({
                    "f": end.frame // every, "player": end.player, "near": near,
                    "doubts": doubts(before, after, near, page.found_share),
                    "photos": self._photos(end.frame, (end.x, end.y), by_frame, picture),
                })
        return {
            "title": page.title, "note": page.note, "kinds": page.kinds,
            "fps": round(self.clip.fps, 5), "pace": 1, "width": self.clip.width,
            "height": self.clip.height, "parts": [[0, round(length, 4), 0]], "start": 0,
            "reach": reach, "scale": scale, "scale_note": scale_note,
            "shots": [[first // every, last // every] for first, last in bounds],
            "runs": [{"from": run[0].start.frame // every, "to": run[-1].end.frame // every,
                      "start": run[0].start.kind, "end": run[-1].end.kind}
                     for run in runs(flights)],
            "gaps": [[a // every, b // every] for a, b in gaps(flights, bounds, bridge)],
            "contacts": contacts, "ball": self._ball(flights, length),
            "views": self._views(records, length), "people": self._people(records),
            "court": self._court(records, length),
        }

    def _slots(self, length: float) -> int:
        return round(length * self.clip.fps) + 1

    def _ball(self, flights: Sequence[Flight], length: float) -> list:
        """``[x, y, found]`` in the first picture of the shot (camera movement removed), or 0,
        for every picture of the page's video. The filled places of a flight are marked 0."""
        rows: list = [0] * self._slots(length)
        for flight in flights:
            for point in flight.points:
                slot = point.frame // self.clip.every
                if point.frame % self.clip.every == 0 or rows[slot] == 0:
                    rows[slot] = [round(point.rx * self.clip.scale, 2),
                                  round(point.ry * self.clip.scale, 2), int(point.detected)]
        return rows

    def _views(self, records: Sequence, length: float) -> list:
        """The homography from the first picture of the shot to every picture, 0 where the
        camera had not moved."""
        rows: list = [0] * self._slots(length)
        zoom = np.diag([self.clip.scale, self.clip.scale, 1.0])
        for record in records:
            if np.allclose(record.to_ref, np.eye(3), atol=1e-9):
                continue
            view = zoom @ np.linalg.inv(record.to_ref) @ np.linalg.inv(zoom)
            rows[record.frame // self.clip.every] = [
                float(f"{value:.7g}") for value in (view / view[2, 2]).ravel()]
        return rows

    def _court(self, records: Sequence, length: float) -> dict | None:
        """The size and the lines of the court, and for every picture the homography from the
        floor in metres to it, 0 where the court was not found."""
        court = self.page.court
        if court is None or all(record.court is None for record in records):
            return None
        rows: list = [0] * self._slots(length)
        zoom = np.diag([self.clip.scale, self.clip.scale, 1.0])
        for record in records:
            if record.court is not None:
                view = zoom @ record.court
                rows[record.frame // self.clip.every] = [
                    float(f"{value:.7g}") for value in (view / view[2, 2]).ravel()]
        return {"width": court.width_m, "length": court.length_m, "lines": court.lines_m,
                "views": rows}

    def _people(self, records: Sequence) -> dict[str, dict]:
        """Per player id the box on every picture from the first to the last, 0 where they were
        not found."""
        rows: dict[int, dict[int, list[int]]] = {}
        for record in records:
            for box, player in zip(record.people, record.ids, strict=True):
                rows.setdefault(player, {})[record.frame // self.clip.every] = \
                    np.round(np.asarray(box) * self.clip.scale).astype(int).tolist()
        return {str(player): {"from": min(boxes),
                              "box": [boxes.get(k, 0) for k in range(min(boxes), max(boxes) + 1)]}
                for player, boxes in rows.items()}

    def _photos(self, frame: int, ball: tuple[float, float], records: Mapping[int, object],
                picture: Callable[[int], np.ndarray | None]) -> list[str]:
        """The place of the contact shortly before, at and shortly after it."""
        step = max(1, round(PHOTO_STEP_S * self.info.fps))
        side = min(round(self.info.height * 0.3), self.info.height, self.info.width)
        x = int(np.clip(ball[0] - side / 2, 0, self.info.width - side))
        y = int(np.clip(ball[1] - side * 0.4, 0, self.info.height - side))
        photos = []
        for moment in (frame - step, frame, frame + step):
            image = picture(moment) if moment in records else None
            if image is not None:
                crop = cv2.resize(image[y:y + side, x:x + side], PHOTO_WH,
                                  interpolation=cv2.INTER_AREA)
                photos.append(base64.b64encode(cv2.imencode(
                    ".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 84])[1].tobytes()).decode())
        return photos

    def finish(self, out: Path, data: dict) -> dict[str, Path]:
        return write_page(TEMPLATE, out, data, self.clip.take(), self.page.embed_mb)
