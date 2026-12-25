"""The table manager: who sits at which table, since when, and which one is free.

Turned on by a ``tables:`` section in the config (``config-tables.yaml``). While the video runs,
:class:`TableRecorder` keeps the boxes of everybody the tracker follows, a few pictures of them and
a reduced copy of the video. At the end ``seats.py`` joins the pieces into one stay per person, and
they are written as

* ``<stem>_stays.csv`` - one row per stay;
* ``<stem>_tables.html`` - the operator's page (``tables.html``): the video with every table and
  its people, the stays with pictures to search and correct, and the hour as charts. It opens with
  a double click and needs no server.
"""

from __future__ import annotations

import base64
import csv
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from pydantic import Field, model_validator
from seats import SeatRules, Stay, find_stays

from core.config import StrictModel
from core.recording import Clock, ClockPoint, PageClip, check_clock, hms, write_page
from core.video import VideoInfo

TEMPLATE = Path(__file__).with_name("tables.html")
PHOTO_WH = (132, 176)
COLUMNS = ("stay", "zone", "from", "to", "minutes", "found_share", "longest_unseen_s",
           "came_back", "remark")
STEP = 1.0
"""Seconds between two boxes of a person on the page."""


class TablesPage(StrictModel):
    """The operator's page."""

    title: str = ""
    note: str = ""
    """Shown under the title: where the video is from, its licence. Web addresses become links."""
    limit_minutes: float = Field(15.0, gt=0)
    """A stay over this is marked; the operator can change it on the page."""
    width: int = Field(960, ge=160)
    fps: float = Field(1.0, gt=0)
    crf: int = Field(33, ge=0, le=51)
    pace: float = Field(8.0, ge=1)
    """The video in the page is stored as a time lapse this fast, so that an hour can be skimmed."""
    embed_mb: float = Field(60.0, ge=0)
    """A larger video is written next to the page instead of into it."""


class TablesConfig(StrictModel):
    """People who sit for a long time, in a room where others keep walking past them."""

    seats: dict[str, int] = Field(min_length=1)
    """Seats of every table, by the name of its zone."""
    rules: SeatRules = Field(default_factory=SeatRules)
    ask_seconds: float = Field(60.0, gt=0)
    """A stay in which the person was hidden for longer than this at a stretch is put before the
    operator: it may be two people."""
    back_seconds: float = Field(120.0, ge=0)
    """A stay that begins at a seat this soon after another one ended there may be the same
    person, back again."""
    clock: list[ClockPoint] = Field(default_factory=lambda: [ClockPoint()], min_length=1)
    """Time of day at the start, and again after every break in the recording."""
    page: TablesPage = Field(default_factory=TablesPage)

    @model_validator(mode="after")
    def _sound(self) -> TablesConfig:
        check_clock(self.clock)
        if any(count < 1 for count in self.seats.values()):
            raise ValueError("seats: every table needs at least one")
        return self


def ticket(number: int) -> str:
    return f"S-{number + 1:02d}"


class TableRecorder:
    """Collects what :func:`seats.find_stays` needs and writes the results."""

    def __init__(self, config: TablesConfig, info: VideoInfo,
                 zones: Sequence[tuple[str, np.ndarray]]) -> None:
        names = [name for name, _ in zones]
        unknown = [name for name in config.seats if name not in names]
        if unknown:
            raise ValueError(f"tables: no such zone: {', '.join(unknown)}")
        self.config = config
        self.info = info
        self.zones = [(name, np.asarray(polygon)) for name, polygon in zones]
        self.clock = Clock(config.clock)
        self.clip = PageClip(info, config.page.width, config.page.fps, config.page.crf,
                             config.page.pace)
        self.rows: dict[tuple[int, int], list[tuple[float, np.ndarray]]] = {}
        """``(part, tracker id)`` -> ``(second of the video, box)``."""
        self.pictures: dict[tuple[int, int], dict[int, tuple[float, float, bytes]]] = {}
        """The best picture of a track in every stretch of 20 s: ``(score, second, JPEG)``."""
        self.frames = 0
        self._stays: list[tuple[int, Stay]] | None = None

    # -- feeding ---------------------------------------------------------------------------

    def add(self, frame: np.ndarray, index: int, tracked: sv.Detections) -> None:
        """Feed one frame and the people the tracker follows on it."""
        self._stays = None
        self.frames = index + 1
        self.clip.add(frame, index)
        seconds = index / self.info.fps
        if len(tracked) == 0:
            return
        part = self.clock.part(seconds)
        for k, (tracker_id, box) in enumerate(zip(tracked.tracker_id, tracked.xyxy, strict=True)):
            key = (part, int(tracker_id))
            self.rows.setdefault(key, []).append((seconds, np.asarray(box, dtype=float)))
            best = self.pictures.setdefault(key, {})
            score = self._score(tracked, k)
            stretch = int(seconds // 20)
            if stretch not in best or score > best[stretch][0] + 0.02:
                best[stretch] = score, seconds, self._picture(frame, box)

    def _score(self, people: sv.Detections, k: int) -> float:
        """Better: sure and not covered by somebody nearer to the camera."""
        x0, y0, x1, y1 = (float(v) for v in people.xyxy[k])
        others = np.delete(people.xyxy, k, axis=0)
        others = others[others[:, 3] > y1]
        across = np.minimum(others[:, 2], x1) - np.maximum(others[:, 0], x0)
        down = np.minimum(others[:, 3], y1) - np.maximum(others[:, 1], y0)
        shared = (np.clip(across, 0, None) * np.clip(down, 0, None)).max(initial=0.0)
        return float(people.confidence[k]) - 1.5 * shared / max((x1 - x0) * (y1 - y0), 1.0)

    def _picture(self, frame: np.ndarray, box: np.ndarray) -> bytes:
        """An upright crop with some of the surroundings."""
        x0, y0, x1, y1 = (float(v) for v in box)
        height, width = frame.shape[:2]
        tall = min(height, max((y1 - y0) * 1.12, (x1 - x0) * 1.12 * PHOTO_WH[1] / PHOTO_WH[0]))
        wide = tall * PHOTO_WH[0] / PHOTO_WH[1]
        top = float(np.clip((y0 + y1 - tall) / 2, 0, height - tall))
        left = float(np.clip((x0 + x1 - wide) / 2, 0, max(0.0, width - wide)))
        crop = frame[int(top):max(round(top + tall), int(top) + 1),
                     int(left):max(round(left + wide), int(left) + 1)]
        return cv2.imencode(".jpg", cv2.resize(crop, PHOTO_WH, interpolation=cv2.INTER_AREA),
                            [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()

    # -- results ---------------------------------------------------------------------------

    @property
    def step(self) -> float:
        return 1 / self.info.fps

    def parts(self) -> list[list[float]]:
        """``[start, end, second of the video]`` of every stretch, in seconds of the day."""
        return self.clock.parts(self.frames / self.info.fps)

    def _keys(self, part: int) -> list[tuple[int, int]]:
        return [key for key in self.rows if key[0] == part]

    def stays(self) -> list[tuple[int, Stay]]:
        """``(part, stay)`` so far, in the order they began. Times are seconds of the video."""
        if self._stays is None:
            self._stays = []
            for number, (start, stop, at) in enumerate(self.parts()):
                tracks = [(np.array([t for t, _ in self.rows[key]]),
                           np.array([box for _, box in self.rows[key]]))
                          for key in self._keys(number)]
                self._stays += [(number, stay) for stay in find_stays(
                    tracks, self.zones, self.config.rules, at, at + stop - start, self.step,
                    self.info.height) if stay.zone in self.config.seats]
        return self._stays

    def previous(self, index: int) -> int | None:
        """The stay that ended at the same table shortly before this one began, if there is one
        whose seat it could be: a person who got up and came back."""
        part, stay = self.stays()[index]
        found = [(stay.start - other.end, k) for k, (piece, other) in enumerate(self.stays())
                 if k != index and piece == part and other.zone == stay.zone
                 and 0 < stay.start - other.end <= self.config.back_seconds
                 and same_seat(other, stay, self.config.rules)]
        return min(found)[1] if found else None

    def summary(self) -> dict:
        """Per table: the stays, and how long at least one seat was taken."""
        length = self.frames / self.info.fps
        zones = {}
        for name, seats in self.config.seats.items():
            stays = [stay for _, stay in self.stays() if stay.zone == name]
            zones[name] = {
                "seats": seats, "stays": len(stays),
                "mean_minutes": round(float(np.mean([s.seconds for s in stays])) / 60, 1)
                if stays else None,
                "longest_minutes": round(max(s.seconds for s in stays) / 60, 1) if stays else None,
                "in_use": round(union([(s.start, s.end) for s in stays]) / length, 3)
                if length else 0.0,
            }
        return zones

    def table(self) -> list[dict]:
        """One row per stay; the columns are :data:`COLUMNS`."""
        rows = []
        for number, (_, stay) in enumerate(self.stays()):
            remark = [text for flag, text in ((stay.cut_start, "already there at the start"),
                                              (stay.cut_end, "still there at the end")) if flag]
            before = self.previous(number)
            rows.append(dict(zip(COLUMNS, (
                ticket(number), stay.zone, hms(self.clock.day_time(stay.start)),
                hms(self.clock.day_time(stay.start) + stay.seconds), round(stay.seconds / 60, 1),
                round(min(1.0, stay.seen(self.step) / stay.seconds), 2),
                round(max((b - a for a, b in stay.gaps(self.step)), default=0)),
                None if before is None else f"after {ticket(before)}?", ", ".join(remark)),
                strict=True)))
        return rows

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """Write the table and the page."""
        table = output_dir / f"{stem}_stays.csv"
        with table.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, COLUMNS)
            writer.writeheader()
            writer.writerows(self.table())
        written = write_page(TEMPLATE, output_dir / f"{stem}_tables.html", self.page_data(),
                             self.clip.take(), self.config.page.embed_mb)
        names = {"page": "tables", "video": "tables video"}
        return {"stays": table, **{names[key]: path for key, path in written.items()}}

    def page_data(self) -> dict:
        """Everything the page shows, in pixels of its video and seconds of the day."""
        page = self.config.page
        parts = self.parts()
        followed = [(name, polygon) for name, polygon in self.zones if name in self.config.seats]
        records = [self._record(number, part, stay)
                   for number, (part, stay) in enumerate(self.stays())]
        numbers = {name: k for k, (name, _) in enumerate(followed)}
        for record in records:
            record["table"] = numbers[record["table"]]
        return {
            "title": page.title, "note": page.note, "limit": page.limit_minutes,
            "ask": self.config.ask_seconds, "fps": round(self.clip.fps, 4), "pace": page.pace,
            "width": self.clip.width, "height": self.clip.height, "step": STEP,
            "parts": [[round(value, 2) for value in part] for part in parts],
            "tables": [{
                "name": name, "seats": self.config.seats[name],
                "area": np.round(polygon * self.clip.scale).astype(int).tolist(),
            } for name, polygon in followed],
            "stays": records, "start": self._busiest(),
        }

    def _record(self, number: int, part: int, stay: Stay) -> dict:
        shift = self.clock.day_time(stay.start) - stay.start
        times = np.concatenate([piece.t for piece in stay.pieces])
        boxes = np.concatenate([piece.box for piece in stay.pieces])
        order = np.argsort(times, kind="stable")
        times, boxes = times[order], boxes[order] * self.clip.scale
        grid = np.arange(stay.start, stay.end + 0.01, STEP)
        after = np.clip(np.searchsorted(times, grid), 0, len(times) - 1)
        before = np.maximum(after - 1, 0)
        nearest = np.where(np.abs(times[before] - grid) < np.abs(times[after] - grid), before,
                           after)
        before_this = self.previous(number)
        return {
            "n": number + 1, "table": stay.zone, "start": round(stay.start + shift, 1),
            "end": round(stay.end + shift, 1), "early": stay.cut_start, "cut": stay.cut_end,
            "seen": round(min(1.0, stay.seen(self.step) / stay.seconds), 3),
            "gaps": [[round(a + shift, 1), round(b + shift, 1)]
                     for a, b in stay.gaps(self.step) if b - a >= 5],
            "prev": 0 if before_this is None else before_this + 1,
            "box": [np.round(boxes[k]).astype(int).tolist() if abs(times[k] - t) < 1.5 else 0
                    for k, t in zip(nearest, grid, strict=True)],
            "photos": [base64.b64encode(jpeg).decode() for jpeg in self._photos(part, stay)],
        }

    def _photos(self, part: int, stay: Stay) -> list[bytes]:
        """The best picture near the start of a stay and the best one near its end: whether it was
        one person all the time can be seen by comparing them."""
        keys = self._keys(part)
        found = [picture for piece in stay.pieces
                 for picture in self.pictures[keys[piece.track]].values()
                 if piece.t[0] <= picture[1] <= piece.t[-1]]
        if not found:
            return []
        third = stay.seconds / 3
        early = [picture for picture in found if picture[1] <= stay.start + third] or found
        late = [picture for picture in found if picture[1] >= stay.end - third] or found
        first, last = max(early), max(late)
        return [first[2]] if first[1] == last[1] else [first[2], last[2]]

    def _busiest(self) -> float:
        """The page opens at the end of the first part's busiest minute."""
        moments = [stay.start + 20 for _, stay in self.stays()]
        best = max(moments, default=0.0, key=lambda t: sum(
            stay.start <= t < stay.end for _, stay in self.stays()))
        return round(self.clock.day_time(best), 1)


def union(spans: Sequence[tuple[float, float]]) -> float:
    """Seconds covered by at least one of the spans."""
    total, until = 0.0, float("-inf")
    for start, end in sorted(spans):
        total += max(0.0, end - max(start, until))
        until = max(until, end)
    return total


def same_seat(one: Stay, other: Stay, rules: SeatRules) -> bool:
    a, b = one.pieces[-1], other.pieces[0]
    away = np.linalg.norm(np.median(a.head, axis=0) - np.median(b.head, axis=0))
    return bool(away <= 2 * rules.join_distance * max(a.width, b.width))
