"""The floor report: where people pass and where they stay, for any part of a recording.

Turned on by a ``floor:`` section in the config (``config-hour.yaml``). While the video runs,
:class:`FloorRecorder` notes where the feet of everybody are, a few times a second, and keeps a
reduced copy of the video. At the end it writes

* ``<stem>_areas.csv`` - person-minutes, passing and staying, per area and time bin;
* ``<stem>_floor.html`` - the operator's page (``floor.html``): the map for any stretch of time,
  one period against another, areas drawn with the mouse, and the video at every moment. It opens
  with a double click and needs no server.
"""

from __future__ import annotations

import base64
import csv
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from logic import staying
from pydantic import Field, field_validator, model_validator

from core.config import PolygonConfig, StrictModel
from core.recording import Clock, ClockPoint, PageClip, check_clock, hms, write_page
from core.video import VideoInfo

TEMPLATE = Path(__file__).with_name("floor.html")
COLUMNS = ("from", "to", "area", "passing_min", "staying_min", "people_mean", "people_peak")
EVERYWHERE = "whole floor"
STAYS = 0x8000
"""Set in a point's y on the page when the person stays."""


class FloorPage(StrictModel):
    """The operator's page."""

    title: str = ""
    note: str = ""
    """Shown under the title: where the video is from, its licence. Web addresses become links."""
    width: int = Field(960, ge=160)
    fps: float = Field(1.0, gt=0)
    crf: int = Field(33, ge=0, le=51)
    pace: float = Field(8.0, ge=1)
    """The video in the page is stored as a time lapse this fast, so that an hour can be skimmed."""
    embed_mb: float = Field(60.0, ge=0)
    """A larger video is written next to the page instead of into it."""


class FloorConfig(StrictModel):
    """A long recording: a report by the time of day instead of one map and one line."""

    areas: list[PolygonConfig] = Field(default_factory=list)
    """Parts of the floor to report on. More can be drawn on the page."""
    unmeasured: list[PolygonConfig] = Field(default_factory=list)
    """Where the model misses too many people: left out of every number, hatched on the page."""
    stay_seconds: float = Field(4.0, gt=0)
    """Somebody who is at one spot for this long stays; everybody else passes."""
    stay_distance: float = Field(0.15, gt=0)
    """How far one spot reaches, in heights of the person's box."""
    points_per_second: float = Field(2.0, gt=0)
    """How often the feet are noted."""
    clock: list[ClockPoint] = Field(default_factory=lambda: [ClockPoint()], min_length=1)
    """Time of day at the start, and again after every break in the recording."""
    page: FloorPage = Field(default_factory=FloorPage)

    @field_validator("areas")
    @classmethod
    def _unique(cls, areas: list[PolygonConfig]) -> list[PolygonConfig]:
        names = [area.name for area in areas]
        if len(set(names)) != len(names) or EVERYWHERE in names:
            raise ValueError(f"areas need different names, and not {EVERYWHERE!r}")
        return areas

    @model_validator(mode="after")
    def _sound(self) -> FloorConfig:
        check_clock(self.clock)
        return self


class FloorRecorder:
    """Notes where people are and writes the results."""

    def __init__(self, config: FloorConfig, info: VideoInfo, bin_seconds: float) -> None:
        self.config = config
        self.info = info
        self.bin_seconds = bin_seconds
        self.clock = Clock(config.clock)
        page = config.page
        self.clip = PageClip(info, page.width, page.fps, page.crf, page.pace)
        self.every = max(1, round(info.fps / config.points_per_second))
        self.step = self.every / info.fps
        """Seconds between two moments at which the feet are noted."""
        self.areas = [(area.name, self._outline(area)) for area in config.areas]
        self.unmeasured = [self._outline(area) for area in config.unmeasured]
        self.samples: list[np.ndarray] = []
        """One ``(n, 3)`` array per moment: x and y of the feet, height of the box."""
        self.frames = 0
        self._stays: list[np.ndarray] | None = None

    def _outline(self, area: PolygonConfig) -> np.ndarray:
        return area.to_pixels(self.info.width, self.info.height, exact=True)

    # -- feeding ---------------------------------------------------------------------------

    def measured(self, boxes: np.ndarray) -> np.ndarray:
        """Which people are on the measured part of the floor."""
        feet = self._feet(boxes)
        left_out = np.zeros(len(feet), dtype=bool)
        for polygon in self.unmeasured:
            left_out |= inside(feet, polygon)
        return ~left_out

    def add(self, frame: np.ndarray, index: int, boxes: np.ndarray) -> None:
        """Feed one frame and the boxes of the people on it."""
        self._stays = None
        self.frames = index + 1
        self.clip.add(frame, index)
        due = index // self.every + 1
        if due <= len(self.samples):
            return
        while len(self.samples) < due - 1:  # a live source skips frames: nobody was looking
            self.samples.append(np.empty((0, 3)))
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        boxes = boxes[self.measured(boxes)]
        self.samples.append(np.column_stack([self._feet(boxes), boxes[:, 3] - boxes[:, 1]]))

    def _feet(self, boxes: np.ndarray) -> np.ndarray:
        """Bottom centre of each box. Somebody cut off by the lower edge of the picture stands on
        that edge as far as the map can tell."""
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        return np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2,
                                np.minimum(boxes[:, 3], self.info.height - 1)])

    # -- results ---------------------------------------------------------------------------

    def parts(self) -> list[list[float]]:
        """``[start, end, second of the video]`` of every stretch, in seconds of the day."""
        return self.clock.parts(self.frames / self.info.fps)

    def stays(self) -> list[np.ndarray]:
        """For each moment, which of its people stay. A break in the recording is a new start."""
        if self._stays is None:
            self._stays = []
            numbers = [self.clock.part(k * self.step) for k in range(len(self.samples))]
            for part in sorted(set(numbers)):
                rows = [s for s, n in zip(self.samples, numbers, strict=True) if n == part]
                self._stays += staying(rows, self.step, self.config.stay_seconds,
                                       self.config.stay_distance)
        return self._stays

    def table(self) -> list[dict]:
        """One row per area and time bin; the columns are :data:`COLUMNS`. Bins start on the
        clock, at every full ``bin_seconds``, and a break in the recording ends one."""
        rows = []
        stays = self.stays()
        for start, end, at in self.parts():
            edge = start
            while edge < end - 1e-6:
                stop = min(end, (edge // self.bin_seconds + 1) * self.bin_seconds)
                first, last = (int(np.ceil((at + t - start) / self.step - 1e-6))
                               for t in (edge, stop))
                rows += self._bin(edge, stop, self.samples[first:last], stays[first:last])
                edge = stop
        return rows

    def _bin(self, start: float, stop: float, samples: Sequence[np.ndarray],
             stays: Sequence[np.ndarray]) -> list[dict]:
        rows = []
        for name, polygon in [(EVERYWHERE, None), *self.areas]:
            chosen = [np.ones(len(s), dtype=bool) if polygon is None else inside(s[:, :2], polygon)
                      for s in samples]
            people = [int(c.sum()) for c in chosen]
            still = sum(int((c & s).sum()) for c, s in zip(chosen, stays, strict=True))
            minutes = self.step / 60
            rows.append(dict(zip(COLUMNS, (
                hms(start), hms(stop), name, round((sum(people) - still) * minutes, 2),
                round(still * minutes, 2), round(float(np.mean(people)), 2) if people else 0.0,
                max(people, default=0)), strict=True)))
        return rows

    def summary(self) -> dict:
        """Person-minutes of the whole recording, per area."""
        rows, result = self.table(), {}
        for name in [EVERYWHERE, *(name for name, _ in self.areas)]:
            mine = [row for row in rows if row["area"] == name]
            result[name] = {
                "passing_min": round(sum(row["passing_min"] for row in mine), 1),
                "staying_min": round(sum(row["staying_min"] for row in mine), 1),
                "busiest": max(mine, key=lambda row: row["people_mean"])["from"] if mine else None,
                "people_peak": max((row["people_peak"] for row in mine), default=0),
            }
        return result

    def finish(self, output_dir: Path, stem: str, background: np.ndarray) -> dict[str, Path]:
        """Write the table and the page; ``background`` is the room without people."""
        table = output_dir / f"{stem}_areas.csv"
        with table.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, COLUMNS)
            writer.writeheader()
            writer.writerows(self.table())
        written = write_page(TEMPLATE, output_dir / f"{stem}_floor.html",
                             self.page_data(background), self.clip.take(),
                             self.config.page.embed_mb)
        names = {"page": "floor", "video": "floor video"}
        return {"areas": table, **{names[key]: path for key, path in written.items()}}

    def page_data(self, background: np.ndarray) -> dict:
        """Everything the page shows, in pixels of its video and seconds of the day."""
        page, scale = self.config.page, self.clip.scale
        room = cv2.resize(background, (self.clip.width, self.clip.height),
                          interpolation=cv2.INTER_AREA)
        jpeg = cv2.imencode(".jpg", room, [cv2.IMWRITE_JPEG_QUALITY, 84])[1].tobytes()
        points, counts = self.packed()
        rows = self.table()
        totals = [row for row in rows if row["area"] == EVERYWHERE]
        busiest = max(totals, key=lambda row: row["people_mean"], default=None)
        parts = self.parts()
        start = parts[0][0]
        if busiest:
            hours, minutes, seconds = (int(value) for value in busiest["to"].split(":"))
            start = max(start, hours * 3600 + minutes * 60 + seconds - self.step)
        return {
            "title": page.title, "note": page.note, "fps": round(self.clip.fps, 4),
            "pace": page.pace, "width": self.clip.width, "height": self.clip.height,
            "step": self.step, "bin": self.bin_seconds, "stay": self.config.stay_seconds,
            "parts": [[round(value, 2) for value in part] for part in parts],
            "areas": [{"name": name, "area": np.round(polygon * scale).astype(int).tolist()}
                      for name, polygon in self.areas],
            "unmeasured": [np.round(polygon * scale).astype(int).tolist()
                           for polygon in self.unmeasured],
            "room": base64.b64encode(jpeg).decode(), "points": points, "counts": counts,
            "start": start,
        }

    def packed(self) -> tuple[str, str]:
        """All feet as base64: two 16-bit numbers per person, x and y in pixels of the page's
        video, with :data:`STAYS` added to y; and the number of people of every moment, 16 bits
        each."""
        stays, scale = self.stays(), self.clip.scale
        xy = [np.column_stack([np.clip(s[:, 0] * scale, 0, self.clip.width - 1).round(),
                               np.clip(s[:, 1] * scale, 0, self.clip.height - 1).round()
                               + np.where(still, STAYS, 0)])
              for s, still in zip(self.samples, stays, strict=True)]
        points = (np.concatenate(xy) if xy else np.empty((0, 2))).astype("<u2").tobytes()
        counts = np.array([len(s) for s in self.samples], dtype="<u2").tobytes()
        return base64.b64encode(points).decode(), base64.b64encode(counts).decode()


def inside(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Which of the points lie in the polygon or on its edge."""
    contour = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
    return np.array([cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0
                     for x, y in points], dtype=bool)
