"""The queue manager: follow every customer, then write the visits and a page to work with them.

Turned on by a ``visits:`` section in the config (``config-counter.yaml``). While the video runs,
:class:`VisitRecorder` keeps the boxes of everybody near the counter, an appearance vector and a
small picture of them every ``appearance.every_seconds``, and a reduced copy of the video. At the
end ``visits.py`` turns that into one record per customer, written as

* ``<stem>_visits.csv`` - one row per visit;
* ``<stem>_manager.html`` - the operator's page (``manager.html``) with the video, the pictures
  and the records inside: it opens with a double click and needs no server.
"""

from __future__ import annotations

import base64
import csv
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from appearance import Encoder, ReidEncoder, person_crop
from pydantic import Field, model_validator
from visits import OUT, Areas, Track, Visit, VisitRules, find_visits

from core.config import PolygonConfig, StrictModel
from core.recording import Clock, ClockPoint, PageClip, check_clock, hms, write_page
from core.video import VideoInfo

TEMPLATE = Path(__file__).with_name("manager.html")
PHOTO_WH = (150, 242)
COLUMNS = ("ticket", "joined", "at_counter", "left_counter", "waited_s", "counter_s", "side_s",
           "looks_like", "similarity", "remark")


class AppearanceConfig(StrictModel):
    weights: str = "yolo26n-reid.onnx"
    every_seconds: float = Field(0.6, gt=0)
    """How often each person near the counter is looked at."""


class PageConfig(StrictModel):
    """The operator's page."""

    title: str = ""
    note: str = ""
    """Shown under the title: where the video is from, its licence. Web addresses become links."""
    limit_seconds: int = Field(60, ge=10, le=3600)
    """A wait over this is marked; the operator can change it on the page."""
    width: int = Field(960, ge=160)
    fps: float = Field(6.0, gt=0)
    crf: int = Field(33, ge=0, le=51)
    """Size, rate and quality of the video in the page (smaller crf: better and larger)."""
    embed_mb: float = Field(60.0, ge=0)
    """A larger video is written next to the page instead of into it."""


class VisitsConfig(StrictModel):
    """Follow each customer, in a view where people can be told apart."""

    side: PolygonConfig | None = None
    """A table customers use after the counter, if there is one."""
    staff: PolygonConfig | None = None
    """The floor behind the counter."""
    clock: list[ClockPoint] = Field(default_factory=lambda: [ClockPoint()], min_length=1)
    """Time of day at the start, and again after every break in the recording."""
    rules: VisitRules = Field(default_factory=VisitRules)
    appearance: AppearanceConfig = Field(default_factory=AppearanceConfig)
    page: PageConfig = Field(default_factory=PageConfig)

    @model_validator(mode="after")
    def _ordered(self) -> VisitsConfig:
        check_clock(self.clock)
        return self


def ticket(number: int) -> str:
    return f"C-{number + 1:02d}"


class VisitRecorder:
    """Collects what :func:`visits.find_visits` needs and writes the results."""

    def __init__(self, config: VisitsConfig, info: VideoInfo, lane: np.ndarray,
                 service: np.ndarray, encoder: Encoder | None = None) -> None:
        self.config = config
        self.info = info
        self.encoder = encoder or ReidEncoder(config.appearance.weights)
        side, staff = (None if polygon is None else
                       polygon.to_pixels(info.width, info.height, exact=True)
                       for polygon in (config.side, config.staff))
        self.areas = Areas(np.asarray(lane), np.asarray(service), side, staff,
                           height=info.height)
        self.look_every = max(1, round(config.appearance.every_seconds * info.fps))
        self.clock = Clock(config.clock)
        self.rows: dict[tuple[int, int], list] = {}
        """``(part, tracker id)`` -> boxes and looks so far."""
        self.pictures: list[tuple[float, bytes]] = []
        """How good each picture is, and the picture (JPEG)."""
        self.frames = 0
        self._visits: list[Visit] | None = None
        self.clip = PageClip(info, config.page.width, config.page.fps, config.page.crf)

    # -- the clock -------------------------------------------------------------------------

    def parts(self) -> list[list[float]]:
        """``[start, end, second of the video]`` of every stretch, in seconds of the day."""
        return self.clock.parts(self.frames / self.info.fps)

    # -- feeding ---------------------------------------------------------------------------

    def add(self, frame: np.ndarray, index: int, tracked: sv.Detections) -> None:
        """Feed one frame and the people the tracker follows on it."""
        self._visits = None
        self.frames = index + 1
        self.clip.add(frame, index)
        if len(tracked) == 0:
            return
        seconds = index / self.info.fps
        part, now = self.clock.part(seconds), self.clock.day_time(seconds)
        keys = [(part, int(tid)) for tid in tracked.tracker_id]
        for key, box in zip(keys, tracked.xyxy, strict=True):
            times, boxes, *_ = self.rows.setdefault(key, [[], [], [], [], []])
            times.append(now)
            boxes.append(box)
        if index % self.look_every:
            return
        feet = np.column_stack([(tracked.xyxy[:, 0] + tracked.xyxy[:, 2]) / 2,
                                np.minimum(tracked.xyxy[:, 3], self.info.height - 1)])
        near = np.flatnonzero(self.areas.where(feet) != OUT)
        if len(near) == 0:
            return
        masks = tracked.mask
        vectors = np.asarray(self.encoder(
            [person_crop(frame, tracked.xyxy[k], None if masks is None else masks[k])
             for k in near]), dtype=float)
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
        for k, vector in zip(near, vectors, strict=True):
            _, _, look_t, looks, samples = self.rows[keys[k]]
            look_t.append(now)
            looks.append(vector)
            samples.append(len(self.pictures))
            self.pictures.append(self._picture(frame, tracked, int(k)))

    def _picture(self, frame: np.ndarray, people: sv.Detections, k: int) -> tuple[float, bytes]:
        """An upright crop of one person, and a score: large, sure, whole and not covered."""
        x0, y0, x1, y1 = (float(v) for v in people.xyxy[k])
        others = np.delete(people.xyxy, k, axis=0)
        across = np.minimum(others[:, 2], x1) - np.maximum(others[:, 0], x0)
        down = np.minimum(others[:, 3], y1) - np.maximum(others[:, 1], y0)
        shared = (np.clip(across, 0, None) * np.clip(down, 0, None)).max(initial=0.0)
        covered = shared / max((x1 - x0) * (y1 - y0), 1.0)
        height, width = frame.shape[:2]
        score = float(people.confidence[k]) + (y1 - y0) / height - 2.5 * covered \
            - 0.4 * (x0 < 2 or x1 > width - 2)
        top, bottom = max(0.0, y0 - 0.05 * (y1 - y0)), min(float(height), y1 + 0.05 * (y1 - y0))
        wide = (bottom - top) * PHOTO_WH[0] / PHOTO_WH[1]
        left = max(0.0, min(width - wide, (x0 + x1 - wide) / 2))
        crop = frame[int(top):max(int(bottom), int(top) + 1),
                     int(left):max(int(left + wide), int(left) + 1)]
        jpeg = cv2.imencode(".jpg", cv2.resize(crop, PHOTO_WH, interpolation=cv2.INTER_AREA),
                            [cv2.IMWRITE_JPEG_QUALITY, 82])[1]
        return score, jpeg.tobytes()

    # -- results ---------------------------------------------------------------------------

    def visits(self) -> list[Visit]:
        """All visits so far, in the order the customers joined."""
        if self._visits is None:
            recordings = []
            for number, (start, stop, _) in enumerate(self.parts()):
                tracks = [Track(np.array(t), np.array(box, dtype=float), np.array(look_t),
                                np.array(look) if look else np.zeros((0, 1)),
                                np.array(sample, dtype=int))
                          for (part, _), (t, box, look_t, look, sample) in self.rows.items()
                          if part == number and len(t) >= 5]
                recordings.append((tracks, start, stop))
            self._visits = find_visits(recordings, self.areas, self.config.rules)
        return self._visits

    def summary(self) -> dict:
        visits = self.visits()
        waits = [visit.waited for visit in visits if not visit.joined_unseen]
        served = [visit.served for visit in visits if not visit.cut]
        return {
            "visits": len(visits),
            "mean_wait_s": round(float(np.mean(waits)), 1) if waits else None,
            "longest_wait_s": round(max(waits), 1) if waits else None,
            "waited_over_limit": sum(w > self.config.page.limit_seconds for w in waits),
            "limit_s": self.config.page.limit_seconds,
            "mean_at_counter_s": round(float(np.mean(served)), 1) if served else None,
            "returns_to_check": sum(visit.returns is not None for visit in visits),
        }

    def table(self) -> list[dict]:
        """One row per visit; the columns are :data:`COLUMNS`."""
        rows = []
        for number, visit in enumerate(self.visits()):
            remark = [text for flag, text in ((visit.joined_unseen, "already there at the start"),
                                              (visit.cut, "still there at the end")) if flag]
            rows.append(dict(zip(COLUMNS, (
                ticket(number), hms(visit.joined), hms(visit.started), hms(visit.ended),
                None if visit.joined_unseen else round(visit.waited), round(visit.served),
                None if visit.side is None else round(visit.side[1] - visit.side[0]),
                None if visit.returns is None else ticket(visit.returns),
                None if visit.similarity is None else round(visit.similarity, 2),
                ", ".join(remark)), strict=True)))
        return rows

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """Write the table and the page."""
        table = output_dir / f"{stem}_visits.csv"
        with table.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, COLUMNS)
            writer.writeheader()
            writer.writerows(self.table())
        written = write_page(TEMPLATE, output_dir / f"{stem}_manager.html", self.page_data(),
                             self.clip.take(), self.config.page.embed_mb)
        names = {"page": "manager", "video": "manager video"}
        return {"visits": table, **{names[key]: path for key, path in written.items()}}

    def page_data(self) -> dict:
        """Everything the page shows, in pixels of its video and seconds of the day."""
        page = self.config.page
        scale = self.clip.scale
        areas = {"line": self.areas.line, "counter": self.areas.counter, "side": self.areas.side}
        visits = [self._record(number, visit, scale) for number, visit in
                  enumerate(self.visits())]
        return {
            "title": page.title, "note": page.note, "limit": page.limit_seconds,
            "fps": round(self.clip.fps, 4), "width": self.clip.width,
            "height": self.clip.height,
            "parts": [[round(value, 2) for value in part] for part in self.parts()],
            "areas": {name: np.round(points * scale).astype(int).tolist()
                      for name, points in areas.items() if points is not None},
            "side": self.config.side.name if self.config.side else "",
            "step": STEP, "start": self._busiest(), "visits": visits,
        }

    def _record(self, number: int, visit: Visit, scale: float) -> dict:
        track = visit.track.cut(visit.joined - 4,
                                max(visit.ended, visit.side[1] if visit.side else 0) + 5)
        grid = np.arange(np.ceil(track.t[0] / STEP) * STEP, track.t[-1] + 0.01, STEP)
        nearest = np.clip(np.searchsorted(track.t, grid), 0, len(track.t) - 1)
        boxes = [np.round(track.box[k] * scale).astype(int).tolist()
                 if abs(track.t[k] - t) < 0.7 else 0 for k, t in zip(nearest, grid, strict=True)]
        seen = visit.track.cut(visit.joined - 3, visit.ended + 4).sample
        best = max((self.pictures[k] for k in seen), default=None)
        return {
            "n": number + 1, "join": round(visit.joined, 1), "start": round(visit.started, 1),
            "end": round(visit.ended, 1),
            "side": None if visit.side is None else [round(t, 1) for t in visit.side],
            "early": visit.joined_unseen, "cut": visit.cut,
            "prev": 0 if visit.returns is None else visit.returns + 1,
            "t0": round(float(grid[0]), 2) if len(grid) else round(visit.joined, 2),
            "box": boxes, "photo": base64.b64encode(best[1]).decode() if best else "",
        }

    def _busiest(self) -> float:
        """The page opens where the line is longest."""
        visits = self.visits()
        moments = [visit.joined + 0.5 for visit in visits]
        return round(max(moments, default=self.clock.day_time(0), key=lambda t: sum(
            visit.joined <= t < visit.started for visit in visits)), 1)


STEP = 0.4
"""Seconds between two boxes of a customer on the page."""
