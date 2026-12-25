"""The road board: what every carriageway and lane does now and over the recording, the gaps between
vehicles as records, and limits a person can move.

Turned on by a ``page:`` section in the config. While the video is drawn, :class:`RoadRecorder`
keeps where every vehicle was, the measured values of every frame, a picture of each vehicle at the
measuring line with the one before it, and a reduced copy of the video. At the end it writes
``<stem>_road.html`` (``road.html``), which opens with a double click and needs no server.

The numbers are those of ``logic.py``. The page repeats only two things, so that a person can move
the limits: counting gaps under a limit, and the state with its hysteresis (``state_level`` and
``StateTracker``), which ``tests/test_traffic_state_page.py`` compares with the Python code.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np
from logic import STATES, Crossing, Lane, RollingWindow, TrafficMonitor, lane_index
from pydantic import Field

from core.config import StrictModel
from core.recording import PageClip, write_page
from core.video import VideoInfo

TEMPLATE = Path(__file__).with_name("road.html")
PICTURE_WH = (352, 220)


class RoadPage(StrictModel):
    """The road board."""

    title: str = ""
    note: str = ""
    """Shown under the title: where the video is from, its licence, what the page cannot say. Web
    addresses become links."""
    width: int = Field(960, ge=160)
    fps: float = Field(15.0, gt=0)
    crf: int = Field(28, ge=0, le=51)
    embed_mb: float = Field(60.0, ge=0)
    """A larger video is written next to the page instead of into it."""


def whole(values: Mapping) -> dict:
    """The values of a road or lane for the page, its speed rounded as in the summary table."""
    keep = ("vehicles_at_line", "flow_veh_h", "density_veh_km", "density_veh_km_lane", "q_over_kv")
    speed = values["space_mean_speed_kmh"]
    return {**{key: values[key] for key in keep if key in values},
            "speed": None if speed is None else int(round(speed))}


class RoadRecorder:
    """Notes what the page needs while the video is drawn, and writes the page."""

    def __init__(self, page: RoadPage, info: VideoInfo, lanes: Sequence[Lane],
                 window_s: float) -> None:
        self.page = page
        self.info = info
        self.lanes = list(lanes)
        self.clip = PageClip(info, page.width, page.fps, page.crf)
        self.boxes: dict[int, list[list]] = {}
        """Tracker id -> ``[picture of the page's video, x0, y0, x1, y1, x, y, lane, km/h]``: the
        box and the point on the road in its pixels; lane -1 is off the lanes."""
        self.frames: list[int] = []
        self.live: dict[str, list[list[float | None]]] = {}
        """Carriageway -> ``[km/h, vehicles per km and lane]`` of the last seconds, per frame."""
        self.windows = [RollingWindow(window_s) for _ in lanes]
        self.lane_live: list[list[list[float | None]]] = [[] for _ in lanes]
        """Lane -> ``[km/h, vehicles per km]`` of the last seconds, per picture of the video."""
        self.pictures: dict[int, np.ndarray] = {}
        self.now: dict[int, np.ndarray] = {}

    def add(self, frame: np.ndarray, index: int, tracker_ids: Sequence[int], boxes: np.ndarray,
            points: np.ndarray, usable: Sequence[bool], monitor: TrafficMonitor,
            live: Mapping[str, tuple[float, float | None]], crossed: Sequence[Crossing]) -> None:
        """Feed one frame with the tracked vehicles, after the monitor has seen it."""
        self.clip.add(frame, index)
        self.frames.append(index)
        for name, (density, speed) in live.items():
            self.live.setdefault(name, []).append([speed, density])
        shown, scale = index // self.clip.every, self.clip.scale
        for lane, window in enumerate(self.windows):
            window.add(index / self.info.fps, float(monitor.counts[-1][lane]),
                       float(monitor.speed_sums[-1][lane]), int(monitor.speed_counts[-1][lane]))
            density, speed, _ = window.values(monitor.stretch_length_m)
            values = [None if speed is None else round(speed, 1), round(density, 1)]
            while len(self.lane_live[lane]) <= shown:
                self.lane_live[lane].append(values)
        self.now = {int(i): np.asarray(box, dtype=float)
                    for i, box in zip(tracker_ids, boxes, strict=True)}
        road = monitor.plane.to_road(points)
        for i, box, point, (x, _), ok in zip(tracker_ids, boxes, points, road, usable, strict=True):
            mine = self.boxes.setdefault(int(i), [])
            if mine and mine[-1][0] == shown:
                continue
            speed = monitor.tracks[int(i)].speed_kmh
            place = np.rint(np.r_[box, point] * scale).astype(int).tolist()
            mine.append([shown, *place, lane_index(float(x), self.lanes) if ok else -1,
                         None if speed is None or not ok else round(speed)])
        for crossing in crossed:
            before = [c for c in monitor.crossings
                      if c.lane == crossing.lane and c.time_s < crossing.time_s]
            leader = max(before, key=lambda c: c.time_s, default=None)
            self.pictures[crossing.tracker_id] = self._picture(frame, crossing, leader)

    def _picture(self, frame: np.ndarray, crossing: Crossing, leader: Crossing | None
                 ) -> np.ndarray:
        """The vehicle at the line, with the one before it while that is still in the picture."""
        height, width = frame.shape[:2]
        boxes = [self.now[crossing.tracker_id]]
        for i in [] if leader is None else [leader.tracker_id, *leader.merged_ids]:
            if i in self.now:
                boxes.append(self.now[i])
        boxes = np.array(boxes)
        (x0, y0), (x1, y1) = boxes[:, :2].min(axis=0), boxes[:, 2:].max(axis=0)
        ratio = PICTURE_WH[0] / PICTURE_WH[1]
        w = min(width, height * ratio, max((x1 - x0) * 1.2, (y1 - y0) * 1.2 * ratio, 120.0))
        h = w / ratio
        left = int(np.clip((x0 + x1 - w) / 2, 0, width - w))
        top = int(np.clip((y0 + y1 - h) / 2, 0, height - h))
        crop = frame[top:top + max(1, round(h)), left:left + max(1, round(w))]
        return cv2.resize(crop, PICTURE_WH, interpolation=cv2.INTER_AREA)

    # -- the page --------------------------------------------------------------------------

    def write(self, out: Path, data: dict) -> dict[str, Path]:
        return write_page(TEMPLATE, out, data, self.clip.take(), self.page.embed_mb)

    def data(self, monitor: TrafficMonitor, results: Mapping[str, dict],
             class_names: Mapping[int, str], state: Mapping, shapes: Mapping,
             short_gap_s: float) -> dict:
        """Everything the page shows. ``results`` are those of the summary, ``state`` the config
        section, ``shapes`` the drawing in pixels of the source."""
        last: dict[int, Crossing] = {}
        vehicles = []
        for number, crossing in enumerate(monitor.sorted_crossings()):
            leader = last.get(crossing.lane)
            last[crossing.lane] = crossing
            vehicles.append(self._vehicle(number, crossing, leader, class_names))
        step = 1.0 / self.info.fps
        length = (self.frames[-1] + 1) * step if self.frames else step
        crossed = {i for v in vehicles for i in v["ids"]}
        return {
            "title": self.page.title, "note": self.page.note,
            "width": self.clip.width, "height": self.clip.height,
            "fps": round(self.clip.fps, 4), "pace": 1, "parts": [[0, round(length, 3), 0]],
            "start": self._start(vehicles, short_gap_s),
            "seconds": monitor.duration_s(), "frame_s": step, "frames": self.frames,
            "live": self.live, "lane_live": self.lane_live, "states": list(STATES),
            "state": dict(state), "short_gap_s": short_gap_s,
            "roads": [{**whole(group), "name": name,
                       "lanes": [{**whole(values), "name": lane, "index": self._index(lane),
                                  "auxiliary": self.lanes[self._index(lane)].auxiliary}
                                 for lane, values in group["lanes"].items()]}
                      for name, group in results.items()],
            "vehicles": vehicles,
            "others": [i for i in self.boxes if i not in crossed],
            "boxes": self.boxes,
            "shapes": {key: self._scaled(value) for key, value in shapes.items()},
        }

    def _index(self, name: str) -> int:
        return next(i for i, lane in enumerate(self.lanes) if lane.name == name)

    def _scaled(self, value):
        """Outlines (arrays), or dicts and lists of them, in pixels of the page's video."""
        if isinstance(value, Mapping):
            return {key: self._scaled(item) for key, item in value.items()}
        if isinstance(value, np.ndarray):
            return np.round(value * self.clip.scale, 1).tolist()
        return [self._scaled(item) for item in value]

    def _start(self, vehicles: Sequence[dict], short_gap_s: float) -> float:
        """The page opens at the shortest gap if there is a short one, else at the first vehicle."""
        gaps = [v for v in vehicles if v["gap"] is not None and v["gap"] < short_gap_s]
        if gaps:
            return min(gaps, key=lambda v: v["gap"])["at"]
        return vehicles[0]["at"] if vehicles else 0.0

    def _vehicle(self, number: int, crossing: Crossing, leader: Crossing | None,
                 class_names: Mapping[int, str]) -> dict:
        picture = self.pictures.get(crossing.tracker_id)
        code = "" if picture is None else base64.b64encode(
            cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()).decode()
        return {
            "n": number, "id": crossing.tracker_id,
            "ids": [crossing.tracker_id, *crossing.merged_ids],
            "kind": class_names.get(int(crossing.class_id), str(crossing.class_id)),
            "lane": crossing.lane, "at": round(crossing.time_s, 3),
            "speed": None if crossing.speed_kmh is None else round(crossing.speed_kmh, 1),
            "gap": crossing.headway_s, "leader": None if leader is None else leader.tracker_id,
            "leader_speed": None if leader is None or leader.speed_kmh is None
            else round(leader.speed_kmh, 1),
            "picture": code,
        }
