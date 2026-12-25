"""Close approaches: every object with its closest distance as a record, and an alarm limit that a
person can move while the number of alarms follows.

Turned on by a ``page:`` section in the config. While the video is drawn,
:class:`ApproachRecorder` keeps where every object was, its distance on every frame, its picture at
the closest point, and reduced copies of the video and of the depth maps. At the end it writes
``<stem>_approaches.html`` (``approaches.html``), which opens with a double click and needs no
server.

The page repeats one rule of ``logic.py`` in its own script, ``AlertMonitor``, so that the alarms
can follow the limit. ``tests/test_depth_distance_page.py`` compares the two.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np
from logic import ObjectRecord
from pydantic import Field, model_validator

from core.config import StrictModel
from core.recording import PageClip, write_page
from core.video import VideoInfo

TEMPLATE = Path(__file__).with_name("approaches.html")
PICTURE_WH = (352, 220)
EDGE_PX = 3
"""A box this close to the border of the picture belongs to an object that is cut by it."""
DEPTH_COLOURS = ("#07040f", "#2a2060", "#6f45f2", "#f8608d", "#ffe9ee")  # far to near


class Checked(StrictModel):
    """What was really there when the program read a distance, from a check on this camera."""

    reads: tuple[float, float]
    """Readings from .. to."""
    really: tuple[float, float]
    """Real distances of the middle 80 % of the checks."""
    checks: int = Field(ge=1)
    objects: int = Field(ge=1)
    """The checks are of so many different objects."""

    @model_validator(mode="after")
    def _ordered(self) -> Checked:
        if self.reads[0] >= self.reads[1] or self.really[0] > self.really[1]:
            raise ValueError("page.checked: the first number must be the smaller one")
        return self


class ApproachPage(StrictModel):
    """The page of close approaches."""

    title: str = ""
    note: str = ""
    """Shown under the title: where the video is from, its licence, what the page cannot say. Web
    addresses become links."""
    checked: list[Checked] = Field(default_factory=list)
    """For distances as a range. Belongs to one camera, like ``depth.reference``."""
    width: int = Field(960, ge=160)
    depth_width: int = Field(640, ge=160)
    fps: float = Field(15.0, gt=0)
    crf: int = Field(28, ge=0, le=51)
    embed_mb: float = Field(60.0, ge=0)
    """A larger video is written next to the page instead of into it, without the depth maps."""

    def for_another_camera(self) -> ApproachPage:
        """Without what is only true for the sample."""
        return self.model_copy(update={"title": "", "note": "", "checked": []})


def depth_palette() -> np.ndarray:
    """256 colours (BGR) from far to near."""
    stops = np.array([[int(c[i:i + 2], 16) for i in (5, 3, 1)] for c in DEPTH_COLOURS], float)
    where = np.linspace(0, 255, len(stops))
    return np.stack([np.interp(np.arange(256), where, channel) for channel in stops.T],
                    axis=1).round().astype(np.uint8)


class ApproachRecorder:
    """Notes what the page needs while the video is drawn, and writes the page."""

    def __init__(self, page: ApproachPage, info: VideoInfo) -> None:
        self.page = page
        self.info = info
        self.clip = PageClip(info, page.width, page.fps, page.crf)
        self.depth_clip = PageClip(info, page.depth_width, page.fps, page.crf)
        self.frames: list[int] = []
        self.seen: list[list[list[float]]] = []
        """Per frame ``[tracker id, distance]`` of every object that has one: what the alarms
        go by."""
        self.boxes: dict[int, list[list]] = {}
        """Tracker id -> ``[picture of the page's video, x0, y0, x1, y1, cut, distance]`` in its
        pixels; cut: the box touches the border of the picture."""
        self.closest: dict[int, tuple[float, float, bool, np.ndarray]] = {}
        """Tracker id -> model units, the distance shown then, cut, picture at that moment."""
        self._palette = depth_palette()
        self._range: tuple[float, float] | None = None
        self._depth: np.ndarray | None = None
        self._coloured: np.ndarray | None = None

    def add(self, frame: np.ndarray, index: int, tracker_ids: Sequence[int], boxes: np.ndarray,
            distances: Mapping[int, float | None], scale: float, depth: np.ndarray) -> None:
        """Feed one frame: the smoothed distances as shown, and the depth map they come from."""
        self.clip.add(frame, index)
        self.depth_clip.add(self._colour(depth), index)
        self.frames.append(index)
        self.seen.append([[int(i), float(distances[i])] for i in tracker_ids
                          if distances[i] is not None])
        height, width = frame.shape[:2]
        shown, zoom = index // self.clip.every, self.clip.scale
        for i, box in zip(tracker_ids, boxes, strict=True):
            x0, y0, x1, y1 = (float(v) for v in box)
            cut = (x0 <= EDGE_PX or y0 <= EDGE_PX or x1 >= width - EDGE_PX
                   or y1 >= height - EDGE_PX)
            distance = distances[i]
            mine = self.boxes.setdefault(int(i), [])
            if not mine or mine[-1][0] != shown:
                mine.append([shown, *(round(v * zoom) for v in (x0, y0, x1, y1)), int(cut),
                             None if distance is None else round(float(distance), 2)])
            if distance is None:
                continue
            units = distance / scale
            if int(i) not in self.closest or units < self.closest[int(i)][0]:
                self.closest[int(i)] = (units, float(distance), cut, _picture(frame, box))

    def _colour(self, depth: np.ndarray) -> np.ndarray:
        """The depth map as a picture, bright is near. Its range is fixed on the first map, as in
        the annotated video."""
        if depth is self._depth:
            return self._coloured
        size = (self.depth_clip.width, self.depth_clip.height)
        logs = np.log(np.clip(np.nan_to_num(cv2.resize(depth, size, interpolation=cv2.INTER_AREA),
                                            nan=1e-3), 1e-3, None))
        if self._range is None:
            low, high = np.percentile(logs, [2, 98])
            self._range = (float(low), float(max(high, low + 1e-3)))
        low, high = self._range
        near = 1 - np.clip((logs - low) / (high - low), 0, 1)
        self._depth = depth
        # Back to the size of the frame, which is what the copy of the video expects.
        self._coloured = cv2.resize(self._palette[(near * 255).astype(np.uint8)],
                                    self.info.resolution_wh, interpolation=cv2.INTER_LINEAR)
        return self._coloured

    # -- the page --------------------------------------------------------------------------

    def write(self, out: Path, data: dict) -> dict[str, Path]:
        clip, depth = self.clip.take(), self.depth_clip.take()
        code = "" if len(clip) > self.page.embed_mb * 1e6 else base64.b64encode(depth).decode()
        return write_page(TEMPLATE, out, {**data, "depth": code}, clip, self.page.embed_mb)

    def data(self, records: Sequence[ObjectRecord], class_names: Mapping[int, str], scale: float,
             unit: str, limit: float | None, margin: float, max_gap_s: float, near: float,
             min_samples: int) -> dict:
        """Everything the page shows. ``records`` are those of the summary, with the objects seen
        too briefly for it; ``limit``, ``margin`` and ``max_gap_s`` are the alarm's settings."""
        objects = [self._object(record, class_names, scale, min_samples) for record in records]
        length = (self.frames[-1] + 1) / self.info.fps if self.frames else 1 / self.info.fps
        nearest = min((o for o in objects if not o["brief"]), key=lambda o: o["closest"],
                      default=None)
        return {
            "title": self.page.title, "note": self.page.note,
            "width": self.clip.width, "height": self.clip.height,
            "fps": round(self.clip.fps, 4), "pace": 1, "parts": [[0, round(length, 3), 0]],
            "start": 0.0 if nearest is None else nearest["at"],
            "source_fps": self.info.fps, "unit": unit,
            "limit": limit, "margin": margin, "max_gap": max_gap_s, "near": near,
            "checked": [entry.model_dump(mode="json") for entry in self.page.checked],
            "frames": self.frames, "seen": self.seen, "objects": objects,
            "boxes": self.boxes,
        }

    def _object(self, record: ObjectRecord, class_names: Mapping[int, str], scale: float,
                min_samples: int) -> dict:
        _, shown, cut, picture = self.closest[record.tracker_id]
        code = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()
        return {
            "id": record.tracker_id,
            "kind": class_names.get(int(record.class_id), str(record.class_id)),
            "from": round(record.first_s, 3), "to": round(record.last_s, 3),
            "closest": round(record.min_distance * scale, 1),
            "mean": round(record.mean_distance * scale, 1),
            "at": round(record.closest_time, 3), "near_s": round(record.near_s, 2),
            # While the scale is still being fitted the alarm goes by another number.
            "shown": round(shown, 1), "cut": cut,
            "brief": len(record.distances) < min_samples,
            "picture": base64.b64encode(code).decode(),
        }


def _picture(frame: np.ndarray, box: np.ndarray) -> np.ndarray:
    """The object with some of its surroundings."""
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = (float(v) for v in box)
    ratio = PICTURE_WH[0] / PICTURE_WH[1]
    w = min(width, height * ratio, max((x1 - x0) * 1.35, (y1 - y0) * 1.35 * ratio, 96.0))
    h = w / ratio
    left = int(np.clip((x0 + x1 - w) / 2, 0, width - w))
    top = int(np.clip((y0 + y1 - h) / 2, 0, height - h))
    crop = frame[top:top + max(1, round(h)), left:left + max(1, round(w))]
    return cv2.resize(crop, PICTURE_WH, interpolation=cv2.INTER_AREA)
