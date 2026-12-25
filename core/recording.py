"""What an operator's page needs to replay a recording: the time of day with its breaks, a small
copy of the video, and one HTML file with everything inside.

A project feeds :class:`PageClip` while the video runs and calls :func:`write_page` at the end.
The template holds the marks ``/*THEME*/``, ``/*PLAYER.CSS*/``, ``/*PLAYER.JS*/`` (the shared look
and the picture with its buttons: ``player.css``, ``player.js``), ``/*DATA*/null`` and
``/*CLIP*/``. Users: ``projects/zone-dwell-time/tables_page.py``,
``projects/footfall-heatmap/floor_page.py``, ``projects/queue-monitor/manager.py``.
"""

from __future__ import annotations

import base64
import hashlib
import json
import tempfile
import weakref
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from pydantic import Field, field_validator

from core.config import StrictModel
from core.desk import THEME, script_json
from core.video import VideoInfo, VideoWriter

PLAYER = Path(__file__).with_name("player.js")


class ClockPoint(StrictModel):
    """The time of day at one moment of the video."""

    at: float = Field(0.0, ge=0)
    """Seconds of the video."""
    time: str = "00:00:00"
    """``HH:MM:SS`` - quote it in YAML."""

    @field_validator("time")
    @classmethod
    def _readable(cls, value: str) -> str:
        parts = value.split(":")
        if len(parts) != 3 or not all(part.isdigit() for part in parts) \
                or int(parts[1]) > 59 or int(parts[2]) > 59:
            raise ValueError(f"expected HH:MM:SS, got {value!r}")
        return value

    @property
    def seconds(self) -> float:
        hours, minutes, seconds = (int(part) for part in self.time.split(":"))
        return hours * 3600 + minutes * 60 + seconds


def check_clock(points: Sequence[ClockPoint]) -> None:
    """The first point is the start of the video, and time only moves forward."""
    if not points or points[0].at != 0:
        raise ValueError("clock: the first entry must be at 0")
    for before, after in zip(points, points[1:], strict=False):
        if after.at <= before.at or after.seconds < before.seconds + after.at - before.at:
            raise ValueError("clock: entries must move forward, in the video and in time")


class Clock:
    """Turns seconds of the video into the time of day. The recording may have breaks: each point
    starts a new part."""

    def __init__(self, points: Sequence[ClockPoint]) -> None:
        check_clock(points)
        self.points = list(points)

    def part(self, seconds: float) -> int:
        """Which part of the recording a moment of the video belongs to."""
        return sum(point.at <= seconds + 1e-6 for point in self.points) - 1

    def day_time(self, seconds: float) -> float:
        """Seconds since midnight."""
        point = self.points[self.part(seconds)]
        return point.seconds + seconds - point.at

    def parts(self, length: float) -> list[list[float]]:
        """``[start, end, second of the video]`` of every part, in seconds of the day."""
        points = [point for point in self.points if point.at < length]
        ends = [point.at for point in points[1:]] + [length]
        return [[point.seconds, point.seconds + end - point.at, point.at]
                for point, end in zip(points, ends, strict=True)]


def hms(seconds: float) -> str:
    whole = int(seconds + 1e-6)
    return f"{whole // 3600}:{whole % 3600 // 60:02d}:{whole % 60:02d}"


def _discard(clip: VideoWriter, folder: tempfile.TemporaryDirectory) -> None:
    """Remove the temporary video; on Windows it must be closed first."""
    clip.close()
    folder.cleanup()


class PageClip:
    """A smaller copy of the video for the page, at most ``width`` wide and ``fps`` fast.

    With ``pace`` above 1 the copy is stored as a time lapse: browsers play a video at most 16
    times faster, and an hour needs more than that. The page divides by ``pace`` again.
    """

    def __init__(self, info: VideoInfo, width: int, fps: float, crf: int,
                 pace: float = 1.0) -> None:
        self.every = max(1, round(info.fps / fps))
        self.fps = info.fps / self.every
        self.pace = pace
        self.width = min(width, info.width)
        self.scale = self.width / info.width
        self.height = round(info.height * self.scale / 2) * 2
        folder = tempfile.TemporaryDirectory(prefix="page-clip-")
        self.path = Path(folder.name) / "clip.mp4"
        self.frames = 0
        self._writer = VideoWriter(self.path, self.fps * pace, crf)
        # The copy shows people: it goes even when the run is interrupted.
        self._discard = weakref.finalize(self, _discard, self._writer, folder)
        self._last: np.ndarray | None = None

    def add(self, frame: np.ndarray, index: int) -> None:
        """One picture for every ``every`` of the source's clock."""
        due = index // self.every + 1
        if due > self.frames:
            self._last = cv2.resize(frame, (self.width, self.height),
                                    interpolation=cv2.INTER_AREA)
        while self.frames < due:  # a live source skips frames; the copy keeps time
            self._writer.write(self._last)
            self.frames += 1

    def take(self) -> bytes:
        """The finished video. The temporary file is gone afterwards."""
        self._writer.close()
        data = self.path.read_bytes()
        self._discard()
        return data


def data_key(data: dict) -> str:
    """Answers stay in the browser under this key: another recording starts empty."""
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


def write_page(template: Path, out: Path, data: dict, clip: bytes, embed_mb: float
               ) -> dict[str, Path]:
    """Write the page. A video over ``embed_mb`` goes next to it instead of into it.

    Returns ``{"page": out}``, with ``"video"`` when there is a second file.
    """
    files = {"page": out}
    out.parent.mkdir(parents=True, exist_ok=True)
    if len(clip) > embed_mb * 1e6:
        files["video"] = out.with_suffix(".mp4")
        files["video"].write_bytes(clip)
        source = "file:" + files["video"].name
    else:
        source = base64.b64encode(clip).decode()
    page = template.read_text(encoding="utf-8")
    for mark, path in (("/*THEME*/", THEME), ("/*PLAYER.CSS*/", PLAYER.with_suffix(".css")),
                       ("/*PLAYER.JS*/", PLAYER)):
        if mark in page:
            page = page.replace(mark, path.read_text(encoding="utf-8"), 1)
    page = page.replace("/*DATA*/null", script_json({**data, "key": data_key(data)}), 1)
    out.write_bytes(page.replace("/*CLIP*/", source, 1).encode("utf-8"))
    return files
