"""The remote control page: the recording beside a small player that obeys the hands, the log of
every command and every held gesture that gave none, and the settings of the commands.

Written as ``<stem>_remote.html`` (``remote.html``) when the config has a ``page:`` section. The
page holds the tracked, smoothed gesture of every hand on every frame as ``logic.py`` found it.
The commands are worked out again in the page with the rule of ``logic.CommandMapper``, so that
another hold time, another wait or another command shows its effect at once.
"""

from __future__ import annotations

import base64
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import yaml
from logic import GESTURES, HAND_CONNECTIONS, NONE, RULE, HandState
from pydantic import Field

from core.config import StrictModel
from core.recording import PageClip, write_page

TEMPLATE = Path(__file__).with_name("remote.html")
FINE = 8
"""Landmarks are kept in eighths of a pixel of the page's video."""
PICTURE_PX = 150


class RemotePage(StrictModel):
    """The remote control page."""

    title: str = ""
    note: str = ""
    """Shown under the title: where the recording is from, its licence. Web addresses become
    links."""
    width: int = Field(960, ge=160)
    crf: int = Field(30, ge=0, le=51)
    fps: float = Field(25.0, gt=0)
    embed_mb: float = Field(20.0, ge=0)


def read_commands(path: Path) -> dict:
    """The file saved by the page, as overrides of the config: ``commands.map`` as a whole, so
    that a gesture without a command in the file has none."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    commands = data.get("commands") if isinstance(data, dict) else None
    if not isinstance(commands, dict) or not isinstance(commands.get("map"), dict):
        raise ValueError(f"{path}: expected a 'commands:' section with a 'map:'")
    return {f"commands.{key}": value for key, value in commands.items()}


def close_up(frame: np.ndarray, box: Sequence[float]) -> str:
    """A square picture of one hand with some room around it (base64 JPEG)."""
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    half = max(24.0, 0.8 * max(box[2] - box[0], box[3] - box[1]))
    height, width = frame.shape[:2]
    half = min(half, width / 2, height / 2)
    x, y = float(np.clip(x, half, width - half)), float(np.clip(y, half, height - half))
    scale = PICTURE_PX / (2 * half)
    matrix = np.float64([[scale, 0, -scale * (x - half)], [0, scale, -scale * (y - half)]])
    picture = cv2.warpAffine(frame, matrix, (PICTURE_PX, PICTURE_PX), flags=cv2.INTER_AREA,
                             borderMode=cv2.BORDER_REPLICATE)
    code = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]
    return base64.b64encode(code).decode("ascii")


class RemoteRecorder:
    """Collects the hands of every frame while the video runs."""

    def __init__(self, page: RemotePage, info) -> None:
        self.page = page
        self.rate = info.fps
        self.clip = PageClip(info, page.width, page.fps, page.crf)
        self.frames: list[list[list]] = []
        self.points: list[np.ndarray] = []
        self.holds: dict[int, tuple[str, int]] = {}
        self.pictures: dict[str, str] = {}

    def add(self, frame: np.ndarray, index: int, landmarks: Sequence[np.ndarray],
            states: Sequence[HandState], picture_after: int) -> None:
        """``picture_after``: a held gesture is pictured this many frames after it began, or on
        its last frame if it ends sooner."""
        self.clip.add(frame, index)
        self.frames.append([[s.hand, GESTURES.index(s.label), int(s.source == RULE), s.side,
                             round(float(s.score), 2)] for s in states])
        for points, state in zip(landmarks, states, strict=True):
            self.points.append(np.rint(points[:, :2] * self.clip.scale * FINE)
                               .clip(-32768, 32767).astype("<i2"))
            label, since = self.holds.get(state.hand, (None, index))
            if label != state.label:
                since = index
                self.holds[state.hand] = (state.label, index)
            if index - since <= picture_after:
                self.pictures[f"{state.hand}:{since}"] = close_up(frame, state.box)

    def data(self, commands, scene_cuts: Sequence[int], events: Sequence) -> dict:
        points = np.concatenate(self.points) if self.points else np.empty((0, 2), "<i2")
        return {
            "title": self.page.title, "note": self.page.note,
            "width": self.clip.width, "height": self.clip.height, "fps": self.clip.fps,
            "parts": [[0, len(self.frames) / self.rate, 0]], "start": 0,
            "rate": self.rate, "gestures": list(GESTURES), "none": GESTURES.index(NONE),
            "bones": [list(pair) for pair in HAND_CONNECTIONS], "fine": FINE,
            "frames": self.frames,
            "points": base64.b64encode(points.tobytes()).decode("ascii"),
            "cuts": list(scene_cuts), "pictures": self.pictures,
            "commands": {"hold": commands.hold_seconds, "wait": commands.cooldown_seconds,
                         "map": dict(commands.map)},
            "given": [[e.frame, e.hand, e.command] for e in events],
        }

    def write(self, out: Path, *measured) -> dict[str, Path]:
        """``measured``: the arguments of :meth:`data`."""
        return write_page(TEMPLATE, out, self.data(*measured), self.clip.take(),
                          self.page.embed_mb)
