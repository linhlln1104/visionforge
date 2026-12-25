"""The herd check as a page, for whoever has to know that all animals are there.

Turned on by the ``page:`` section of ``config-herd.yaml``. ``herd_pipeline.py`` finds the animals
first and feeds :class:`PageMaker` while the video runs a second time; ``<stem>_herd.html``
(``herd.html``) replays the pasture with a number on every animal, compares the herd with the herd
book by number and by coat, and keeps the rounds. It opens with a double click, without a server.
"""

from __future__ import annotations

import base64
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from herd import COATS
from pydantic import Field

from core.config import StrictModel
from core.recording import PageClip, write_page
from core.video import VideoInfo

TEMPLATE = Path(__file__).with_name("herd.html")


class HerdPage(StrictModel):
    """The page's texts, and its small copy of the video."""

    title: str = "Herd check"
    note: str = ""
    """Shown under the title: what the recording is, its licence. Web addresses become links."""
    expected: int | None = Field(None, ge=0)
    """How many animals there should be. The herd book on the page has the last word."""
    apart: float = Field(2.5, gt=0)
    """This many body lengths from the nearest other animal: it stands apart."""
    width: int = Field(1280, ge=160)
    fps: float = Field(10.0, gt=0)
    crf: int = Field(32, ge=0, le=51)
    embed_mb: float = Field(40.0, ge=0)
    """A larger video is written next to the page instead of into it."""


def for_own_video(page: HerdPage | None) -> HerdPage | None:
    """The page for another video than the sample, which the note is about."""
    return None if page is None else page.model_copy(update={"note": "", "expected": None})


def jpeg(picture: np.ndarray, quality: int = 84) -> bytes:
    ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("OpenCV could not write a JPEG")
    return data.tobytes()


def question(name: str, other: int | None, animal: str) -> str:
    """What the page asks about an animal the program is not sure of."""
    return {"weak": f"It was found with little certainty. Is this one {animal}?",
            "edge": "It stands at the edge of the picture. Others may stand beyond it.",
            "pair": f"It stands flank to flank with No. {other}. Are these two animals?"}[name]


class PageMaker:
    """Collects the page's video while the recording runs a second time."""

    def __init__(self, page: HerdPage, info: VideoInfo) -> None:
        self.page, self.info = page, info
        self.clip = PageClip(info, page.width, page.fps, page.crf)

    def add(self, frame: np.ndarray, index: int) -> None:
        self.clip.add(frame, index)

    def data(self, rows: Sequence[dict], places: np.ndarray, ways: Sequence[np.ndarray],
             on_move: np.ndarray, unit: float, step_s: float, seconds: float,
             noun: tuple[str, str]) -> dict:
        """Everything the page shows. Places are on the field, in pixels of the page's video;
        ``ways`` lead from there to the pictures."""
        clip = self.clip
        scale = clip.width / self.info.width, clip.height / self.info.height
        big = np.diag([*scale, 1.0])
        small = np.linalg.inv(big)
        animals = [{
            "id": f"a{row['animal']}", "no": row["animal"], "coat": row["coat"], "or": row["or"],
            "at": [[round(float(x * scale[0]), 1), round(float(y * scale[1]), 1)]
                   for x, y in places[k]],
            "walked": round(row["walked"], 2),
            "asks": [question(name, other, noun[0]) for name, other in row["checks"]],
            "photo": base64.b64encode(row["photo"]).decode()} for k, row in enumerate(rows)]
        return {
            "title": self.page.title, "note": self.page.note, "fps": round(clip.fps, 5), "pace": 1,
            "width": clip.width, "height": clip.height, "start": 0,
            "parts": [[0, round(max(seconds, 1 / clip.fps), 4), 0]],
            "step": round(step_s, 5), "unit": round(unit * scale[0], 2),
            "ways": [[float(f"{v:.6g}") for v in (big @ way @ small).ravel()] for way in ways],
            "moving": [int(n) for n in on_move.sum(axis=0)],
            "coats": list(COATS), "one": noun[0], "many": noun[1],
            "expected": self.page.expected, "apart": self.page.apart, "animals": animals,
        }

    def finish(self, out: Path, data: dict) -> dict[str, Path]:
        return write_page(TEMPLATE, out, data, self.clip.take(), self.page.embed_mb)
