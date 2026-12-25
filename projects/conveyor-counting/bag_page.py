"""The baggage register as a page, for the desk where passengers report a missing bag.

Turned on by the ``page:`` section of ``config-bags.yaml``. ``bag_pipeline.py`` finds the bags
first and feeds :class:`PageMaker` while the video runs a second time; ``<stem>_bags.html``
(``bags.html``) replays the belt with a number on every bag, shows the belt unrolled, finds bags by
colour, size and position, and keeps reports, tag numbers and who took a bag. It opens with a
double click and needs no server.
"""

from __future__ import annotations

import base64
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from bags import COLOURS, Bag, Unroller, alike, free_edges
from pydantic import Field

from core.config import StrictModel
from core.recording import PageClip, write_page
from core.video import VideoInfo

TEMPLATE = Path(__file__).with_name("bags.html")
CHECKS = {
    "hidden": "Somebody stood in front as it passed. Is this one bag?",
    "part": "It was never seen whole. Is this one bag?",
}
STEP_S = 0.2
"""The page gets the belt's movement and the height of the bags this often."""
ALIKE = 0.75
"""Bags this close in colour and size are shown to each other (``bags.alike``)."""


class BagPage(StrictModel):
    """The page's texts, and its small copies of the video and of the belt."""

    title: str = "Baggage register"
    note: str = ""
    """Shown under the title: what the recording is, its licence. Web addresses become links."""
    width: int = Field(960, ge=160)
    fps: float = Field(30.0, gt=0)
    crf: int = Field(30, ge=0, le=51)
    embed_mb: float = Field(40.0, ge=0)
    """A larger video is written next to the page instead of into it."""
    belt_height: int = Field(140, ge=40, le=600)
    """Height of the unrolled belt in pixels."""


def for_own_video(page: BagPage | None) -> BagPage | None:
    """The page for another video than the sample, which the note is about."""
    return None if page is None else page.model_copy(update={"note": ""})


def jpeg(picture: np.ndarray, quality: int = 82) -> bytes:
    ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("OpenCV could not write a JPEG")
    return data.tobytes()


def cut_out(frame: np.ndarray, box: Sequence[float], margin: float, size: int = 460) -> bytes:
    """A bag with some belt around it, as a JPEG at most ``size`` pixels long."""
    height, width = frame.shape[:2]
    pad = margin * max(box[2] - box[0], box[3] - box[1])
    x0, y0 = max(0, int(box[0] - pad)), max(0, int(box[1] - pad))
    x1, y1 = min(width, int(box[2] + pad) + 1), min(height, int(box[3] + pad) + 1)
    part = frame[y0:y1, x0:x1]
    scale = min(1.0, size / max(part.shape[:2]))
    if scale < 1:
        part = cv2.resize(part, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return jpeg(part)


def whole(box: Sequence[float], width: float) -> bool:
    return all(free_edges(box, width))


def swatch_lab(colour: str) -> list[float]:
    """The CIELAB values of ``#rrggbb``."""
    rgb = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lab = cv2.cvtColor(np.array([[rgb[::-1]]], np.float32), cv2.COLOR_BGR2LAB)[0, 0]
    return [round(float(v), 1) for v in lab]


def hidden_spans(bag: Bag, travel: np.ndarray, width: float, fps: float) -> list[list[float]]:
    """When it was in the picture but not to be seen, in seconds; gaps under 0.2 s are left out."""
    middle = bag.middle + travel
    inside = (middle > 0) & (middle < width)
    clear = {s.frame for s in bag.seen if bag.clear(s, width)}
    spans, start = [], None
    for frame in range(len(travel) + 1):
        lost = frame < len(travel) and inside[frame] and frame not in clear
        if lost and start is None:
            start = frame
        elif not lost and start is not None:
            if frame - start >= 0.2 * fps:
                spans.append([round(start / fps, 2), round(frame / fps, 2)])
            start = None
    return spans


class PageMaker:
    """Collects the page's pictures while the video runs a second time."""

    def __init__(self, page: BagPage, info: VideoInfo, travel: np.ndarray, line: int,
                 bags: Sequence[Bag]) -> None:
        self.page, self.info, self.travel, self.line, self.bags = page, info, travel, line, bags
        self.clip = PageClip(info, page.width, page.fps, page.crf)
        top = min((bag.top for bag in bags), default=0.0)
        bottom = max((bag.bottom for bag in bags), default=float(info.height))
        pad = 0.12 * (bottom - top)
        self.top, self.bottom = max(0, int(top - pad)), min(info.height, int(bottom + pad) + 1)
        self.scale = page.belt_height / (self.bottom - self.top)
        self.pieces: dict[int, bytes] = {}
        self.unroller = Unroller(travel, line, info.width, self.top, self.bottom, self._piece)

    def add(self, frame: np.ndarray, index: int) -> None:
        self.clip.add(frame, index)
        self.unroller.add(frame, index)

    def _piece(self, number: int, picture: np.ndarray) -> None:
        size = max(1, round(picture.shape[1] * self.scale)), self.page.belt_height
        self.pieces[number] = jpeg(cv2.resize(picture, size, interpolation=cv2.INTER_AREA), 76)

    def data(self, rows: Sequence[dict], fps: float) -> dict:
        """Everything the page shows. Places are pixels of the page's video."""
        clip, scale = self.clip, self.clip.scale
        length = len(self.travel)
        every = max(1, round(STEP_S * fps))
        ticks = list(range(0, length, every))

        def heights(bag: Bag) -> list[list[float]]:
            """Top and bottom about once a second: the camera may drift."""
            step = max(1, round(fps))
            frames = {s.frame // step: s for s in bag.seen
                      if bag.clear(s, self.info.width)} \
                or {0: bag.seen[0]}
            return [[round(s.frame / fps, 2), round(s.box[1] * scale, 1),
                     round(s.box[3] * scale, 1)] for _, s in sorted(frames.items())]

        found = []
        for bag, row in zip(self.bags, rows, strict=True):
            near = sorted(((alike(row["lab"], other["lab"], bag.size, mate.size), other["bag"])
                           for mate, other in zip(self.bags, rows, strict=True)
                           if other["bag"] != row["bag"]))
            found.append({
                "id": f"b{row['bag']}", "no": row["bag"], "t": row["passes_s"],
                "before": row["before"], "left": round(bag.left * scale, 1),
                "right": round(bag.right * scale, 1), "ys": heights(bag),
                "hidden": hidden_spans(bag, self.travel, self.info.width, fps),
                "colour": row["colour"], "or": row["or"], "lab": row["lab"],
                "size": row["size"], "w": round(row["width_px"] * scale),
                "h": round(row["height_px"] * scale), "stands": row["stands"],
                "asks": [CHECKS[name] for name in row["check"]],
                "like": [f"b{number}" for far, number in near[:3] if far <= ALIKE],
                "photo": base64.b64encode(row["photo"]).decode()})
        return {
            "title": self.page.title, "note": self.page.note, "fps": round(clip.fps, 5),
            "pace": 1, "width": clip.width, "height": clip.height, "start": 0,
            "parts": [[0, round(max(length, 1) / fps, 4), 0]],
            "line": round(self.line * scale, 1), "step": round(every / fps, 5),
            "travel": [round(float(self.travel[k]) * scale, 1) for k in ticks],
            "right": bool(length and self.travel[-1] >= 0),
            "colours": {name: {"hex": code, "lab": swatch_lab(code)}
                        for name, code in COLOURS.items()},
            "belt": {"left": round(self.unroller.left * scale, 1),
                     "width": round(self.unroller.length * scale, 1),
                     "height": round((self.bottom - self.top) * scale, 1),
                     "top": round(self.top * scale, 1),
                     "piece": round(Unroller.PIECE * scale, 3),
                     "pieces": [base64.b64encode(self.pieces.get(n, b"")).decode()
                                for n in range(max(self.pieces, default=-1) + 1)]},
            "bags": found,
        }

    def finish(self, out: Path, rows: Sequence[dict], fps: float) -> dict[str, Path]:
        self.unroller.finish()
        return write_page(TEMPLATE, out, self.data(rows, fps), self.clip.take(),
                          self.page.embed_mb)
