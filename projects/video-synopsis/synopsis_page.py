"""The review page: the composite and the original recording next to each other, every vehicle with
its real time, what was left out, and a list of vehicles for a case.

Turned on by a ``page:`` section in the config. :class:`SynopsisRecorder` keeps a small copy of the
original while it is analysed, where every tracked vehicle was, and draws the composite once more
without the labels that are burnt into ``<stem>_annotated.mp4``, because the page has its own. At
the end it writes ``<stem>_synopsis.html`` (``synopsis.html``), which opens with a double click and
needs no server.

There is no page when the run falls back to the original: there is no composite to review then.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np
from logic import Patch, Plan
from pydantic import Field

from core.config import StrictModel
from core.recording import PageClip, write_page
from core.video import VideoInfo

TEMPLATE = Path(__file__).with_name("synopsis.html")
PICTURE_WIDTH = 240


class SynopsisPage(StrictModel):
    """The review page."""

    title: str = ""
    note: str = ""
    """Shown under the title: where the video is from, its licence, what the page cannot say. Web
    addresses become links."""
    width: int = Field(960, ge=160)
    original_width: int = Field(640, ge=160)
    fps: float = Field(15.0, gt=0)
    crf: int = Field(29, ge=0, le=51)
    embed_mb: float = Field(60.0, ge=0)
    """A larger video is written next to the page instead of into it."""


def jpeg(image: np.ndarray, quality: int = 80) -> str:
    code = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    return base64.b64encode(code.tobytes()).decode()


class SynopsisRecorder:
    """Notes what the page needs during the run, and writes the page."""

    def __init__(self, page: SynopsisPage, info: VideoInfo) -> None:
        self.page = page
        self.info = info
        self.original = PageClip(info, page.original_width, page.fps, page.crf)
        self.composite: PageClip | None = None
        self.background: np.ndarray | None = None
        self.places: dict[int, list[list[int]]] = {}
        """Vehicle -> ``[source frame, x0, y0, x1, y1, partly hidden]``, in pixels of the page's
        composite, for every frame it was seen in."""
        self.pictures: dict[int, str] = {}

    def observe(self, frame: np.ndarray, index: int) -> None:
        self.original.add(frame, index)

    def keep(self, crops: Mapping[int, Sequence[Patch]], vehicles: Sequence[int]) -> None:
        """Places and one picture of each vehicle, before the pipeline drops the crops of those
        that are not in the composite."""
        scale = min(self.page.width, self.info.width) / self.info.width
        for key in vehicles:
            patches = crops.get(key, [])
            self.places[key] = [
                [p.source, *(round(v * scale) for v in (p.left, p.top, p.right, p.bottom)),
                 int(bool(p.partial))] for p in patches]
            if patches:
                best = max(patches, key=self._seen).image
                size = (PICTURE_WIDTH, max(1, round(best.shape[0] * PICTURE_WIDTH / best.shape[1])))
                self.pictures[key] = jpeg(cv2.resize(best, size, interpolation=cv2.INTER_AREA))

    def _seen(self, p: Patch) -> float:
        """Size of a view; much less where the vehicle is partly hidden or cut off."""
        whole = p.left > 2 and p.top > 2 and (p.right < self.info.width - 2
                                              and p.bottom < self.info.height - 2)
        return p.mask.size * (1.0 if whole else 0.2) * (0.3 if p.partial else 1.0)

    def replay(self, background: np.ndarray, slot: Sequence[tuple[int, Patch]], index: int
               ) -> None:
        """One frame of the composite without labels."""
        if self.composite is None:
            self.composite = PageClip(self.info, self.page.width, self.page.fps, self.page.crf)
            self.background = cv2.resize(background, (self.composite.width, self.composite.height),
                                         interpolation=cv2.INTER_AREA)
        scene = background.copy()
        for _, p in slot:
            cv2.copyTo(p.image, p.mask, scene[p.top:p.bottom, p.left:p.right])
        self.composite.add(scene, index)

    # -- the page --------------------------------------------------------------------------

    def write(self, out: Path, rows: Sequence[dict], plan: Plan, frames: int) -> dict[str, Path]:
        data = self.data(rows, plan, frames)
        original, files = self.original.take(), {}
        if len(original) > self.page.embed_mb * 1e6:
            files["original"] = out.with_name(f"{out.stem}_original.mp4")
            files["original"].write_bytes(original)
            data["original"] = "file:" + files["original"].name
        else:
            data["original"] = base64.b64encode(original).decode()
        return {**write_page(TEMPLATE, out, data, self.composite.take(), self.page.embed_mb),
                **files}

    def data(self, rows: Sequence[dict], plan: Plan, frames: int) -> dict:
        """Everything the page shows. Places are in pixels of the page's composite, times in
        seconds of the original; ``offset`` is source frame minus replay frame, ``None`` for a
        vehicle that is not in the composite."""
        clip = self.composite
        return {
            "title": self.page.title, "note": self.page.note,
            "width": clip.width, "height": clip.height, "fps": round(clip.fps, 4), "pace": 1,
            "parts": [[0, round(plan.frames / self.info.fps, 3), 0]], "start": 0,
            "source_fps": self.info.fps, "every": clip.every, "length": frames / self.info.fps,
            "background": jpeg(self.background, 88),
            "vehicles": [self._vehicle(row, plan) for row in rows],
        }

    def _vehicle(self, row: Mapping, plan: Plan) -> dict:
        key = row["vehicle"]
        return {
            "id": key, "ids": row["tracker_ids"], "kind": row["class"], "status": row["status"],
            "origin": row["origin"], "destination": row["destination"],
            "first": row["first_frame"], "last": row["last_frame"],
            "from": row["first_seen_s"], "to": row["last_seen_s"],
            "seen": row["visible_frames"], "hidden": row["partial_frames"],
            "missing": row["missing_frames"], "offset": plan.offsets.get(key),
            "places": self.places.get(key, []), "picture": self.pictures.get(key, ""),
        }
