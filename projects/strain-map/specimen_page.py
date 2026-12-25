"""The specimen page: gauges placed after the test, the bands the program found, one record.

Turned on by a ``page:`` section in the config. While the frames are measured,
:class:`SpecimenRecorder` keeps the tracked grid and a copy of the video, turned so that the strip
lies flat. At the end it writes ``<stem>_specimen.html`` (``specimen.html``). The page works out
every gauge itself from the tracked grid, so a point, an area or an extensometer can be placed when
the test is long over. It opens with a double click and needs no server.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Collection
from pathlib import Path
from typing import Annotated, Literal

import cv2 as cv
import numpy as np
from bands import BandRules, find_bands
from logic import CELLS, COLS, ROWS
from pydantic import Field, model_validator

from core.config import StrictModel
from core.recording import PageClip, write_page
from core.video import VideoInfo

TEMPLATE = Path(__file__).with_name("specimen.html")
LOST = 0xFFFF
"""A cell without a measurement. The others hold ``(percent + 5) * 1000``."""
CORNERS = {"point": 1, "extensometer": 2, "area": 2}
REASONS = {
    "dark_gap": "a wide dark region crosses the middle",
    "sparse_grid": f"fewer than {int(np.ceil(0.8 * CELLS))} of {CELLS} cells were found again",
    "few_spans": "fewer than 5 of 9 lines could be followed from end to end",
}
Fraction = Annotated[float, Field(ge=0, le=1)]


class Gauge(StrictModel):
    """A place on the strip, in fractions of the measured part in frame 0: along it from the left
    end, across it from the upper edge. An area and an extensometer have two corners or ends."""

    name: str = Field(min_length=1, max_length=40)
    kind: Literal["point", "area", "extensometer"]
    at: list[tuple[Fraction, Fraction]]

    @model_validator(mode="after")
    def _complete(self) -> Gauge:
        if len(self.at) != CORNERS[self.kind]:
            raise ValueError(f"{self.kind}: expected {CORNERS[self.kind]} place(s) in 'at'")
        return self


class SpecimenPage(StrictModel):
    """The operator's page."""

    title: str = ""
    note: str = ""
    """Shown under the title: where the video is from, its licence. Web addresses become links."""
    gauges: list[Gauge] = Field(default_factory=list)
    """Gauges that are on the page from the start. More can be placed there."""
    scale: float = Field(24.0, gt=0)
    """Upper end of the colour scale in percent; it can be changed on the page."""
    bands: BandRules = Field(default_factory=BandRules)
    width: int = Field(1200, ge=160)
    crf: int = Field(25, ge=0, le=51)
    embed_mb: float = Field(60.0, ge=0)
    """A larger video is written next to the page instead of into it."""

    def for_other_video(self, given: Collection[str] = ()) -> SpecimenPage:
        """Without the title, note and gauges that are about the sample, except the keys
        ``given`` on the command line (``page.note`` ...)."""
        empty = {"title": "", "note": "", "gauges": []}
        return self.model_copy(update={key: value for key, value in empty.items()
                                       if f"page.{key}" not in given})


def read_gauges(path: Path) -> list[dict]:
    """The gauges of a file saved on the page (``--gauges``)."""
    try:
        gauges = json.loads(path.read_text(encoding="utf-8"))["gauges"]
        return [Gauge.model_validate(gauge).model_dump(mode="json") for gauge in gauges]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path} is not a gauge file of the specimen page: {error}") from error


def packed(array: np.ndarray, kind: str) -> str:
    return base64.b64encode(array.astype(kind).tobytes()).decode()


class SpecimenRecorder:
    """Keeps what the page needs, frame by frame."""

    def __init__(self, page: SpecimenPage, info: VideoInfo) -> None:
        self.page = page
        self.fps = info.fps
        long, short = max(info.width, info.height), min(info.width, info.height)
        flat = VideoInfo(width=long, height=short, fps=info.fps, total_frames=info.total_frames)
        self.short = short
        self.clip = PageClip(flat, page.width, info.fps, page.crf)
        self.points: list[np.ndarray] = []
        self.good: list[np.ndarray] = []

    def add(self, frame: np.ndarray, index: int, points: np.ndarray, good: np.ndarray) -> None:
        """One upright grey frame, the tracked grid and which of its points are supported."""
        flat = cv.rotate(frame, cv.ROTATE_90_COUNTERCLOCKWISE)
        self.clip.add(cv.cvtColor(flat, cv.COLOR_GRAY2BGR), index)
        self.points.append(points.copy())
        self.good.append(good.copy())

    def finish(self, output_dir: Path, stem: str, rows: list[dict], readings: list
               ) -> dict[str, Path]:
        written = write_page(TEMPLATE, output_dir / f"{stem}_specimen.html",
                             self.page_data(rows, readings), self.clip.take(), self.page.embed_mb)
        names = {"page": "specimen page", "video": "specimen video"}
        return {names[key]: path for key, path in written.items()}

    def page_data(self, rows: list[dict], readings: list) -> dict:
        """Everything the page shows. Lengths are pixels of the source, seen with the strip lying
        flat; ``readings`` is one :class:`logic.Reading` per frame, ``None`` for the first."""
        count = len(rows)
        local = np.array([np.zeros((ROWS - 2, COLS)) if reading is None else reading.local
                          for reading in readings])
        grid = np.array(self.points, dtype=float)
        flat = np.stack([grid[..., 1], self.short - 1 - grid[..., 0]], axis=-1)
        moved = np.nan_to_num(flat - flat[0])
        unit = max(float(np.abs(moved).max()) / 32000, 1e-6)
        cells = np.where(np.isfinite(local), np.round((local + 5) * 1000), LOST)
        page = self.page
        measured = [row["frame"] for row in rows if row["gauge_percent"] is not None]
        return {
            "title": page.title, "note": page.note, "fps": round(self.clip.fps, 4), "pace": 1,
            "width": self.clip.width, "height": self.clip.height, "scale": self.clip.scale,
            "parts": [[0, round(count / self.fps, 4), 0]],
            "start": round((measured[-1] if measured else 0) / self.fps, 4),
            "rows": ROWS, "cols": COLS, "unit": unit, "origin": np.round(flat[0], 4).tolist(),
            "moved": packed(np.round(moved / unit), "<i2"),
            "good": packed(np.packbits(np.array(self.good, dtype=bool), axis=1), "u1"),
            "cells": packed(cells, "<u2"),
            "overall": [None if row["gauge_percent"] is None else round(row["gauge_percent"], 5)
                        for row in rows],
            "status": [row["status"] for row in rows],
            "valid": [row["valid_cells"] for row in rows],
            "reasons": REASONS, "range": page.scale, "rules": page.bands.model_dump(),
            "bands": find_bands(local, page.bands),
            "gauges": [gauge.model_dump(mode="json") for gauge in page.gauges],
        }
