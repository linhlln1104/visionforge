"""The page check: a clerk looks at the four edges and the small print, approves the page or asks
for a new recording, blacks out what must not be filed and saves the picture.

Written as ``<stem>_case.html`` (``case.html``) when the config has a ``page:`` section. The page
holds the chosen page and a few other frames that passed every check, each as a PNG with a strip
of the table around it, and a small copy of the recording with the outline and the measurements
of every frame. All of it comes from ``logic.py``; nothing is decided here.
"""

from __future__ import annotations

import base64
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from logic import (
    MIN_DETAIL,
    MIN_EDGE_SUPPORT,
    MIN_LOCAL_PAGE,
    MIN_SHARPNESS,
    SIZE,
    TRIM,
    Decision,
    Observation,
    rectify,
    side_support,
    tile_variance,
)
from pydantic import Field

from core.config import StrictModel
from core.recording import PageClip, write_page

TEMPLATE = Path(__file__).with_name("case.html")
MARGIN = 40
"""Pixels of the table kept around the straightened page, so that a person sees its edges."""
PASSED = ("candidate", "alternate")


class CasePage(StrictModel):
    """The clerk's page."""

    title: str = ""
    note: str = ""
    """Shown under the title: where the recording is from, its licence. Web addresses become
    links."""
    others: int = Field(5, ge=0, le=20)
    """At most this many other frames that passed the checks can be picked instead."""
    apart_s: float = Field(0.25, ge=0)
    """Seconds between two frames on offer: neighbours show the same picture."""
    width: int = Field(960, ge=160)
    crf: int = Field(30, ge=0, le=51)
    embed_mb: float = Field(20.0, ge=0)


def offers(observations: Sequence[Observation], decision: Decision, times: Sequence[float],
           others: int, apart_s: float) -> list[int]:
    """The chosen frame, then the best others that passed, each ``apart_s`` from the rest."""
    if decision.chosen is None:
        return []
    passed = [i for i, state in enumerate(decision.states) if state in PASSED]
    picked = [decision.chosen]
    for i in sorted(passed, key=lambda i: observations[i].rank, reverse=True):
        if len(picked) > others:
            break
        if all(abs(times[i] - times[j]) >= apart_s - 1e-6 for j in picked):
            picked.append(i)
    return picked


def sheet(frame: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """The straightened page with ``MARGIN`` pixels of its surroundings. The page itself is
    exactly the picture the project saves."""
    w, h = SIZE
    corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]) + MARGIN
    matrix = cv2.getPerspectiveTransform(quad, corners)
    wide = cv2.warpPerspective(frame, matrix, (w + 2 * MARGIN, h + 2 * MARGIN))
    wide[MARGIN:MARGIN + h, MARGIN:MARGIN + w] = rectify(frame, quad)
    return wide


def print_spots(page: np.ndarray) -> list[list[int]]:
    """Centres ``[x, y]`` of the parts of the page with print on them, the densest first."""
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)[TRIM:-TRIM, TRIM:-TRIM]
    detail = tile_variance(cv2.Laplacian(gray, cv2.CV_32F))
    tile_h, tile_w = gray.shape[0] // 6, gray.shape[1] // 6
    order = sorted(np.argwhere(detail > MIN_DETAIL).tolist(), key=lambda t: -detail[t[0], t[1]])
    return [[TRIM + round((column + 0.5) * tile_w), TRIM + round((row + 0.5) * tile_h)]
            for row, column in order]


class CaseRecorder:
    """Collects the pictures for the page while the video is replayed."""

    def __init__(self, page: CasePage, info, picked: Sequence[int]) -> None:
        self.page = page
        self.clip = PageClip(info, page.width, info.fps, page.crf)
        self.picked = list(picked)
        self.sheets: dict[int, dict] = {}

    def add(self, frame: np.ndarray, index: int, quad: np.ndarray | None) -> None:
        self.clip.add(frame, index)
        if index in self.picked:
            wide = sheet(frame, quad)
            self.sheets[index] = {
                "frame": index,
                "png": base64.b64encode(cv2.imencode(".png", wide)[1]).decode("ascii"),
                "sides": [round(float(side), 2) for side in side_support(frame, quad)],
                "spots": print_spots(rectify(frame, quad)),
            }

    def data(self, stem: str, observations: Sequence[Observation], decision: Decision,
             times: Sequence[float]) -> dict:
        scale = self.clip.scale
        states = sorted(set(decision.states))

        def number(value, digits=2):
            return None if value is None else round(float(value), digits)

        return {
            "title": self.page.title, "note": self.page.note, "stem": stem,
            "width": self.clip.width, "height": self.clip.height, "fps": self.clip.fps,
            "parts": [[0, len(observations) / self.clip.fps, 0]],
            "start": (decision.chosen or 0) / self.clip.fps,
            "size": list(SIZE), "margin": MARGIN,
            "limits": {"sharpness": MIN_SHARPNESS, "parts": MIN_LOCAL_PAGE,
                       "edge": MIN_EDGE_SUPPORT},
            "chosen": decision.chosen, "states": states,
            "state": [states.index(state) for state in decision.states],
            "time": [round(t, 3) for t in times],
            "sharpness": [number(o.sharpness) for o in observations],
            "local": [number(o.local_sharpness) for o in observations],
            "edge": [None if o.quad is None else number(o.edge_support) for o in observations],
            "quad": [None if o.quad is None else np.rint(o.quad * scale).astype(int).ravel()
                     .tolist() for o in observations],
            "sheets": [self.sheets[i] for i in self.picked if i in self.sheets],
        }

    def write(self, out: Path, *measured) -> dict[str, Path]:
        """``measured``: the arguments of :meth:`data`."""
        return write_page(TEMPLATE, out, self.data(*measured), self.clip.take(),
                          self.page.embed_mb)
