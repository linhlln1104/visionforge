"""The page of one measuring point: both views in step, the movement, its spectrum, a record.

Turned on by a ``page:`` section in the config. While the positions are measured,
:class:`PointRecorder` keeps the selected window of every frame and a small copy of the video. At
the end it writes ``<stem>_point.html`` (``point.html``), which opens with a double click and needs
no server. The page enlarges the movement itself, so the factor can be changed there.

A record saved on the page is a small JSON file (:class:`PointRecord`). ``--point FILE`` measures
the next recording in the same window and puts both spectra into one picture.
"""

from __future__ import annotations

import base64
from collections.abc import Collection
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from logic import STEP_HZ, Box, Fit
from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.config import StrictModel
from core.recording import PageClip, write_page
from core.video import VideoInfo

TEMPLATE = Path(__file__).with_name("point.html")
KIND = "visionforge measuring point"
BINS = 1200
"""Most points of the spectrum on the page. Each is the highest one of its stretch."""
PATCH = 64
"""Widest window the page keeps, in pixels; a larger one is made smaller."""
REASONS = {
    "too few frames": "The recording has fewer than 12 pictures.",
    "lost contrast": "The bright detail could not be found in every picture.",
    "motion too small": "The detail moves less than this method can tell from noise.",
    "sampling too slow": "The camera took too few pictures a second for this range.",
    "weak spectral peak": "No single frequency explains enough of the movement.",
    "fewer than 3 cycles": "The recording is too short: fewer than three swings.",
    "small signal unconfirmed": "The movement is tiny, and the two halves of the recording "
                                "do not agree on it.",
    "below control floor": "The movement is as small as the false ones found in still pictures.",
}


class Spectrum(BaseModel):
    """Swing in pixels of the source at each frequency."""

    hz: list[float] = Field(max_length=5000)
    px: list[float] = Field(max_length=5000)

    @model_validator(mode="after")
    def _pairs(self) -> Spectrum:
        if len(self.hz) != len(self.px):
            raise ValueError("spectrum: one value per frequency expected")
        return self


class PointRecord(BaseModel):
    """What the page saves about one take of a measuring point."""

    model_config = ConfigDict(extra="ignore")

    kind: Literal["visionforge measuring point"]
    take: str = ""
    """Key of the recording: the same take is recognised."""
    name: str = Field("", max_length=80)
    place: str = Field("", max_length=80)
    date: str = Field("", max_length=40)
    by: str = Field("", max_length=80)
    note: str = Field("", max_length=400)
    hz: float | None = None
    px: float | None = None
    """Swing to each side, in pixels of the source."""
    share: float | None = None
    rate: float
    seconds: float
    mm_per_px: float | None = Field(None, gt=0)
    turns: float | None = Field(None, gt=0)
    """Speed of the machine, turns per minute."""
    roi: tuple[float, float, float, float]
    """The window, as fractions like ``roi`` in the config."""
    band: tuple[float, float]
    spectrum: Spectrum


class PointPage(StrictModel):
    """The operator's page."""

    title: str = ""
    note: str = ""
    """Shown under the title: where the video is from, its licence. Web addresses become links."""
    earlier: list[PointRecord] = Field(default_factory=list)
    """Records of earlier takes to compare with; more can be opened on the page."""
    width: int = Field(640, ge=160)
    crf: int = Field(26, ge=0, le=51)
    embed_mb: float = Field(60.0, ge=0)
    """A larger video is written next to the page instead of into it."""

    def for_other_video(self, given: Collection[str] = ()) -> PointPage:
        """Without the title and note that are about the sample, except the keys ``given`` on the
        command line."""
        return self.model_copy(update={key: "" for key in ("title", "note")
                                       if f"page.{key}" not in given})


def read_record(path: Path) -> PointRecord:
    try:
        return PointRecord.model_validate_json(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"{path} is not a saved measuring point: {error}") from error


def swings(time: np.ndarray, x: np.ndarray, frequency: np.ndarray) -> np.ndarray:
    """Amplitude of the best sine at each frequency, in pixels, after removing a linear trend.
    At the main frequency this is the project's ``peak_px``."""
    t = time - time.mean()
    y = x - np.polyval(np.polyfit(t, x, 1), t)
    result = np.empty(len(frequency))
    for start in range(0, len(frequency), 500):
        phase = 2 * np.pi * frequency[start:start + 500, None] * t
        s, c = np.sin(phase), np.cos(phase)
        ss, cc, sc = (s * s).sum(1), (c * c).sum(1), (s * c).sum(1)
        sy, cy = s @ y, c @ y
        det = np.maximum(ss * cc - sc * sc, 1e-12)
        result[start:start + 500] = np.hypot((cc * sy - sc * cy) / det, (ss * cy - sc * sy) / det)
    return result


def thinned(frequency: np.ndarray, values: np.ndarray, keep: float | None) -> tuple[list, list]:
    """The highest value of each of :data:`BINS` stretches, and always the one at ``keep``."""
    if not len(frequency):
        return [], []
    size = max(1, -(-len(frequency) // BINS))
    chosen = {start + int(np.argmax(values[start:start + size]))
              for start in range(0, len(frequency), size)}
    if keep is not None:
        chosen.add(int(np.argmin(np.abs(frequency - keep))))
    rows = sorted(chosen)
    return np.round(frequency[rows], 4).tolist(), np.round(values[rows], 5).tolist()


def second_peak(fit: Fit, amplitude: np.ndarray) -> dict | None:
    """The highest other peak and what is ``left`` there without the main movement. Uneven gaps
    between the pictures copy the main movement to other frequencies; then little is left."""
    if fit.hz is None:
        return None
    others = np.where(np.abs(fit.frequency - fit.hz) > 3 / fit.span, amplitude, 0)
    best = int(np.argmax(others))
    if others[best] <= 0:
        return None
    left = swings(fit.time, fit.x - fit.wave, fit.frequency[best:best + 1])[0]
    return {"hz": round(float(fit.frequency[best]), 3), "px": round(float(others[best]), 4),
            "left": round(float(left), 4)}


def packed(patches: list[np.ndarray]) -> str:
    return base64.b64encode(np.array(patches, np.uint8).tobytes()).decode()


class PointRecorder:
    """Keeps what the page needs, frame by frame."""

    def __init__(self, page: PointPage, info: VideoInfo, box: Box) -> None:
        self.page = page
        self.info = info
        self.box = box
        self.clip = PageClip(info, page.width, info.fps, page.crf)
        width, height = box[2] - box[0] + 1, box[3] - box[1] + 1
        self.zoom = min(1.0, PATCH / width)
        self.size = (max(1, round(width * self.zoom)), max(1, round(height * self.zoom)))
        self.patches: list[np.ndarray] = []

    def add(self, frame: np.ndarray, index: int, patch: np.ndarray) -> None:
        """One frame and its grey window."""
        self.clip.add(frame, index)
        self.patches.append(cv2.resize(patch, self.size, interpolation=cv2.INTER_AREA)
                            if self.zoom < 1 else patch.copy())

    def finish(self, output_dir: Path, stem: str, fit: Fit, band: tuple[float, float],
               gain: float) -> dict[str, Path]:
        written = write_page(TEMPLATE, output_dir / f"{stem}_point.html",
                             self.page_data(fit, band, gain), self.clip.take(),
                             self.page.embed_mb)
        names = {"page": "measuring point", "video": "measuring point video"}
        return {names[key]: path for key, path in written.items()}

    def page_data(self, fit: Fit, band: tuple[float, float], gain: float) -> dict:
        page, info = self.page, self.info
        count, width = len(fit.time), self.box[2] - self.box[0] + 1
        finite = bool(np.isfinite(fit.x).all())
        amplitude = swings(fit.time, fit.x, fit.frequency) if fit.frequency.size and finite \
            else np.zeros(len(fit.frequency))
        hz, px = thinned(fit.frequency, amplitude, fit.hz)
        gaps = np.diff(fit.time)
        room = np.where(fit.wave > 0, width - 1 - fit.x, fit.x)
        most = 1 + float((room / np.maximum(1e-12, np.abs(fit.wave))).min()) \
            if fit.hz is not None else 1.0
        halves = None
        if fit.hz is not None:
            first = fit.time < (fit.time[0] + fit.time[-1]) / 2
            halves = [round(float(swings(fit.time[part], fit.x[part], np.array([fit.hz]))[0]), 4)
                      for part in (first, ~first)]
        x0, y0, x1, y1 = self.box
        relative = [x0 / (info.width - 1), y0 / (info.height - 1),
                    x1 / (info.width - 1), y1 / (info.height - 1)]
        return {
            "title": page.title, "note": page.note, "kind": KIND,
            "fps": round(self.clip.fps, 4), "pace": 1,
            "width": self.clip.width, "height": self.clip.height, "scale": self.clip.scale,
            "parts": [[0, round(count / self.clip.fps, 4), 0]], "start": 0,
            "box": list(self.box), "roi": [round(v, 6) for v in relative],
            "times": np.round(fit.time - fit.time[0], 4).tolist(),
            "x": [round(float(v), 4) if np.isfinite(v) else None for v in fit.x],
            "wave": np.round(fit.wave, 4).tolist(),
            "patch": [*self.size, packed(self.patches)],
            "hz": fit.hz, "px": None if fit.peak_px is None else round(fit.peak_px, 5),
            "share": round(float(fit.power.max()), 5) if fit.power.size else None,
            "why": REASONS.get(fit.reason or "", fit.reason or ""), "small": fit.split_check,
            "gain": round(fit.gain, 3), "asked": gain, "most": round(min(20.0, most), 3),
            "halves": halves, "second": second_peak(fit, amplitude),
            "rate": round(fit.rate, 5), "seconds": round(fit.span, 4),
            "gaps": [round(float(v) * 1000) for v in (gaps.min(), np.median(gaps), gaps.max())]
            if len(gaps) else None,
            "band": [round(band[0], 4), round(band[1], 4)],
            "searched": [hz[0], round(float(fit.frequency[-1]), 4)] if hz else None,
            "step": STEP_HZ, "spectrum": {"hz": hz, "px": px},
            "earlier": [record.model_dump(mode="json") for record in page.earlier],
        }
