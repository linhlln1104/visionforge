"""The second look page: a person goes through what the model set aside and what it sent on.

While the video runs, :class:`SecondLookRecorder` keeps a reduced copy of it. The pipeline adds the
pictures the model was shown and what it answered; at the end everything goes into one file,
``<stem>_second_look.html`` (template ``second_look.html``), which opens with a double click and
needs no server. A person says of every alert whether it was real. A set-aside one that was real is
called back: ``call_back.py`` reads the saved answers and sends it on with its original time.
"""

from __future__ import annotations

import base64
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from logic import ALONE, FALL, HARD_HAT, KEPT, LATER, NOW, QUESTION, VEST, Answer, Limits, Verdict
from pydantic import Field

from core.config import StrictModel
from core.recording import PageClip, write_page
from core.video import VideoInfo

TEMPLATE = Path(__file__).with_name("second_look.html")
PICTURE_WIDTH = 960
SAME_INCIDENT = "same incident, already kept"
OFF = "review is off"

TITLES = {"fall": "Fall", "found_down": "Found on the floor",
          "down_too_long": "On the floor too long"}
KINDS = {FALL: "Fall", HARD_HAT: "No hard hat", VEST: "No safety vest"}
ASK = {FALL: "Did this person fall or collapse?", HARD_HAT: "Is a hard hat missing here?",
       VEST: "Is a safety vest missing here?"}
VIEWS = {NOW: "At the alert", ALONE: "The person alone, others painted grey"}


class SecondLookPage(StrictModel):
    """The ``page:`` section of the config."""

    title: str = "Second look"
    note: str = ""
    """Under the title: what the recording is, its licence, what the page is not."""
    width: int = Field(960, ge=160)
    fps: float = Field(15.0, gt=0)
    crf: int = Field(30, ge=0, le=51)
    embed_mb: float = Field(40.0, ge=0)
    """A larger video is written next to the page instead of into it."""


@dataclass
class Look:
    """One alert as the page needs it."""

    number: int
    kind: str
    event_type: str
    severity: str
    person: int | None
    episode: str | None
    event_id: str | None
    at: float
    decided: float
    box: tuple[float, float, float, float] | None
    verdict: Verdict
    answers: Sequence[Answer]
    pictures: dict[str, bytes] = field(default_factory=dict)
    """View -> the JPEG of what the model was shown (:func:`small_jpeg`)."""
    later_at: float | None = None

    @property
    def title(self) -> str:
        return TITLES.get(self.event_type, KINDS[self.kind])


def small_jpeg(image: np.ndarray) -> bytes:
    """A marked frame, small enough for the page."""
    scale = min(1.0, PICTURE_WIDTH / image.shape[1])
    small = image if scale == 1.0 else cv2.resize(image, None, fx=scale, fy=scale,
                                                  interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


def doubt(look: Look, looks: Sequence[Look], limits: Limits) -> str:
    """Why a person should look at this one first; empty when nothing speaks for it. Only the
    model's answers and the detector's alerts are used."""
    answers = look.answers
    if not look.verdict.reviewed:
        known = look.verdict.reason in (SAME_INCIDENT, OFF)
        return "" if known else f"Sent on without a look: {look.verdict.reason}"
    if look.verdict.decision == KEPT:
        last = answers[-1]
        if last.option.clears:
            return f"The model was not sure enough: {last.option.short}, {last.probability:.0%}"
        other = next((a for a in answers if a.view == last.view and a.option != last.option), None)
        if other is not None:
            return (f"Two answers to the same picture: {other.option.short}, "
                    f"then {last.option.short}")
        return ""
    if any(other.verdict.kept for other in looks if other is not look and same(other, look)):
        return "Another alert of this incident was sent on"
    again = [other for other in looks if other.number > look.number and same(other, look)]
    if again:
        return f"The detector raised it again {again[0].at - look.at:.1f} s later"
    least = min(a.cleared for a in answers)
    if least < (1 + limits.min_certainty) / 2:
        return f"One answer was only just sure enough: {least:.0%}"
    return ""


def same(one: Look, other: Look) -> bool:
    """Two alerts about the same thing in the same incident."""
    return one.episode is not None and one.episode == other.episode and one.kind == other.kind


class SecondLookRecorder:
    """Keeps the video for the page and writes it."""

    def __init__(self, page: SecondLookPage, info: VideoInfo) -> None:
        self.page, self.info = page, info
        self.clip = PageClip(info, page.width, page.fps, page.crf)
        now = datetime.now()
        self.start = now.hour * 3600 + now.minute * 60 + now.second if info.realtime else 0

    def add(self, frame: np.ndarray, index: int) -> None:
        self.clip.add(frame, index)

    def finish(self, output_dir: Path, stem: str, looks: Sequence[Look], check: str,
               limits: Limits) -> dict[str, Path]:
        data = self.data(stem, looks, check, limits)
        written = write_page(TEMPLATE, output_dir / f"{stem}_second_look.html", data,
                             self.clip.take(), self.page.embed_mb)
        names = {"page": "second look", "video": "second look video"}
        return {names[key]: path for key, path in written.items()}

    def data(self, stem: str, looks: Sequence[Look], check: str, limits: Limits) -> dict:
        """Everything the page shows, in pixels of its video and seconds of the recording."""
        length = self.clip.frames / self.clip.fps
        return {
            "title": self.page.title, "note": self.page.note, "stem": stem, "check": check,
            "live": self.info.realtime, "limit": limits.min_certainty,
            "fps": round(self.clip.fps, 4), "pace": 1, "width": self.clip.width,
            "height": self.clip.height,
            "parts": [[self.start, round(self.start + length, 3), 0]], "start": self.start,
            "alerts": [self._alert(look, looks, limits) for look in looks],
        }

    def _alert(self, look: Look, looks: Sequence[Look], limits: Limits) -> dict:
        reviewed = look.verdict.reviewed
        return {
            "n": look.number, "id": look.event_id or f"alert-{look.number}", "kind": look.kind,
            "title": look.title, "check": KINDS[look.kind], "type": look.event_type,
            "severity": look.severity, "person": look.person, "incident": look.episode or "",
            "at": round(look.at, 2), "decided": round(look.decided, 2),
            "box": None if look.box is None else
            [round(value * self.clip.scale, 1) for value in look.box],
            "aside": not look.verdict.kept, "reviewed": reviewed, "seen": look.verdict.reason,
            "doubt": doubt(look, looks, limits), "ask": ASK[look.kind],
            "asked": QUESTION[look.kind] if look.answers else "",
            "looks": [self._look(look, view) for view in (NOW, LATER, ALONE)
                      if view in look.pictures],
        }

    def _look(self, look: Look, view: str) -> dict:
        at = look.later_at if view == LATER and look.later_at is not None else look.at
        name = f"{at - look.at:.1f} s later" if view == LATER else VIEWS[view]
        return {
            "view": view, "name": name, "at": round(at, 2),
            "picture": base64.b64encode(look.pictures[view]).decode(),
            "answers": [{"saw": a.option.short, "said": a.option.text,
                         "p": round(a.probability, 3), "clears": a.option.clears}
                        for a in look.answers if a.view == view],
        }
