"""The train register as a page, for the yard that takes a train in.

Turned on by the ``page:`` section of ``config-train.yaml``. ``car_pipeline.py`` feeds
:class:`PageMaker`; ``<stem>_cars.html`` (``cars.html``) replays the train with a number on every
car, shows it unrolled, compares it with the list the yard expects, and keeps corrections and
notes. It opens with a double click and needs no server.
"""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
from pydantic import Field

from core.config import StrictModel
from core.recording import PageClip, write_page
from core.video import VideoInfo

TEMPLATE = Path(__file__).with_name("cars.html")
ASKS = {
    "no number": "No number was read. Can you?",
    "unsure number": "Is this the number?",
    "one bogie": "Only one set of wheels was found. Is this one car?",
    "uneven bogies": "The wheels do not add up. Is this one car?",
    "no bogies": "No freight wheels here, so most likely an engine. Is it one?",
}
STEP_S = 0.1
"""The page gets the train's movement this often."""
PIECE = 2400
"""Pixels of the unrolled train in one picture."""


class CarPage(StrictModel):
    """The page's texts, its copy of the video, and the list the train should match."""

    title: str = "Train register"
    note: str = ""
    """Shown under the title: what the recording is, its licence. Web addresses become links."""
    width: int = Field(1280, ge=160)
    fps: float = Field(30.0, gt=0)
    crf: int = Field(30, ge=0, le=51)
    embed_mb: float = Field(60.0, ge=0)
    """A larger video is written next to the page instead of into it."""
    strip_quality: int = Field(72, ge=10, le=100)
    expected: list[str] = Field(default_factory=list)
    """Car numbers in the order the yard expects them; the page starts with this list."""
    expected_note: str = ""
    """Shown above that list: where it is from."""


def for_own_video(page: CarPage | None) -> CarPage | None:
    """The page for another video than the sample: its note and list are about the sample."""
    return None if page is None else page.model_copy(
        update={"note": "", "expected": [], "expected_note": ""})


def coded(data: bytes) -> str:
    return base64.b64encode(data).decode()


class PageMaker:
    def __init__(self, page: CarPage, info: VideoInfo) -> None:
        self.page, self.info = page, info
        self.clip = PageClip(info, page.width, page.fps, page.crf)

    def add(self, frame: np.ndarray, index: int) -> None:
        self.clip.add(frame, index)

    def data(self, run) -> dict:
        """Everything the page shows. Places are metres from the left end of the strip."""
        fps, clip = self.info.fps, self.clip
        every = max(1, round(STEP_S * fps))
        base = {
            "title": self.page.title, "note": self.page.note, "fps": round(clip.fps, 5), "pace": 1,
            "width": clip.width, "height": clip.height, "start": 0,
            "parts": [[0, round(max(run.frames, 1) / fps, 4), 0]],
            "expected": self.page.expected, "expectedNote": self.page.expected_note, "cars": []}
        if not run.rows:
            return base
        strip, view, k = run.strip, run.view, clip.scale
        low, ppm = strip.LOW, strip.PPM
        picture, origin = strip.picture, strip.origin
        pieces = [picture[:, i:i + PIECE] for i in range(0, picture.shape[1], PIECE)]
        rail = picture.shape[0] + round(low * ppm)

        def tall(left: float, right: float) -> float:
            part = run.top[max(0, int((left - origin) * ppm)):int((right - origin) * ppm)]
            part = part[part < rail]
            return round(float(rail - np.percentile(part, 10)) / ppm, 2) if len(part) else 4.0

        cars = [{
            "id": f"c{row['car']}", "left": round(car.left - origin, 2),
            "right": round(car.right - origin, 2), "tall": tall(car.left, car.right),
            "mark": row["mark"], "places": row["places"], "reads": row["reads"], "or": row["or"],
            "kind": row["kind"], "units": row["units"], "axles": row["axles"],
            "t": row["passes_s"], "asks": [ASKS[c] for c in row["check"]],
            "texts": row["texts"], "containers": row["containers"],
            "photo": coded(row["mark_photo"]),
            "paint": None if row["mark_box"] is None else round(
                sum(row["mark_box"][:2]) / 2 - origin, 2),
        } for car, row in zip(run.cars, run.rows, strict=True)]
        return base | {
            "view": [round(view.vx * k, 3), round(view.vy * k, 3), round(view.stretch * k, 2),
                     round(view.rise, 6), round(view.eye, 4)],
            "origin": round(origin, 3), "slit": round(strip.at, 3), "step": round(every / fps, 5),
            "travel": [round(float(v), 2) for v in run.travel[::every]], "right": run.way > 0,
            "strip": {"low": low, "high": strip.HIGH, "width": round(picture.shape[1] / ppm, 2),
                      "piece": PIECE / ppm,
                      "pieces": [coded(cv2.imencode(".jpg", p, [
                          cv2.IMWRITE_JPEG_QUALITY, self.page.strip_quality])[1].tobytes())
                          for p in pieces]},
            "train": run.summary()["train"], "cars": cars}

    def finish(self, out: Path, run) -> dict[str, Path]:
        return write_page(TEMPLATE, out, self.data(run), self.clip.take(), self.page.embed_mb)
