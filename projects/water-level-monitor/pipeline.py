"""One estimate per frame. Missing readings stay empty and break the plot."""

from __future__ import annotations

import csv
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import display
import numpy as np
from logbook_page import Album, write_page
from logic import TOP, Reader, Staff
from pydantic import Field, model_validator

from core.config import ConfigPath, StrictModel, Units, VideoSource, scale_points
from core.logbook import LogbookPage
from core.paths import ASSETS_DIR
from core.review import matches_sample, save_image
from core.runner import write_table
from core.video import VideoInfo

ASSETS = ASSETS_DIR / "water-level-monitor"
SAMPLE_HASH = "121fcafe7b9793b5774c0752cd8715781aa0da5397d2a52e62c01065cfa8844d"


class Gauge(StrictModel):
    start: tuple[float, float]
    end: tuple[float, float]
    units: Units = "relative"
    upper_cm: float
    lower_cm: float
    width_px: int = Field(ge=8)

    @model_validator(mode="after")
    def check(self):
        if self.units == "relative" and not all(0 <= v <= 1 for v in (*self.start, *self.end)):
            raise ValueError("Relative coordinates must be between 0 and 1.")
        if self.start[1] >= self.end[1] or self.upper_cm <= self.lower_cm:
            raise ValueError("Specify the higher mark first, then the lower one.")
        return self

    def staff(self, width, height):
        a, b = scale_points((self.start, self.end), self.units, width, height)
        s = Staff(
            tuple(map(float, a)), tuple(map(float, b)), self.upper_cm, self.lower_cm, self.width_px
        )
        s.check(width, height)
        return s


class WaterConfig(StrictModel):
    source: VideoSource
    output_dir: ConfigPath
    show: bool = False
    max_frames: int | None = Field(None, ge=1)
    sample: bool = False
    review_frames: int = Field(48, ge=1, le=120)
    gauge: Gauge
    dry_reference: ConfigPath | None = None
    dry_to_cm: float | None = None
    page: LogbookPage | None = None
    """Also write the logbook, ``<stem>_logbook.html`` (``logbook_page.py``)."""
    page_photos: int = Field(120, ge=1)
    """At most this many photos carry pictures there; every reading is on the page."""

    @model_validator(mode="after")
    def reference_settings(self):
        if self.dry_to_cm is not None and self.dry_reference is None:
            raise ValueError("A dry limit requires a dry reference image.")
        if not self.sample and self.dry_reference == (ASSETS / "dry.png").resolve():
            raise ValueError("Choose a reference from your camera or remove both dry settings.")
        return self

    def reader(self, width, height):
        staff = self.gauge.staff(width, height)
        if self.dry_reference is not None:
            dry = cv2.imread(str(self.dry_reference), cv2.IMREAD_GRAYSCALE)
            if dry is None or dry.shape != (height, width):
                raise ValueError("Choose a dry photo with the same dimensions as the video.")
            return Reader(staff, dry_frame=dry, dry_to_cm=self.dry_to_cm)
        if self.sample:
            ref = cv2.imread(str(ASSETS / "reference.png"), cv2.IMREAD_GRAYSCALE)
            if ref is None:
                raise FileNotFoundError("Missing the anchor patch for the sample.")
            return Reader(staff, ref)
        return Reader(staff)


def sample_clock(path):
    if not matches_sample(path, SAMPLE_HASH, size=(ASSETS / "sample.mp4").stat().st_size):
        raise ValueError(
            "The sample clock and reference only match the bundled video. "
            "For another camera use sample: false and set gauge in your own config."
        )
    with (ASSETS / "sample_times.csv").open(encoding="utf8") as f:
        return [datetime.fromisoformat(row["captured_at"]) for row in csv.DictReader(f)]


class WaterLevelPipeline:
    def __init__(self, config: WaterConfig):
        self.config = config

    def start(self, info: VideoInfo):
        self.info = info
        self.clock = sample_clock(self.config.source) if self.config.sample else []
        self.reader = self.config.reader(*info.resolution_wh)
        self.staff = self.reader.staff
        self.low, self.high = self.reader.low_cm, self.staff.level(TOP)
        self.rows = []
        self.tiles = []
        self.album = None if self.config.page is None else Album(
            self.staff, self.low, self.high, self.config.page_photos)

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        reading = self.reader.read(frame)
        t = index / self.info.fps
        capture = self.clock[index] if self.clock else None
        elapsed = (capture - self.clock[0]).total_seconds() if capture else t
        clock = capture.strftime("%H:%M:%S") if capture else f"{t:.2f}s"
        row = {
            "frame": index,
            "time_s": round(t, 5),
            "clock": clock,
            "captured_at": capture.isoformat() if capture else "",
            "elapsed_s": round(elapsed, 5),
            "level_cm": round(reading.cm, 4) if reading.cm is not None else None,
            "status": reading.status,
            "confidence": reading.confidence,
            "reason": reading.reason or reading.status,
            "pattern_drop": round(reading.pattern_drop, 4)
            if reading.pattern_drop is not None
            else None,
            "contrast_only_cm": round(reading.contrast_cm, 4)
            if reading.contrast_cm is not None
            else None,
            "match": round(reading.match, 4) if reading.match is not None else None,
            "x_px": reading.point[0] if reading.point else None,
            "y_px": reading.point[1] if reading.point else None,
        }
        self.rows.append(row)
        view = display.marked(frame, reading, self.staff)
        if len(self.tiles) < self.config.review_frames:
            self.tiles.append(display.tile(view, self.staff, row))
        if self.album is not None:
            self.album.add(index, frame, reading)
        return display.dashboard(view, self.rows, self.low, self.high)

    def table(self):
        vals = [r["level_cm"] for r in self.rows if r["level_cm"] is not None]
        return [
            {
                "frames": len(self.rows),
                "estimated": len(vals),
                "missing": len(self.rows) - len(vals),
                "strong": sum(r["confidence"] == "strong" for r in self.rows),
                "review": sum(r["confidence"] == "review" for r in self.rows),
                "min_cm": min(vals, default=None),
                "max_cm": max(vals, default=None),
                "median_cm": round(float(np.median(vals)), 3) if vals else None,
            }
        ]

    def summary(self):
        return {
            **self.table()[0],
            "method": (
                "dry tick pattern + contrast, OpenCV CPU"
                if self.reader.dry is not None
                else "contrast only, OpenCV CPU"
            ),
            "dry_to_cm": self.config.dry_to_cm,
            "gauge": self.config.gauge.model_dump(mode="json"),
            "supported_cm": [round(self.low, 2), round(self.high, 2)],
            "status_counts": dict(Counter(row["status"] for row in self.rows)),
            "plot_clock": "capture UTC+8" if self.clock else "video time",
            "review_frames": len(self.tiles),
            "note": "Check waterlines by eye. Reflections or faded markings can fool the reader.",
        }

    def finish(self, output_dir: Path, stem: str):
        files = {"readings": write_table(output_dir / f"{stem}_readings.csv", self.rows)}
        for name, img in [
            ("chart", display.chart(self.rows)),
            ("review", display.sheet(self.tiles)),
        ]:
            files[name] = save_image(output_dir / f"{stem}_{name}.png", img)
        if self.album is not None:
            files["logbook"] = write_page(
                output_dir / f"{stem}_logbook.html", self.config.page, self.rows, self.album)
        return files
