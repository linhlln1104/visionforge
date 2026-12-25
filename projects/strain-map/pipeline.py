"""Track one speckled specimen, then replay its measurement history."""

import csv
from pathlib import Path
from typing import Literal

import numpy as np
from logic import CELLS
from map_view import chart, dashboard
from pydantic import Field, model_validator
from specimen_page import SpecimenPage, SpecimenRecorder
from texture import Tracker, vertical

from core.config import ConfigPath, StrictModel, VideoSource
from core.offline import OfflinePipeline, replay_frames
from core.review import matches_sample
from core.video import LiveSource

DIGEST = "8de2c372482bb2374b9ba2235f277e933b3d9b3294205a2ff66703e2dc48a574"


class StrainConfig(StrictModel):
    source: VideoSource
    output_dir: ConfigPath
    device: Literal["cpu", "cuda:0", "auto"] = "cpu"
    adapt_patches: bool = True
    page: SpecimenPage | None = None
    """Also write the specimen page, ``<stem>_specimen.html`` (``specimen_page.py``)."""
    max_frames: int | None = Field(None, ge=1)
    show: bool = False

    @model_validator(mode="after")
    def file_only(self):
        if isinstance(self.source, LiveSource):
            raise ValueError("Choose a recorded tensile test.")
        return self


class StrainPipeline(OfflinePipeline):
    def __init__(self, config):
        self.config = config

    def start(self, info):
        self.rows = []
        self.states = []
        page = self.config.page
        self.recorder = SpecimenRecorder(page, info) if page else None
        self.device = self.config.device
        if self.device != "cpu":
            import torch

            available = torch.cuda.is_available()
            if self.device == "auto":
                self.device = "cuda:0" if available else "cpu"
            elif not available:
                raise ValueError("Requested CUDA for patch matching but it is unavailable.")

    def observe(self, frame, index, time_s):
        frame = vertical(frame)
        if index == 0:
            self.tracker = Tracker(frame, self.device, adapt_patches=self.config.adapt_patches)
            reading = None
        else:
            reading = self.tracker.update(frame)
        self.states.append((self.tracker.points, reading))
        if self.recorder:
            self.recorder.add(frame, index, self.tracker.points, self.tracker.good)
        self.rows.append(
            dict(
                frame=index,
                playback_s=round(time_s, 5),
                status=reading.status if reading else "reference",
                valid_cells=reading.valid if reading else None,
                spans=reading.spans if reading else None,
                gauge_percent=reading.gauge if reading else None,
            )
        )

    def render(self, source: Path):
        curve = chart(self.rows)
        for i, frame in enumerate(replay_frames(source, len(self.rows))):
            yield dashboard(vertical(frame), i, len(self.rows), curve, *self.states[i])

    def summary(self):
        n = len(self.rows) - 1
        reported = [row["frame"] for row in self.rows if row["status"] == "measured"]
        withheld = [row["frame"] for row in self.rows[1:] if row["gauge_percent"] is None]
        return dict(
            sample=matches_sample(self.config.source, DIGEST),
            correlation_device=self.device,
            adapt_patches=self.config.adapt_patches,
            optical_flow="OpenCV CPU",
            comparisons=n,
            reported=len(reported),
            withheld=len(withheld),
            first_withheld=withheld[0] if withheld else None,
            last_reported=reported[-1] if reported else None,
            valid_cells=sum(r["valid_cells"] for r in self.rows[1:]),
            possible_cells=CELLS * n,
            note="2D extension relative to frame zero. Tracking loss does not date fracture.",
        )

    def table(self):
        return self.rows

    def finish(self, output_dir, stem):
        path = output_dir / f"{stem}_cells.csv"
        with path.open("w", newline="", encoding="utf8") as f:
            writer = csv.writer(f)
            writer.writerow(["frame", "axial", "transverse", "local_percent"])
            for index, (_, r) in enumerate(self.states[1:], 1):
                for (j, k), value in np.ndenumerate(r.local):
                    writer.writerow(
                        [index, j, k, round(float(value), 6) if np.isfinite(value) else ""]
                    )
        files = {"cell readings": path}
        if self.recorder:
            files |= self.recorder.finish(
                output_dir, stem, self.rows, [reading for _, reading in self.states]
            )
        return files
