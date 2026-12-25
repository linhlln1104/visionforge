"""Single-dish time lapse with a separate capture clock and review frames."""

from pathlib import Path

import display
from logbook_page import write_page
from logic import Dish, Seed, review_context, select
from pydantic import Field
from roots import pale_tip

from core.config import ConfigPath, StrictModel
from core.logbook import LogbookPage
from core.offline import OfflinePipeline
from core.review import matches_sample, save_image
from core.video import read_frames

DIGEST = "2bf3d22cc4b375982bb664b8b1e807ef7ae0cf2422919b337c5be3ef23c03e6a"


class SeedConfig(StrictModel):
    source: ConfigPath
    output_dir: ConfigPath
    minutes_per_image: float | None = Field(None, gt=0, allow_inf_nan=False)
    max_frames: int | None = Field(None, ge=1)
    show: bool = False
    review_limit: int = Field(24, ge=1, le=100)
    page: LogbookPage | None = None
    """Also write the logbook, ``<stem>_logbook.html`` (``logbook_page.py``)."""

    def interval(self):
        if matches_sample(self.source, DIGEST, size=5533133):
            if self.minutes_per_image not in (None, 30):
                raise ValueError("The original sample was captured every 30 minutes.")
            return 30.0
        if self.minutes_per_image is None:
            raise ValueError(
                "Enter positive minutes between captures for your own video (minutes_per_image)."
            )
        return self.minutes_per_image


class SeedPipeline(OfflinePipeline):
    def __init__(self, config, detect, worker_info):
        self.config = config
        self.detect = detect
        self.worker_info = worker_info

    def start(self, info):
        self.dish = Dish(self.config.interval())
        self.readings = []
        self.detections = []
        self.times = []
        self.tips = []
        self.flagged = []

    def observe(self, frame, index, time_s):
        seeds = select(Seed(*row) for row in self.detect(frame))
        reading = self.dish.read(index, seeds)
        self.readings.append(reading)
        self.detections.append(seeds)
        self.tips.append([b for b in seeds if pale_tip(frame, b)])
        self.times.append(time_s)

    def render(self, source):
        self.original = self.readings
        self.readings = review_context(self.original, self.detections, self.tips)
        self.flagged = [r.index for r in self.readings if r.review]
        for i, frame in enumerate(read_frames(source, len(self.readings))):
            yield display.view(frame, self.detections[i], self.readings, i, self.tips[i])
            if i + 1 == len(self.readings):
                return
        raise ValueError("Could not decode every frame on the second pass.")

    def table(self):
        return [
            dict(
                frame=r.index,
                video_s=round(self.times[r.index], 5),
                hours=round(r.hours, 6),
                detected=r.found,
                sprouted=r.sprouted,
                percent=r.percent,
                review=r.review,
                possible_tips=len(self.tips[r.index]),
                count_flag=self.original[r.index].review,
            )
            for r in self.readings
        ]

    def summary(self):
        return dict(
            **self.worker_info,
            sample=matches_sample(self.config.source, DIGEST, size=5533133),
            model="Genze & Grimm, Faster R-CNN Inception ResNet v2, ZeaMays",
            baseline=self.dish.total or None,
            minutes_per_image=self.dish.minutes,
            hours=round(self.readings[-1].hours, 6),
            review_frames=len(self.flagged),
            count_change_or_gap=sum(bool(r.review) for r in self.original),
            frames_with_possible_tips=sum(bool(t) for t in self.tips),
            count_drops=sum(r.review == "Count fell" for r in self.readings),
            missing=sum(r.percent is None for r in self.readings),
            saved_frames=self.flagged[: self.config.review_limit],
            note="Individual images only. The baseline is the first nonempty detection count.",
        )

    def finish(self, output_dir: Path, stem: str):
        # Decode the actual exported frames for the gallery so their annotations agree.
        saved = {}
        wanted = set(self.flagged[: self.config.review_limit])
        if wanted:
            for i, frame in enumerate(
                read_frames(output_dir / f"{stem}_annotated.mp4", max(wanted) + 1)
            ):
                if i in wanted:
                    target = output_dir / f"{stem}_review" / f"frame_{i:04d}.jpg"
                    saved[f"frame {i}"] = save_image(target, frame)
        if len(saved) != len(wanted):
            raise RuntimeError("Some flagged frames could not be exported.")
        if self.config.page is not None:
            saved["logbook"] = write_page(
                output_dir / f"{stem}_logbook.html",
                self.config.page,
                self.config.source,
                self.readings,
                self.detections,
                self.tips,
            )
        return saved
