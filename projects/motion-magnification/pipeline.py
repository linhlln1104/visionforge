"""Offline measurement first, source video and a magnified crop on the second pass."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
from logic import Box, display_counts, measure, order_box, position
from point_page import PointPage, PointRecorder
from pydantic import Field, model_validator
from render import compose, crop, layout

from core.config import ConfigPath, StrictModel, Units, VideoSource, scale_points
from core.offline import OfflinePipeline, replay_frames
from core.review import save_image
from core.runner import write_table
from core.video import LiveSource, VideoInfo


class MotionConfig(StrictModel):
    source: VideoSource
    output_dir: ConfigPath
    max_frames: int | None = Field(None, ge=1)
    show: bool = False
    roi: tuple[float, float, float, float]
    units: Units = "relative"
    low_hz: float = Field(0.4, ge=0.001)
    high_hz: float = Field(8, le=120)
    gain: float = Field(6, ge=1, le=20)
    page: PointPage | None = None
    """Also write the page of the measuring point, ``<stem>_point.html`` (``point_page.py``)."""

    @model_validator(mode="after")
    def validate_settings(self):
        if isinstance(self.source, LiveSource):
            raise ValueError("Motion magnification requires a recorded video file.")
        if self.low_hz >= self.high_hz:
            raise ValueError("low_hz must be below high_hz.")
        if not np.isfinite(self.roi).all() or min(self.roi) < 0:
            raise ValueError("Use finite nonnegative corner coordinates.")
        if self.units == "relative" and max(self.roi) > 1:
            raise ValueError("Relative coordinates must be in [0, 1].")
        return self

    def pixels(self, width: int, height: int) -> Box:
        points = scale_points([self.roi[:2], self.roi[2:]], self.units, width, height)
        return order_box(tuple(round(p) for p in points.ravel()), width, height)


class MotionMagnificationPipeline(OfflinePipeline):
    def __init__(self, config: MotionConfig):
        self.config = config

    def start(self, info: VideoInfo) -> None:
        self.box = self.config.pixels(info.width, info.height)
        self.times: list[float] = []
        self.positions: list[float | None] = []
        page = self.config.page
        self.recorder = PointRecorder(page, info, self.box) if page else None

    def observe(self, frame: np.ndarray, index: int, time_s: float) -> None:
        self.times.append(time_s)
        patch = crop(frame, self.box)
        self.positions.append(position(patch))
        if self.recorder:
            self.recorder.add(frame, index, patch)

    def render_fps(self, info: VideoInfo) -> float:
        if len(self.times) < 2:
            return info.fps
        return (len(self.times) - 1) / (self.times[-1] - self.times[0])

    def render(self, source: Path) -> Iterator[np.ndarray]:
        cfg = self.config
        self.fit = measure(self.times, self.positions, self.box[2] - self.box[0] + 1,
                           cfg.low_hz, cfg.high_hz, cfg.gain)
        self.counts = display_counts(self.fit.time)
        self.canvas = layout(self.fit, self.box)
        frames = replay_frames(source, len(self.times))
        for i, (frame, count) in enumerate(zip(frames, self.counts, strict=True)):
            if count:
                scene = compose(self.canvas, frame, self.box, self.fit, i)
                for _ in range(count):
                    yield scene

    def table(self) -> list[dict]:
        return [{**self.fit.row(), "half_rate_hz": round(self.fit.rate / 2, 4),
                 "aliasing": "cannot be ruled out"}]

    def summary(self) -> dict:
        return {
            "method": "positive contrast centroid and Lomb-Scargle on the CPU",
            "roi_px_inclusive": list(self.box),
            "requested_hz": [self.config.low_hz, self.config.high_hz],
            "requested_gain": self.config.gain,
            "mean_sampling_hz": round(self.fit.rate, 5),
            "half_rate_hz": round(self.fit.rate / 2, 5),
            "band_limited_by_sampling": self.config.high_hz >= self.fit.rate / 2,
            "missing_positions": self.positions.count(None),
            "display_frames_skipped": int((self.counts == 0).sum()),
            "warning": self.fit.sampling_warning(self.config.high_hz),
            **self.fit.row(),
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        fit = self.fit
        trace = [{
            "time_s": round(t, 7), "frame": i,
            "center_x_px": None if x is None else round(self.box[0] + x, 6),
            "fit_px": None if fit.reason else round(float(fit.wave[i]), 6),
            "extra_shift_px": round(float((fit.gain - 1) * fit.wave[i]), 6),
            "display_count": int(self.counts[i]),
        } for i, (t, x) in enumerate(zip(self.times, self.positions, strict=True))]
        trace_path = write_table(output_dir / f"{stem}_motion.csv", trace)
        chart = save_image(output_dir / f"{stem}_charts.png", self.canvas[506:])
        extras = {"motion": trace_path, "charts": chart}
        if fit.frequency.size:
            rows = [{"frequency_hz": round(float(f), 3), "power": round(float(p), 9)}
                    for f, p in zip(fit.frequency, fit.power, strict=True)]
            extras["spectrum"] = write_table(output_dir / f"{stem}_spectrum.csv", rows)
        if self.recorder:
            band = (self.config.low_hz, self.config.high_hz)
            extras |= self.recorder.finish(output_dir, stem, fit, band, self.config.gain)
        return extras
