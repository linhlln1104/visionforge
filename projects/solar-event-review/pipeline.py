"""Align an offline time lapse with meter readings, then export measured events."""

from pathlib import Path

from display import comparison, dashboard, photo, trace
from logbook_page import sky_photo, write_page
from logic import SPAN, gaps, load_meter, measure
from pydantic import Field

from core.config import ConfigPath, StrictModel
from core.logbook import LogbookPage
from core.offline import OfflinePipeline, replay_frames
from core.review import matches_sample, save_image
from core.runner import write_table
from core.video import VideoInfo


class SolarConfig(StrictModel):
    source: ConfigPath
    meter: ConfigPath
    output_dir: ConfigPath
    threshold_kw: float = Field(default=3, gt=0, allow_inf_nan=False)
    max_frames: int | None = Field(None, ge=1)
    show: bool = False
    page: LogbookPage | None = None
    """Also write the logbook, ``<stem>_logbook.html`` (``logbook_page.py``)."""


class SolarEventPipeline(OfflinePipeline):
    def __init__(self, config: SolarConfig):
        self.config = config

    def start(self, info: VideoInfo):
        if info.realtime:
            raise ValueError("Choose a recorded time lapse.")
        self.readings, self.digest = load_meter(self.config.meter)
        if info.total_frames is not None and len(self.readings) != info.total_frames:
            raise ValueError(
                f"The CSV has {len(self.readings)} rows but the video has "
                f"{info.total_frames} frames. Provide one CSV row per frame."
            )
        self.count = 0
        self.pairs = {}
        self.sky = {}

    def observe(self, frame, index, time_s):
        self.count += 1
        if self.count > len(self.readings):
            raise ValueError("More video frames than CSV rows.")

    def render(self, source: Path):
        if self.digest and not matches_sample(source, self.digest):
            raise ValueError("The meter CSV belongs to a different video. Choose its matching CSV.")
        expected = min(len(self.readings), self.config.max_frames or len(self.readings))
        if self.count != expected:
            raise ValueError(f"Decoded {self.count} frames. Expected {expected} from the CSV.")
        self.readings = self.readings[: self.count]
        self.losses, self.drops = measure(self.readings, self.config.threshold_kw)
        self.gaps = gaps(self.readings)
        chart = trace(self.readings, self.drops, self.gaps)
        needed = {index for event in self.drops for index in (event.peak, event.after)}
        shown = set()
        if self.config.page:
            shown = {i for event in self.drops for i in range(event.peak, event.after + 1)}
        for i, frame in enumerate(replay_frames(source, self.count)):
            if i in needed:
                self.pairs[i] = photo(frame)
            if i in shown:
                self.sky[i] = sky_photo(frame)
            yield dashboard(frame, i, self.readings, self.losses, self.drops, chart)

    def table(self):
        rows = []
        for number, drop in enumerate(self.drops, 1):
            before, after = self.readings[drop.peak], self.readings[drop.after]
            rows.append(
                {
                    "event": number,
                    "before": before.stamp.isoformat(),
                    "after": after.stamp.isoformat(),
                    "before_kw": round(before.kw, 6),
                    "after_kw": round(after.kw, 6),
                    "loss_kw": round(self.losses[drop.peak], 6),
                    "before_frame": drop.peak,
                    "after_frame": drop.after,
                    "first_origin": drop.first,
                    "last_origin": drop.last,
                    "windows": drop.last - drop.first + 1,
                    "before_camera_timestamp": (
                        before.camera_timestamp.isoformat() if before.camera_timestamp else None
                    ),
                    "after_camera_timestamp": (
                        after.camera_timestamp.isoformat() if after.camera_timestamp else None
                    ),
                    "before_offset_s": before.offset_s,
                    "after_offset_s": after.offset_s,
                }
            )
        return rows

    def gap_table(self):
        return [
            {
                "start": g.start.isoformat(),
                "end": g.end.isoformat(),
                "minutes": g.minutes,
                "reason": g.reason,
            }
            for g in self.gaps
        ]

    def summary(self):
        offsets = [r.offset_s for r in self.readings if r.camera_timestamp is not None]
        return {
            "method": "measured change over complete five-minute intervals",
            "meter": self.config.meter.name,
            "video_checksum_verified": bool(self.digest),
            "first_timestamp": self.readings[0].stamp.isoformat(),
            "last_timestamp": self.readings[-1].stamp.isoformat(),
            "threshold_kw": self.config.threshold_kw,
            "interval_minutes": SPAN,
            "blank_readings": sum(r.kw is None for r in self.readings),
            "time_gaps": sum(g.reason == "Missing timestamp" for g in self.gaps),
            "missing_minutes": sum(g.minutes for g in self.gaps),
            "gaps": self.gap_table(),
            "camera_timestamps": len(offsets),
            "min_offset_s": min(offsets, default=None),
            "max_offset_s": max(offsets, default=None),
            "valid_windows": sum(x is not None for x in self.losses),
            "skipped_windows": self.losses.count(None),
            "drop_windows": sum(e.last - e.first + 1 for e in self.drops),
            "events": len(self.drops),
            "largest_drop_kw": max((r["loss_kw"] for r in self.table()), default=None),
        }

    def finish(self, output_dir: Path, stem: str):
        # Even a recording with no event gets a complete ledger of timestamps and exclusions.
        rows = []
        for i, r in enumerate(self.readings):
            loss = self.losses[i] if i < len(self.losses) else None
            status = (
                "valid"
                if loss is not None
                else ("incomplete" if i >= len(self.losses) else "gap or missing power")
            )
            rows.append(
                {
                    "frame": i,
                    "timestamp": r.stamp.isoformat(),
                    "kw": r.kw,
                    "loss_5min_kw": loss,
                    "window": status,
                    "camera_timestamp": (
                        r.camera_timestamp.isoformat() if r.camera_timestamp else None
                    ),
                    "offset_s": r.offset_s,
                }
            )
        extras = {"readings": write_table(output_dir / f"{stem}_readings.csv", rows)}
        if self.gaps:
            extras["gaps"] = write_table(output_dir / f"{stem}_gaps.csv", self.gap_table())
        for number, event in enumerate(self.drops, 1):
            card = comparison(event, number, self.pairs, self.readings, self.losses[event.peak])
            label = f"drop_{number:02d}"
            extras[label] = save_image(output_dir / f"{stem}_{label}.jpg", card)
        if self.config.page:
            extras["logbook"] = write_page(
                output_dir / f"{stem}_logbook.html", self.config.page, self.readings,
                self.losses, self.drops, self.gaps, self.sky, self.config.threshold_kw)
        return extras
