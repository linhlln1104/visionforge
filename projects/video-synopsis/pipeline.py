"""Analyse a short fixed-camera recording, then replay complete tracks on a shared background."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from compose import LayoutStats, compose
from logic import (
    Patch,
    Plan,
    check_link,
    median_background,
    partial_reason,
    review_bounds,
    schedule,
)
from pydantic import Field, field_validator
from synopsis_page import SynopsisPage, SynopsisRecorder

from core.config import PolygonConfig, ProjectConfig, StrictModel
from core.models import Segmenter, build_segmenter
from core.offline import OfflinePipeline, replay_frames, write_window
from core.tracking import Tracker
from core.turning import Gates, TurningConfig, unique_gate_names, vehicle_rows
from core.video import VideoInfo, video_info

ANCHORS = {pos.value.lower(): pos for pos in sv.Position}
INDEX_FIELDS = ("replay_frame", "replay_s", "vehicle", "source_frame", "source_s", "partial")
REASONS = {
    "no_complete_tracks": "No vehicle completed a movement between gates.",
    "no_time_saved": "The proposed composite would take at least as long as the source.",
    "missing_masks": "At least one complete movement had no visible mask.",
    "cache_limit": "The crop and background cache reached its limit.",
    "detection_limit": "The detection limit was reached.",
    "frame_limit": "The input exceeded the frame limit for a synopsis.",
    "scheduling_limit": "No layout was found within the scheduling budget.",
}


class SynopsisSettings(StrictModel):
    gap_px: int = Field(6, ge=0)
    background_frames: int = Field(30, ge=1, le=120)
    cache_mib: int = Field(256, ge=1)
    frame_limit: int = Field(6000, ge=1)
    detection_limit: int = Field(24000, ge=1)


class SynopsisConfig(ProjectConfig):
    gates: list[PolygonConfig] = Field(min_length=2)
    turning: TurningConfig = Field(default_factory=TurningConfig)
    synopsis: SynopsisSettings = Field(default_factory=SynopsisSettings)
    page: SynopsisPage | None = None
    """Also write the review page, ``<stem>_synopsis.html`` (``synopsis_page.py``)."""

    @field_validator("gates")
    @classmethod
    def _validate_names(cls, gates: list[PolygonConfig]) -> list[PolygonConfig]:
        return unique_gate_names(gates)


class SynopsisPipeline(OfflinePipeline):
    def __init__(self, config: SynopsisConfig, segmenter: Segmenter | None = None):
        self.config = config
        self.settings = config.synopsis
        self.segmenter = segmenter or build_segmenter(config.model)

    def start(self, info: VideoInfo) -> None:
        self.info = info
        gates = Gates([g.name for g in self.config.gates],
                      [g.to_pixels(info.width, info.height) for g in self.config.gates])
        self.counter = self.config.turning.build_counter(gates, info)
        self.tracker = Tracker(info.fps, self.config.tracker)
        self.anchor = ANCHORS[self.config.turning.anchor]
        self.frames = self.detections = self.cache_bytes = 0
        self.layout = LayoutStats()
        self.links: list[dict] = []
        self.observations: list[tuple[int, list[int], np.ndarray, np.ndarray]] = []
        self.plan = Plan()
        self.rows: list[dict] = []
        self.times: list[float] = []
        self.crops: dict[int, list[Patch]] = defaultdict(list)
        self.backgrounds: list[np.ndarray] = []
        n = info.total_frames or self.settings.frame_limit
        if self.config.max_frames:
            n = min(n, self.config.max_frames)
        self.step = max(1, n // self.settings.background_frames)
        self.recorder = (None if self.config.page is None
                         else SynopsisRecorder(self.config.page, info))

    def _abort(self, reason: str) -> None:
        self.plan = Plan(reason=reason)
        self.backgrounds.clear()
        self.crops.clear()
        self.observations.clear()

    def _reserve(self, size: int) -> bool:
        if self.cache_bytes + size > self.settings.cache_mib * 1024**2:
            self._abort("cache_limit")
            return False
        self.cache_bytes += size
        return True

    def observe(self, frame: np.ndarray, index: int, time_s: float) -> None:
        self.frames = index + 1
        if self.plan.reason:
            return
        if self.frames > self.settings.frame_limit:
            self._abort("frame_limit")
            return
        self.times.append(time_s)
        if self.recorder is not None:
            self.recorder.observe(frame, index)
        if index % self.step == 0 and len(self.backgrounds) < self.settings.background_frames:
            if not self._reserve(frame.nbytes):
                return
            self.backgrounds.append(frame.copy())

        detections = self.segmenter.predict(frame)
        self.detections += len(detections)
        if self.detections > self.settings.detection_limit:
            self._abort("detection_limit")
            return
        tracks = self.tracker.update(detections)
        if not len(tracks):
            self.counter.update(index, [], [], [])
            return
        if tracks.mask is None:
            raise ValueError("Video synopsis requires a segmentation model that returns masks")
        ids = [int(i) for i in tracks.tracker_id]
        points = tracks.get_anchors_coordinates(self.anchor)
        self.counter.update(index, ids, tracks.class_id, points)
        self.observations.append((index, ids, tracks.class_id.copy(), points))
        for j, mask in enumerate(tracks.mask):
            x, y, w, h = cv2.boundingRect(mask.astype(np.uint8, copy=False))
            if not (w and h):
                continue
            if not self._reserve(4 * w * h):
                return
            alpha = mask[y:y+h, x:x+w].astype(np.uint8)
            partial = partial_reason(alpha, x, y, tracks.xyxy, j)
            self.crops[ids[j]].append(Patch(index, x, y, frame[y:y+h, x:x+w].copy(),
                                            alpha, partial))

    def _verify_links(self) -> None:
        """The shared counter proposes joins. Only the synopsis checks future observations.

        Recount the original observations with the accepted aliases and linking disabled.
        This preserves gate semantics without changing other projects' behaviour.
        """
        if not self.counter.links:
            return
        aliases: dict[int, int] = {}
        groups: dict[int, list[int]] = defaultdict(list)
        for vehicle in self.counter.vehicles.values():
            ids = vehicle.tracker_ids
            root = ids[0]
            for j, key in enumerate(ids):
                if j:
                    previous = ids[j - 1]
                    result = check_link(self.crops[previous], self.crops[key], self.info.fps)
                    self.links.append({"before": previous, "after": key, **result})
                    if result["reason"]:
                        root = key
                aliases[key] = root
                groups[root].append(key)
        no_links = self.config.turning.model_copy(update={"link_seconds": 0})
        counter = no_links.build_counter(self.counter.gates, self.info)
        for frame, ids, classes, points in self.observations:
            counter.update(frame, [aliases[k] for k in ids], classes, points)
        merged: dict[int, list[Patch]] = defaultdict(list)
        for root, group in groups.items():
            counter.vehicles[root].tracker_ids = group
            for key in group:
                merged[root].extend(self.crops[key])
        self.counter, self.crops = counter, merged

    def _arrange(self) -> None:
        if self.plan.reason:
            return
        self._verify_links()
        self.observations.clear()
        tolerance = round(self.config.turning.end_seconds * self.info.fps)
        self.rows = vehicle_rows(self.counter, self.frames - 1, tolerance,
                                 self.segmenter.class_names)
        routes = {r["vehicle"]: self.crops[r["vehicle"]] for r in self.rows
                  if r["status"] == "complete"}
        self.plan = schedule(routes, self.frames, self.settings.gap_px)
        for row in self.rows:
            key = row["vehicle"]
            vehicle = self.counter.vehicles[key]
            patches = self.crops[key]
            row.update(first_frame=vehicle.first_frame, last_frame=vehicle.last_frame,
                       first_seen_s=round(self.times[vehicle.first_frame], 2),
                       last_seen_s=round(self.times[vehicle.last_frame], 2),
                       visible_frames=len(patches),
                       partial_frames=sum(bool(p.partial) for p in patches),
                       missing_frames=vehicle.last_frame - vehicle.first_frame + 1 - len(patches),
                       replay_start="", replay_end="", offset_frames="")
            if self.plan.composite and key in self.plan.offsets:
                offset = self.plan.offsets[key]
                row.update(replay_start=patches[0].source - offset,
                           replay_end=patches[-1].source - offset, offset_frames=offset)
        if self.recorder is not None and self.plan.composite:
            self.recorder.keep(self.crops, [row["vehicle"] for row in self.rows])
        self.crops.clear()  # plan keeps only the crops used for the composite

    def render(self, source: Path) -> Iterator[np.ndarray]:
        self._arrange()
        if not self.plan.composite:
            self.backgrounds.clear()
            yield from replay_frames(source, self.frames)
            return
        bg = median_background(self.backgrounds)
        self.backgrounds.clear()
        n = self.plan.frames
        for i in range(n):
            slot = self.plan.slots.get(i, [])
            if self.recorder is not None:
                self.recorder.replay(bg, slot, i)
            yield compose(bg, slot, i, n, self.frames, self.info.fps, self.times, self.layout)

    def summary(self) -> dict:
        plan = self.plan
        n = plan.frames if plan.composite else self.frames
        mixed = sum(len({p.source for _, p in slot}) >= 2 for slot in plan.slots.values())
        counts = Counter(row["status"] for row in self.rows)
        return {
            "model": {**self.config.model.model_dump(mode="json"),
                      "device": self.segmenter.device},
            "mode": "composite" if plan.composite else "original",
            "notice": ("Different source times shown together. Check the original video."
                       if plan.composite else REASONS[plan.reason]),
            "fallback_reason": plan.reason or None,
            "source_s": round(self.frames / self.info.fps, 3),
            "candidate_frames": plan.frames or None,
            "replay_frames": n,
            "replay_s": round(n / self.info.fps, 3),
            "saved_pct": round(100 * (1 - n / self.frames), 2),
            "completed_movements": counts["complete"],
            "statuses": dict(counts),
            "shown_tracks": len(plan.offsets) if plan.composite else 0,
            "mixed_frames": mixed if plan.composite else 0,
            "link_checks": self.links,
            "rejected_links": sum(bool(r["reason"]) for r in self.links),
            "flagged_patches": sum(r["partial_frames"] for r in self.rows
                                   if r["offset_frames"] != ""),
            "overlapping_mask_pixels": self.layout.mask_pixels if plan.composite else None,
            "labels": self.layout.result() if plan.composite else None,
            "cache_mib": round(self.cache_bytes / 1024**2, 2),
            "vehicles": self.rows,
        }

    def table(self) -> list[dict]:
        return self.rows

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """Exact reverse lookup. Omit dropped frames, missing observations and fallback tracks.
        With a composite and a ``page:`` section also the review page."""
        path = output_dir / f"{stem}_index.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(INDEX_FIELDS)
            if self.plan.composite:
                for i, slot in sorted(self.plan.slots.items()):
                    for key, patch in slot:
                        writer.writerow([i, round(i / self.info.fps, 4), key, patch.source,
                                         round(self.times[patch.source], 4), patch.partial])
        if self.recorder is None or not self.plan.composite:
            return {"frame index": path}
        written = self.recorder.write(output_dir / f"{stem}_synopsis.html", self.rows, self.plan,
                                      self.frames)
        names = {"page": "review page", "video": "review page video",
                 "original": "review page original"}
        return {"frame index": path, **{names[key]: file for key, file in written.items()}}


def coverage_message(summary: dict) -> str:
    """Explain which tracks the viewer can and cannot see in the replay."""
    complete = summary["completed_movements"]
    total = sum(summary["statuses"].values())
    proposals = len(summary["link_checks"])
    text = (f"Reported {total} tracks, {complete} complete and {total-complete} incomplete. "
            f"Rejected {summary['rejected_links']} of {proposals} proposed joins.")
    if summary["mode"] == "composite":
        text += " Only complete tracks appear in the composite."
    return text


def write_review(source: Path, row: dict, frames: int, path: Path) -> Path:
    """Return the original, unannotated window, with up to one second of context per side."""
    info = video_info(source)
    start, stop = review_bounds(row, info.fps, frames)
    return write_window(source, path, start, stop, fps=info.fps)
