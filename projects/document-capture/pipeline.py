"""Analyse a short recording of one A4 sheet, then replay it beside the chosen result."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import display
import numpy as np
from case_page import CasePage, CaseRecorder, offers
from logic import Observation, decide, observe, rectify
from pydantic import Field, model_validator

from core.config import ConfigPath, StrictModel, VideoSource
from core.offline import OfflinePipeline, replay_frames
from core.review import save_image
from core.runner import write_table
from core.video import LiveSource, VideoInfo


class DocumentConfig(StrictModel):
    source: VideoSource
    output_dir: ConfigPath
    max_frames: int | None = Field(None, ge=1)
    show: bool = False
    page: CasePage | None = None
    """Also write the page check, ``<stem>_case.html`` (``case_page.py``)."""

    @model_validator(mode="after")
    def require_file(self):
        if isinstance(self.source, LiveSource):
            raise ValueError("Document capture requires a recorded video file.")
        return self


class DocumentCapturePipeline(OfflinePipeline):
    def __init__(self, config: DocumentConfig):
        self.config = config

    def start(self, info: VideoInfo):
        self.info = info
        self.case = None
        self.times: list[float] = []
        self.observations: list[Observation] = []
        self.previous = None
        self.best_rank = (False, -1.0)
        self.page = None

    def observe(self, frame: np.ndarray, index: int, time_s: float):
        self.times.append(time_s)
        self.observations.append(observe(frame))
        # One-frame lookahead confirms the middle outline. Only the best scan needs storing.
        window = self.observations[-3:]
        if decide(window).chosen is not None and window[1].rank > self.best_rank:
            self.page = rectify(self.previous, window[1].quad)
            self.best_rank = window[1].rank
        self.previous = frame.copy()

    def render(self, source: Path):
        self.previous = None
        self.decision = decide(self.observations)
        self.result = self.page if self.page is not None else display.retake_card()
        base = display.layout(self.observations, self.decision, self.times, self.result)
        if self.config.page is not None:
            page = self.config.page
            self.case = CaseRecorder(page, self.info, offers(
                self.observations, self.decision, self.times, page.others, page.apart_s))
        frames = replay_frames(source, len(self.times))
        for i, frame in enumerate(frames):
            if self.case is not None:
                self.case.add(frame, i, self.observations[i].quad)
            yield display.render(base, frame, self.observations[i], self.decision, i, self.times[i])

    def table(self):
        chosen = self.decision.chosen
        return [
            {
                "status": self.decision.status,
                "frame": chosen,
                "time_s": round(self.times[chosen], 4) if chosen is not None else None,
                "outlines": sum(item.quad is not None for item in self.observations),
                "candidates": sum(s in ("candidate", "alternate") for s in self.decision.states),
                "selection": self.decision.states[chosen] if chosen is not None else None,
            }
        ]

    def summary(self):
        chosen = self.decision.chosen
        return {
            **self.table()[0],
            "method": "OpenCV CPU, upright A4",
            "frame_index_base": 0,
            "corners_tl_tr_br_bl": self.observations[chosen].quad.tolist()
            if chosen is not None
            else None,
            "checks": dict(Counter(self.decision.states)),
            "note": (
                "Check the page edges and small print before using this image."
                if chosen is not None
                else "No frame passed every check. Record again."
            ),
        }

    def frame_rows(self):
        rows = []
        for i, item in enumerate(self.observations):
            row = {
                "frame": i,
                "time_s": round(self.times[i], 5),
                "state": self.decision.states[i],
                "chosen": i == self.decision.chosen,
                "sharpness": round(item.sharpness, 5) if item.sharpness is not None else None,
                "weakest_edge": item.edge_support if item.quad is not None else None,
                "local_sharpness": round(item.local_sharpness, 5)
                if item.local_sharpness is not None
                else None,
                "score": round(item.score, 5) if item.quad is not None else None,
            }
            for j, corner in enumerate(("tl", "tr", "br", "bl")):
                for k, axis in enumerate("xy"):
                    row[f"{corner}_{axis}"] = (
                        round(float(item.quad[j, k]), 3) if item.quad is not None else None
                    )
            rows.append(row)
        return rows

    def finish(self, output_dir: Path, stem: str):
        # Replace the same file with a retake card so a previous scan never looks current.
        files = {
            "result": save_image(output_dir / f"{stem}_result.png", self.result),
            "frames": write_table(output_dir / f"{stem}_frames.csv", self.frame_rows()),
        }
        if self.case is not None:
            files |= self.case.write(output_dir / f"{stem}_case.html", stem, self.observations,
                                     self.decision, self.times)
        return files
