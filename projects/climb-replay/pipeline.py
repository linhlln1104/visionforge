"""Two passes over one fixed-camera recording. Never consult usage labels here."""

from __future__ import annotations

import json
from pathlib import Path

import logbook_page
import numpy as np
from climb_view import draw, focus_path
from logic import climber, infer_with_review, parse_route, segments
from pydantic import Field

from core.config import ConfigPath, ProjectConfig
from core.logbook import LogbookPage
from core.models import KEYPOINTS, Segmenter, build_segmenter
from core.offline import OfflinePipeline, replay_frames, write_window
from core.paths import ASSETS_DIR
from core.review import matches_sample
from core.video import VideoInfo

ASSETS = ASSETS_DIR / "climb-replay"
SAMPLE_SHA256 = "0e6483e21aac4c165ccf389c28a42772f6e7f98253e650ac4ea13395627f45a8"


class ClimbReplayConfig(ProjectConfig):
    route: ConfigPath | None = None
    hold: int | None = Field(None, ge=0)
    padding_s: float = Field(2.0, ge=0, le=10)
    page: LogbookPage | None = None
    """Also write the climb log, ``<stem>_logbook.html`` (``logbook_page.py``)."""


def load_route(config):
    path = config.route
    if path is None:
        if not matches_sample(config.source, SAMPLE_SHA256, size=9330001):
            raise ValueError("Supply --route for this recording or mark its holds in the app.")
        path = ASSETS / "route.json"
    return json.loads(path.read_text(encoding="utf-8-sig"))


def export_cue(video, row, fps):
    """Clip the annotated replay, preserving the numbering and the original context."""
    return write_window(
        video,
        video.with_name(f"{video.stem}_hold{row['hold']}_{row['hand']}_{row['first']}.mp4"),
        row["clip_start"],
        row["clip_stop"],
        fps=fps,
    )


class ClimbReplayPipeline(OfflinePipeline):
    def __init__(
        self, config: ClimbReplayConfig, *, segmenter: Segmenter | None = None, route_data=None
    ):
        if config.model.backend != "yolo-pose":
            raise ValueError("Climb replay needs the yolo-pose backend")
        self.config = config
        self.segmenter = segmenter
        self.route_data = route_data if route_data is not None else load_route(config)

    def start(self, info: VideoInfo):
        self.info = info
        self.route = parse_route(self.route_data, info.width, info.height)
        if self.config.hold is not None and self.config.hold not in self.route.ids:
            raise ValueError(f"Hold {self.config.hold} is not a mapped hand hold")
        if self.segmenter is None:
            self.segmenter = build_segmenter(self.config.model)
        self.arms = []
        self.times = []
        self.cues = []
        self.stills = {}

    def observe(self, frame, index, time_s):
        det = self.segmenter.predict(frame)
        self.arms.append(
            climber(det.xyxy, det.confidence, det.data.get(KEYPOINTS), self.route, self.info.height)
        )
        self.times.append(time_s)

    def render(self, source: Path):
        arms = np.asarray(self.arms)
        states, self.review = infer_with_review(self.route, arms, self.info.height, self.info.fps)
        self.states = states
        self.cues = segments(states)
        focus = focus_path(arms, self.route)
        wanted = {}
        if self.config.page is not None:
            wanted = logbook_page.wanted(self.cues, arms, self.route)
        for i, frame in enumerate(replay_frames(source, len(states))):
            for cue, center in wanted.get(i, ()):
                self.stills[cue] = logbook_page.still(frame, cue, arms[i], center)
            yield draw(
                frame,
                self.route,
                arms[i],
                states,
                self.cues,
                focus[i],
                i,
                self.times[i],
                self.review[i],
            )

    def table(self):
        pad = round(self.config.padding_s * self.info.fps)
        return [
            dict(
                hold=e.hold,
                hand=e.hand,
                first=e.first,
                last=e.last,
                review_frames=int(self.review[e.first : e.last + 1, int(e.hand == "R")].sum()),
                first_s=round(self.times[e.first], 3),
                last_s=round(self.times[e.last], 3),
                clip_start=max(0, e.first - pad),
                clip_stop=min(len(self.times), e.last + 1 + pad),
            )
            for e in self.cues
        ]

    def summary(self):
        return {
            "model": self.config.model.model_dump(mode="json"),
            "inference_device": str(self.segmenter.device),
            "mapped_holds": {
                str(k): p.tolist() for k, p in zip(self.route.ids, self.route.centers, strict=True)
            },
            "suggestions": len(self.cues),
            "review_hand_frames": int(self.review.sum()),
            "holds_with_suggestions": sorted({e.hold for e in self.cues}),
            "padding_s": self.config.padding_s,
            "requested_hold": self.config.hold,
            "note": "Offline proximity suggestions only. Verify on the full recording.",
        }

    def finish(self, output_dir, stem):
        video = output_dir / f"{stem}_annotated.mp4"
        files = {
            f"hold {row['hold']} {row['hand']} at frame {row['first']}": export_cue(
                video, row, self.info.fps
            )
            for row in self.table()
            if row["hold"] == self.config.hold
        }
        if self.config.page is not None:
            files["logbook"] = logbook_page.write_page(
                output_dir / f"{stem}_logbook.html",
                self.config.page,
                video,
                self.cues,
                self.states,
                self.review,
                self.arms,
                self.route,
                self.stills,
                self.info.fps,
            )
        return files
