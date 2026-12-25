"""A five-frame packet contains an empty board, three updates and one removal check."""

from typing import Literal

import cv2
import display
import logbook_page
import numpy as np
from logic import decide, new_tip, score
from pydantic import Field

from core.config import ConfigPath, StrictModel
from core.logbook import LogbookPage
from core.offline import OfflinePipeline, replay_frames
from core.review import matches_sample

DIGEST = "3ae6565aed685447333e52a47f9bb227c2aef25ed17b964893fb876e34d0da58"


class DartConfig(StrictModel):
    source: ConfigPath
    output_dir: ConfigPath
    device: Literal["cpu", "auto", "cuda:0"] = "cpu"
    max_frames: int | None = Field(None, ge=1)
    show: bool = False
    page: LogbookPage | None = None
    """Also write the dart log, ``<stem>_logbook.html`` (``logbook_page.py``)."""


def split_views(frame):
    h, w = frame.shape[:2]
    return (frame[: h // 2, : w // 2], frame[: h // 2, w // 2 :], frame[h // 2 :, : w // 2])


def centers(maps, tips):
    points = [p for p in tips if p is not None]
    if not points:
        return [None] * 3
    middle = np.median(points, axis=0)
    centers = []
    for H, pt in zip(maps, tips, strict=True):
        if H is None:
            centers.append(None)
            continue
        focus = middle if pt is None else pt
        v = cv2.perspectiveTransform(np.array([[focus]], float), np.linalg.inv(H))[0, 0]
        centers.append(tuple(v))
    return centers


class DartPipeline(OfflinePipeline):
    def __init__(self, config, engine):
        self.config = config
        self.engine = engine

    def start(self, info):
        if info.width % 2 or info.height % 2 or info.width * 9 != info.height * 16:
            raise ValueError("Use a 16:9 video with a 2 by 2 grid and three synchronised views.")
        self.rows = []
        self.targets = []
        self.tips = []
        self.shots = {}
        self.interval = 1 / info.fps
        self.sample = matches_sample(self.config.source, DIGEST, size=9104716)

    def observe(self, frame, index, time_s):
        group, step = divmod(index, 5)
        images = split_views(frame)
        if step == 0:
            self.maps = [self.engine.board(im) for im in images]
        current = [self.engine.tips(h, im) for h, im in zip(self.maps, images, strict=True)]
        tips = (
            [new_tip(old, now) for old, now in zip(self.last, current, strict=True)]
            if step
            else [None] * 3
        )
        self.last = current
        self.tips.append(tips)
        reading = decide(tips)
        baseline = decide(tips[:1])
        throw = step in (1, 2, 3)
        self.rows.append(
            dict(
                frame=index,
                group=group,
                step=step,
                video_s=round(time_s, 4),
                **{
                    f"cam{i}": (
                        "offline" if self.maps[i] is None else score(p)[0] if p is not None else ""
                    )
                    for i, p in enumerate(tips)
                },
                reason=reading.reason if throw else ("setup" if not step else "removal"),
                suggestion=reading.suggestion if throw else "",
                reviewer="Pending" if throw else "",
                wire_mm=round(reading.wire, 2) if throw and reading.wire is not None else None,
                calibrated=sum(h is not None for h in self.maps),
                single=baseline.suggestion if throw else "",
                removal_multi_flag=bool(step == 4 and reading.suggestion),
                removal_single_flag=bool(step == 4 and baseline.suggestion),
            )
        )
        self.targets.append(centers(self.maps, tips) if step else self.maps)

    def render_fps(self, info):
        return 1.0

    def render(self, source):
        last = None
        for row, focus, frame in zip(
            self.rows, self.targets, replay_frames(source, len(self.rows)), strict=True
        ):
            views = split_views(frame)
            if self.config.page is not None and row["step"] in (1, 2, 3):
                self.shots[row["frame"]] = logbook_page.pictures(
                    last, views, row, focus, self.tips[row["frame"]]
                )
            yield display.view(last if row["step"] else None, views, row, focus)
            last = views

    def summary(self):
        throws = [r for r in self.rows if r["step"] in (1, 2, 3)]
        return dict(
            **self.engine.info,
            sample=self.sample,
            throws=len(throws),
            suggested=sum(bool(r["suggestion"]) for r in throws),
            held=sum(not r["suggestion"] for r in throws),
            complete_groups=len(self.rows) // 5,
            partial_group_frames=len(self.rows) % 5,
            removal_flags=sum(r["removal_multi_flag"] for r in self.rows),
            calibrated_views=sum(r["calibrated"] for r in self.rows if r["step"] == 0),
            note="Each throw needs a human decision. No points are added.",
        )

    def table(self):
        return self.rows

    def finish(self, output_dir, stem):
        if self.config.page is None:
            return {}
        path = output_dir / f"{stem}_logbook.html"
        length = self.rows[-1]["video_s"] + self.interval
        return {
            "logbook": logbook_page.write_page(
                path, self.config.page, self.rows, self.tips, self.shots, length
            )
        }
