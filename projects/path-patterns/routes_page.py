"""The route editor: the learned routes on the picture, the vehicles on them, and the ones that
fit none, for a person to name, join, take out, answer and search.

Turned on by a ``page:`` section in the config. While the video is drawn, :class:`RoutesRecorder`
keeps where every vehicle was, one picture of each and a reduced copy of the video. At the end it
writes ``<stem>_editor.html`` (``routes.html``), which opens with a double click and needs no
server.

Every change on the page is judged again with the rule of ``logic.py`` (``fit_path`` and the stop
rule, repeated in the page's script and compared with it in ``tests/test_routes_page.py``), so the
page shows what a run with the edited routes says. The edited routes are saved in the format of
``<stem>_routes.json`` and go back in with ``run.py --routes``: a renamed route has another name,
joined routes share one, a route that was taken out is missing, and a path a person called normal
is one route more.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np
from logic import (
    REASON_TEXT,
    RouteModel,
    Track,
    Verdict,
    model_to_dict,
    path_length,
    smooth,
    track_path,
)
from pydantic import Field

from core.config import StrictModel
from core.recording import PageClip, write_page
from core.video import VideoInfo

TEMPLATE = Path(__file__).with_name("routes.html")
PICTURE_WH = (208, 130)


class RoutesPage(StrictModel):
    """The route editor."""

    title: str = ""
    note: str = ""
    """Shown under the title: where the video is from, its licence, what the page cannot say. Web
    addresses become links."""
    width: int = Field(960, ge=160)
    fps: float = Field(15.0, gt=0)
    crf: int = Field(29, ge=0, le=51)
    embed_mb: float = Field(60.0, ge=0)
    """A larger video is written next to the page instead of into it."""


class RoutesRecorder:
    """Notes what the page needs while the video is drawn, and writes the page."""

    def __init__(self, page: RoutesPage, info: VideoInfo) -> None:
        self.page = page
        self.info = info
        self.clip = PageClip(info, page.width, page.fps, page.crf)
        self.boxes: dict[int, list[list[int]]] = {}
        """Tracker id -> ``[picture of the page's video, x0, y0, x1, y1]`` in its pixels."""
        self.pictures: dict[int, tuple[float, np.ndarray]] = {}
        """Tracker id -> the largest view of it so far, and how large it was."""
        self.frames = 0

    def add(self, frame: np.ndarray, index: int, tracker_ids: Sequence[int],
            boxes: np.ndarray) -> None:
        """Feed one frame of the source with the tracked vehicles on it."""
        self.clip.add(frame, index)
        self.frames = index + 1
        for tracker_id, box in zip(tracker_ids, np.asarray(boxes, dtype=float).reshape(-1, 4),
                                   strict=True):
            tracker_id = int(tracker_id)
            mine = self.boxes.setdefault(tracker_id, [])
            shown = index // self.clip.every
            if not mine or mine[-1][0] != shown:
                mine.append([shown, *np.rint(box * self.clip.scale).astype(int).tolist()])
            size = self._seen(box)
            if size > 1.2 * self.pictures.get(tracker_id, (0.0, None))[0]:
                self.pictures[tracker_id] = (size, self._picture(frame, box))

    def _seen(self, box: np.ndarray) -> float:
        """Area of a box; much less for one that is cut off by the edge of the picture."""
        x0, y0, x1, y1 = box
        whole = x0 > 2 and y0 > 2 and x1 < self.info.width - 3 and y1 < self.info.height - 3
        return float((x1 - x0) * (y1 - y0)) * (1.0 if whole else 0.1)

    def _picture(self, frame: np.ndarray, box: np.ndarray) -> np.ndarray:
        """The vehicle with a little of the road around it."""
        height, width = frame.shape[:2]
        ratio = PICTURE_WH[0] / PICTURE_WH[1]
        x0, y0, x1, y1 = box
        w = min(width, height * ratio, max((x1 - x0) * 1.35, (y1 - y0) * 1.35 * ratio, 60.0))
        h = w / ratio
        left = int(np.clip((x0 + x1 - w) / 2, 0, width - w))
        top = int(np.clip((y0 + y1 - h) / 2, 0, height - h))
        crop = frame[top:top + max(1, round(h)), left:left + max(1, round(w))]
        return cv2.resize(crop, PICTURE_WH, interpolation=cv2.INTER_AREA)

    # -- the page --------------------------------------------------------------------------

    def write(self, out: Path, model: RouteModel, tracks: Sequence[Track],
              verdicts: Mapping[int, Verdict], class_names: Mapping[int, str],
              learned_here: bool) -> dict[str, Path]:
        return write_page(TEMPLATE, out, self.data(model, tracks, verdicts, class_names,
                                                   learned_here),
                          self.clip.take(), self.page.embed_mb)

    def data(self, model: RouteModel, tracks: Sequence[Track], verdicts: Mapping[int, Verdict],
             class_names: Mapping[int, str], learned_here: bool) -> dict:
        """Everything the page shows. Paths are in pixels of the source, boxes in pixels of the
        page's video, times in seconds."""
        file = model_to_dict(model)
        for route, exact in zip(file["routes"], model.routes, strict=True):
            route["path"] = exact.path.tolist()  # every digit: judged again on the page
            route["spread"] = float(exact.spread)
        length = self.frames / self.info.fps
        return {
            "title": self.page.title, "note": self.page.note,
            "width": self.clip.width, "height": self.clip.height, "scale": self.clip.scale,
            "fps": round(self.clip.fps, 4), "pace": 1, "parts": [[0, round(length, 3), 0]],
            "start": self._start(model, verdicts), "source_fps": self.info.fps,
            "learned": learned_here, "file": file, "reasons": REASON_TEXT,
            "vehicles": [self._vehicle(track, verdicts.get(track.track_id), model, class_names)
                         for track in tracks],
        }

    def _start(self, model: RouteModel, verdicts: Mapping[int, Verdict]) -> float:
        """The page opens where a vehicle was flagged, else where most vehicles are."""
        flags = [flag.frame for verdict in verdicts.values() for flag in verdict.flags]
        if flags:
            return round(min(flags) / self.info.fps, 2)
        counts: dict[int, int] = {}
        for boxes in self.boxes.values():
            for shown, *_ in boxes:
                counts[shown] = counts.get(shown, 0) + 1
        return round(max(counts, key=counts.get) / self.clip.fps, 2) if counts else 0.0

    def _vehicle(self, track: Track, verdict: Verdict | None, model: RouteModel,
                 class_names: Mapping[int, str]) -> dict:
        fps, settings = self.info.fps, model.settings
        points = smooth(track.points, settings.smooth_window)
        keep = np.unique(np.r_[np.arange(0, len(points), self.clip.every), len(points) - 1])
        best = max((self.pictures[i] for i in track.tracker_ids if i in self.pictures),
                   key=lambda picture: picture[0], default=None)
        code = "" if best is None else base64.b64encode(
            cv2.imencode(".jpg", best[1], [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()).decode()
        return {
            "id": track.track_id, "ids": [int(i) for i in track.tracker_ids],
            "kind": class_names.get(int(track.class_id), str(track.class_id)),
            "from": round(track.first_frame / fps, 3), "to": round(track.last_frame / fps, 3),
            "length": round(path_length(points)),
            "line": [[round(int(track.frames[k]) / fps, 3), *np.round(points[k], 1).tolist()]
                     for k in keep],
            "boxes": sorted(box for i in track.tracker_ids for box in self.boxes.get(i, [])),
            "picture": code,
            # What logic.fit_path and logic.judge need; None: it moved too little to be judged.
            "path": None if verdict is None else track_path(track, settings).tolist(),
            "stops": [] if verdict is None else [
                [round(first / fps, 3), round(last / fps, 3), *np.round(place, 3).tolist()]
                for first, last, place in verdict.stops],
            "flags": [] if verdict is None else [
                {"reason": flag.reason, "at": round(flag.frame / fps, 3)}
                for flag in verdict.flags],
        }
