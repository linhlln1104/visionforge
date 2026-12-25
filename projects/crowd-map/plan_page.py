"""The crowd plan: the video and the ground in metres side by side, in step.

Turned on by the ``page:`` section of the config. :class:`PlanRecorder` keeps where everybody stood
on every picture; at the end it writes ``<stem>_plan.html`` (``plan.html``): every person a dot on
the plan, places a person draws on it with people per square metre, the moments over a density
limit, distances that can be measured, and what the scale is worth. It opens with a double click
and needs no server.

Positions are given in *plan metres*: right and down from the top left corner of the map of
``logic.MapView``. The page counts again from them with the rules of ``logic.py`` (nearest
person, density, walking speed), because a person can leave a dot out or change what "close" means.
"""

from __future__ import annotations

import base64
from collections.abc import Collection, Mapping, Sequence
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from logic import MapView, apply_homography, running_median
from pydantic import Field

from core.config import PolygonConfig, StrictModel
from core.recording import PageClip, write_page
from core.video import VideoInfo

TEMPLATE = Path(__file__).with_name("plan.html")


class PlanPage(StrictModel):
    """The crowd plan page (``plan.html``)."""

    title: str = ""
    note: str = ""
    """Shown under the title: what the recording is, its licence. Web addresses become links."""
    places: list[PolygonConfig] = Field(default_factory=list)
    """Named places on the first frame; more can be drawn on the page."""
    limit_pm2: float = Field(1.0, gt=0)
    """Moments with a spot denser than this become records; can be changed on the page."""
    twin_m: float = Field(0.3, ge=0)
    """Two people this close for half a second are put before the person: maybe one, found twice."""
    fast_ms: float = Field(2.0, gt=0)
    """So is somebody faster than this: running, or their feet point jumped."""
    distance_error: float | None = Field(None, gt=0, lt=1)
    """How far off distances of this camera can be (0.05 = 5 %), shown next to them."""
    density_error: float | None = Field(None, gt=0, lt=1)
    width: int = Field(1280, ge=160)
    fps: float = Field(30.0, gt=0)
    crf: int = Field(27, ge=0, le=51)
    embed_mb: float = Field(40.0, ge=0)
    """A larger video is written next to the page instead of into it."""

    def without_sample(self, keep: Collection[str] = ()) -> PlanPage:
        """The same page for another video: the note, the places and the errors are about the
        sample. ``keep`` names those that were given for this video."""
        own = {"note": "", "places": [], "distance_error": None, "density_error": None}
        return self.model_copy(update={k: v for k, v in own.items() if k not in keep})


def twins(tracks: Mapping[int, Mapping[int, np.ndarray]], near: float, steady: int
          ) -> list[tuple[int, int, float, int]]:
    """Pairs that are probably one person found twice: ``(first, second, distance, frame)``.

    ``tracks`` has the position per frame for every id. The distance is the smallest after a
    running median over ``steady`` common frames, the frame the one where they are nearest.
    """
    found = []
    for a, b in combinations(sorted(tracks), 2):
        frames = sorted(tracks[a].keys() & tracks[b].keys())
        if len(frames) < steady:
            continue
        apart = np.linalg.norm([tracks[a][k] - tracks[b][k] for k in frames], axis=1)
        if apart.min() >= near:
            continue
        smallest = float(running_median(apart, steady).min())
        if smallest < near:
            found.append((a, b, round(smallest, 2), frames[int(apart.argmin())]))
    return sorted(found, key=lambda pair: pair[2])


class PlanRecorder:
    """Collects what the page needs while the pipeline runs."""

    def __init__(self, page: PlanPage, info: VideoInfo, view: MapView,
                 to_plan_px: np.ndarray) -> None:
        self.page = page
        self.info = info
        self.view = view
        self.clip = PageClip(info, page.width, page.fps, page.crf)
        self.to_plan = np.diag([1 / view.pixels_per_m, 1 / view.pixels_per_m, 1.0])
        self.from_frame = self.to_plan @ to_plan_px  # first frame px -> plan metres
        self.people: dict[int, dict[int, tuple]] = {}
        """Per id and page picture: ``(x, y, right, down, box, feet estimated)``."""
        self.to_video: list[list[float]] = []
        self.seen: list[list] = []
        self.square_metres: list[float] = []
        self.masks: list[list[int]] = []
        self.mask_of: list[int] = []
        self._mask_index: dict[tuple, int] = {}

    def _plan(self, ground: np.ndarray) -> np.ndarray:
        return self.view.to_map(ground) / self.view.pixels_per_m

    def add(self, frame: np.ndarray, index: int, *, ids: np.ndarray, ground: np.ndarray,
            velocities: np.ndarray, boxes: np.ndarray, estimated: np.ndarray,
            to_reference: np.ndarray, visible_ground: np.ndarray, visible_m2: float,
            in_view: np.ndarray) -> None:
        """One frame: everybody on the plan, and which part of the ground it shows."""
        self.clip.add(frame, index)
        if index % self.clip.every:
            return
        slot = index // self.clip.every
        plan = self._plan(ground) if len(ground) else np.zeros((0, 2))
        speeds = (self.view.direction_on_map(velocities) * [1, -1] if len(velocities)
                  else np.zeros((0, 2)))
        for k, person in enumerate(ids):
            self.people.setdefault(int(person), {})[slot] = (
                *plan[k], *speeds[k], np.asarray(boxes[k]) * self.clip.scale, bool(estimated[k]))
        zoom = np.diag([self.clip.scale, self.clip.scale, 1.0])
        matrix = zoom @ np.linalg.inv(self.from_frame @ to_reference)
        self.to_video.append([float(f"{v:.8g}") for v in (matrix / matrix[2, 2]).ravel()])
        self.seen.append(np.round(self._plan(visible_ground), 3).tolist()
                         if len(visible_ground) >= 3 else [])
        self.square_metres.append(round(visible_m2, 4))
        rows = []  # the cells in view: first and last column of every row (the area is convex)
        for row in in_view:
            columns = np.flatnonzero(row)
            rows += [int(columns[0]), int(columns[-1])] if len(columns) else [1, 0]
        key = tuple(rows)
        if key not in self._mask_index:
            self._mask_index[key] = len(self.masks)
            self.masks.append(rows)
        self.mask_of.append(self._mask_index[key])

    # -- results ---------------------------------------------------------------------------

    def _person(self, person: int) -> dict:
        slots = self.people[person]
        first, last = min(slots), max(slots)
        places, speeds, boxes, guessed = [], [], [], ""
        for slot in range(first, last + 1):
            if slot not in slots:
                places += [None, None]
                speeds += [None, None]
                boxes.append(0)
                guessed += "-"
                continue
            x, y, right, down, box, estimated = slots[slot]
            places += [round(float(x), 6), round(float(y), 6)]
            speeds += [None, None] if np.isnan(right) else [round(float(right), 6),
                                                            round(float(down), 6)]
            boxes.append(np.round(box).astype(int).tolist())
            guessed += "1" if estimated else "0"
        return {"id": person, "from": first, "xy": places, "v": speeds, "box": boxes,
                "est": guessed}

    def page_data(self, *, background: np.ndarray, area: np.ndarray, rectangle: np.ndarray,
                  rectangle_m: Sequence[float], cells: Sequence[int], cell_m: float,
                  sigma_m: float, scale_max: float, proximity_m: float, moving_ms: float,
                  min_seconds: float, steady_seconds: float, speeds: bool,
                  start: int) -> dict:
        """Everything the page shows. ``area`` and ``rectangle`` are ground metres."""
        page, fps = self.page, self.clip.fps
        frames = len(self.to_video)
        steady = max(1, round(steady_seconds * fps))
        size = (self.info.width, self.info.height)
        tracks = {person: {slot: np.array(row[:2]) for slot, row in slots.items()}
                  for person, slots in self.people.items()}
        picture = cv2.imencode(".jpg", background, [cv2.IMWRITE_JPEG_QUALITY, 82])[1]
        return {
            "title": page.title, "note": page.note, "fps": round(fps, 5), "pace": 1,
            "width": self.clip.width, "height": self.clip.height, "frames": frames,
            "parts": [[0, round(max(1, frames) / fps, 4), 0]],
            "start": round(start // self.clip.every / fps, 4),
            "plan": {
                "width": round(background.shape[1] / self.view.pixels_per_m, 4),
                "height": round(background.shape[0] / self.view.pixels_per_m, 4),
                "picture": base64.b64encode(picture.tobytes()).decode(),
                "area": np.round(self._plan(area), 3).tolist(),
                "rectangle": np.round(self._plan(rectangle), 3).tolist(),
                "rectangle_m": list(rectangle_m),
            },
            "columns": int(cells[0]), "rows": int(cells[1]), "cell": cell_m, "sigma": sigma_m,
            "scale_max": scale_max, "close": proximity_m, "moving": moving_ms,
            "min_seconds": min_seconds, "steady": steady, "speeds": speeds,
            "limit": page.limit_pm2, "fast": page.fast_ms,
            "distance_error": page.distance_error, "density_error": page.density_error,
            "places": [{"name": place.name, "points": np.round(apply_homography(
                self.from_frame, place.to_pixels(*size, exact=True)), 3).tolist()}
                for place in page.places],
            "to_video": self.to_video, "seen": self.seen, "m2": self.square_metres,
            "masks": self.masks, "mask": self.mask_of,
            "people": [self._person(person) for person in
                       sorted(self.people, key=lambda p: (min(self.people[p]), p))],
            "twins": [list(pair) for pair in twins(tracks, page.twin_m, steady)],
        }

    def finish(self, out: Path, data: dict) -> dict[str, Path]:
        return write_page(TEMPLATE, out, data, self.clip.take(), self.page.embed_mb)
