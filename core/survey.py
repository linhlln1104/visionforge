"""A survey sheet over a flight: the place from above with every object found on it, which a person
checks, corrects and measures.

A project hands over what it found (:class:`Found`: a class, an outline, its boxes in the video,
some numbers) and :func:`write_survey` puts everything into one HTML file (``survey.html``) that
opens with a double click and needs no server. There are two kinds of sheet:

* **the video itself is the picture** (a drone that hovers): the page opens on the frame the
  project recommends, any other frame can be surveyed, and the outlines follow the boxes. Two
  counts: in this picture, and in the whole clip;
* **a still picture** (``picture=``: a map stitched from the flight): the outlines stay where
  :attr:`Found.outline` puts them. With ``places`` (where every video frame lies on the picture)
  the video plays inside the map, and with a :class:`Route` the way of the camera can be clicked.

::

    seen = Sightings(info.resolution_wh)               # while the video runs
    clip = PageClip(info, page.width, page.fps, page.crf)
    seen.add(frame, index, tracked, detections); clip.add(frame, index)
    ...
    write_survey(out, page, clip, [Found("7", "car", seen.frames([7]), seen.boxes([7]), ...)],
                 classes=["car", "lorry"], frame_wh=info.resolution_wh, frames=count,
                 measures=[Measure("length", "Length", "length", chart=True)])

A person opens an object, sees it close up and says that it is right, gives it another class, takes
it out or adds one that was missed; they draw named areas, measure a distance and set the scale from
a length they know. Every total follows and is shown next to the program's own. All coordinates are
pixels of the picture (x to the right, y down). The sheet does not know where on earth it is, and
its CSV says pixels: a map program can place it once the picture itself has been placed.

Users: ``projects/aerial-counting/survey_page.py``, ``projects/drone-mosaic/survey_page.py``.
"""

from __future__ import annotations

import base64
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import supervision as sv
from pydantic import Field

from core.config import ConfigPath, PolygonConfig, StrictModel
from core.recording import PageClip, write_page

TEMPLATE = Path(__file__).with_name("survey.html")
PICTURE_SIDE = 4096
"""A still picture is shrunk to at most this many pixels a side; coordinates stay as they are."""
SAVED_FORMAT = "survey-sheet"


class SurveyPage(StrictModel):
    """What the page says and how it carries the video."""

    title: str = "Survey sheet"
    note: str = ""
    """Under the title: where the pictures are from, what the numbers are not. Web addresses
    become links."""
    question: str = "Is this right?"
    areas: list[PolygonConfig] = Field(default_factory=list)
    """Named areas that are on the page from the start."""
    saved: ConfigPath | None = None
    """A file saved from an earlier page (*Save my work*): its areas are put on this one too."""
    width: int = Field(1280, ge=160)
    fps: float = Field(30.0, gt=0)
    """The video in the page: at most this wide and this fast."""
    crf: int = Field(28, ge=0, le=51)
    embed_mb: float = Field(60.0, ge=0)
    """A larger video is written next to the page instead of into it."""


@dataclass
class Measure:
    """A number every object has. ``length`` is in pixels of the picture and is shown in metres
    once a scale is known; ``angle`` is an axis, 0 to 180 degrees counter-clockwise on screen from
    the horizontal. ``length``, ``width`` and ``heading`` are the keys that the page fills in for
    an object added by hand."""

    key: str
    label: str
    kind: Literal["length", "angle", "number"] = "number"
    unit: str = ""
    digits: int = 0
    chart: bool = False
    """Also show how it is spread, as a chart that filters the picture."""


@dataclass
class Found:
    """One object."""

    id: str
    label: str
    """One of the sheet's classes."""
    frames: np.ndarray
    """The video frames it was found in, in order."""
    boxes: np.ndarray
    """``(n, 4, 2)``: its corners in those frames, in pixels of the video."""
    at: int
    """The frame that shows it best."""
    numbers: Mapping[str, float | None] = field(default_factory=dict)
    """By :attr:`Measure.key`; ``None``: cannot be said."""
    state: str = ""
    """One of the sheet's states (``parked``, ``moving``)."""
    outline: np.ndarray | None = None
    """``(k, 2)``: its place on a still picture."""
    trail: np.ndarray | None = None
    """``(k, 2)``: how a moving object went over a still picture."""
    sure: float | None = None
    """How sure the model was, 0 to 1. Of the doubtful ones the least sure comes first."""
    doubt: str = ""
    """Why a person should look at it; such objects wait in "To check"."""
    counted: bool = True
    """``False``: found, but the program leaves it out of its total. It counts once a person has
    said yes."""
    photo: bytes = b""
    """A close-up, see :func:`close_up`."""
    facts: Mapping[str, str] = field(default_factory=dict)


@dataclass
class Route:
    """The way of the camera over a still picture, and how well its frames fit together."""

    frames: Sequence[int]
    points: np.ndarray
    """``(n, 2)``: where the middle of each of these frames lies on the picture."""
    values: Sequence[float | None]
    """Per frame: how well it fits to the one before (``None`` for the first)."""
    label: str = "matching points"
    limit: float | None = None
    """Under this the fit is not to be trusted."""
    weak: Sequence[bool] = ()
    facts: Sequence[Mapping[str, str]] = ()


def close_up(frame: np.ndarray, corners: np.ndarray, zoom: float = 2.6, least: float = 96.0,
             quality: int = 85) -> bytes:
    """A JPEG of the object with its surroundings, 16:10, not enlarged."""
    height, width = frame.shape[:2]
    corners = np.asarray(corners, dtype=float).reshape(-1, 2)
    (x0, y0), (x1, y1) = corners.min(axis=0), corners.max(axis=0)
    w = min(max(zoom * max(x1 - x0, 1.6 * (y1 - y0)), least), width, 1.6 * height)
    h = w / 1.6
    left = float(np.clip((x0 + x1 - w) / 2, 0, width - w))
    top = float(np.clip((y0 + y1 - h) / 2, 0, height - h))
    crop = frame[int(top):max(int(top) + 1, round(top + h)),
                 int(left):max(int(left) + 1, round(left + w))]
    if crop.shape[1] > 480:
        crop = cv2.resize(crop, (480, 300), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("the picture could not be encoded")
    return data.tobytes()


@dataclass
class Sighting:
    """One object in one frame."""

    frame: int
    corners: np.ndarray
    confidence: float
    label: int
    """The class the model gave in this frame, before the tracker's vote."""
    cut: bool
    """The box touches the edge of the picture, so the object may be longer."""


class Sightings:
    """Where every followed object was, and its best picture: feed it while the video runs."""

    def __init__(self, frame_wh: tuple[int, int], corners_key: str = "xyxyxyxy",
                 margin: float = 3.0) -> None:
        self.frame_wh = frame_wh
        self.corners_key = corners_key
        self.margin = margin
        self.tracks: dict[int, list[Sighting]] = defaultdict(list)
        self.loose: list[tuple[Sighting, bytes]] = []
        """What the model found and the tracker did not take, with a picture of each."""
        self._best: dict[int, tuple[float, int, bytes]] = {}

    def _all(self, found: sv.Detections) -> np.ndarray:
        """Corners ``(n, 4, 2)``; those of the upright box where there are no rotated ones."""
        corners = found.data.get(self.corners_key)
        if corners is not None and len(corners) == len(found):
            return np.asarray(corners, dtype=float).reshape(-1, 4, 2)
        x0, y0, x1, y1 = np.asarray(found.xyxy, dtype=float).reshape(-1, 4).T
        return np.stack([np.stack(p, axis=-1) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))],
                        axis=1)

    def _sighting(self, index: int, found: sv.Detections, k: int, corners: np.ndarray,
                  label: int) -> Sighting:
        x0, y0, x1, y1 = (float(v) for v in found.xyxy[k])
        width, height = self.frame_wh
        cut = x0 <= self.margin or y0 <= self.margin or x1 >= width - self.margin \
            or y1 >= height - self.margin
        sure = 1.0 if found.confidence is None else float(found.confidence[k])
        return Sighting(index, corners, sure, label, cut)

    def add(self, frame: np.ndarray, index: int, tracked: sv.Detections,
            detections: sv.Detections | None = None) -> None:
        """One frame: the followed objects, and everything the model found on it."""
        taken: set[int] = set()
        for k, corners in enumerate(self._all(tracked) if len(tracked) else ()):
            label = int(tracked.class_id[k])
            if detections is not None and len(detections):
                same = np.abs(detections.xyxy - tracked.xyxy[k]).sum(axis=1)
                raw = int(np.argmin(same))
                if same[raw] < 1.0:
                    taken.add(raw)
                    label = int(detections.class_id[raw])
            seen = self._sighting(index, tracked, k, corners, label)
            track = int(tracked.tracker_id[k])
            self.tracks[track].append(seen)
            score = seen.confidence - seen.cut
            if track not in self._best or score > self._best[track][0] + 0.02:
                self._best[track] = score, index, close_up(frame, corners)
        if detections is None or not len(detections):
            return
        for k, corners in enumerate(self._all(detections)):
            if k not in taken:
                seen = self._sighting(index, detections, k, corners, int(detections.class_id[k]))
                self.loose.append((seen, close_up(frame, corners)))

    def of(self, tracks: Sequence[int]) -> list[Sighting]:
        """All sightings of an object, which the tracker may have lost and found again."""
        return sorted((seen for track in tracks for seen in self.tracks.get(track, [])),
                      key=lambda seen: seen.frame)

    def frames(self, tracks: Sequence[int]) -> np.ndarray:
        return np.array([seen.frame for seen in self.of(tracks)], dtype=int)

    def boxes(self, tracks: Sequence[int]) -> np.ndarray:
        return np.array([seen.corners for seen in self.of(tracks)]).reshape(-1, 4, 2)

    def best(self, tracks: Sequence[int]) -> tuple[int, bytes]:
        """The frame that shows the object best, and its close-up."""
        _, frame, photo = max((self._best[t] for t in tracks if t in self._best),
                              key=lambda b: b[0], default=(0.0, 0, b""))
        return frame, photo


def confidence(sightings: Sequence[Sighting]) -> float:
    """The middle confidence of an object's sightings."""
    return float(np.median([seen.confidence for seen in sightings])) if sightings else math.nan


def class_share(sightings: Sequence[Sighting], label: int) -> float:
    """In which share of its frames the model itself gave the object this class."""
    return float(np.mean([seen.label == label for seen in sightings])) if sightings else math.nan


def saved_areas(path: Path) -> list[PolygonConfig]:
    """The areas of a file saved from a page."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["format"] != SAVED_FORMAT:
            raise KeyError(SAVED_FORMAT)
        return [PolygonConfig(name=area["name"], points=area["points"]) for area in data["areas"]]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path} was not saved from a survey sheet") from error


def _blob(values: np.ndarray, kind: str) -> str:
    return base64.b64encode(np.asarray(values).astype(kind).tobytes()).decode()


def _ring(points: np.ndarray | None, digits: int = 1) -> list[list[float]] | None:
    return None if points is None else np.round(np.asarray(points, float), digits).tolist()


def survey_data(page: SurveyPage, clip: PageClip, found: Sequence[Found], *,
                classes: Sequence[str], frame_wh: tuple[int, int], frames: int,
                measures: Sequence[Measure] = (), states: Sequence[str] = (),
                noun: tuple[str, str] = ("object", "objects"),
                picture: np.ndarray | None = None, places: np.ndarray | None = None,
                route: Route | None = None, start: int = 0, start_label: str = "",
                scale: float | None = None, unit: tuple[str, float] | None = None,
                bins: int = 12) -> dict:
    """Everything the page shows, without the video.

    ``frames``: how many the video has; ``start``: the one the page opens on, ``start_label``: the
    button that leads back to it ("Fullest picture"). ``places``: ``(frames, 2, 3)``, from pixels
    of a video frame to pixels of ``picture``. ``scale``: metres per pixel of the picture.
    ``unit``: a length to compare with while there is no scale (``("car lengths", 46.7)``).
    ``bins``: sectors of a chart of angles."""
    if len({item.id for item in found}) != len(found):
        raise ValueError("every object needs its own id")
    unknown = {item.label for item in found} - set(classes)
    unknown |= {item.state for item in found if item.state} - set(states)
    if unknown:
        raise ValueError(f"not among the classes and states: {', '.join(sorted(unknown))}")
    if picture is not None and any(item.outline is None for item in found):
        raise ValueError("on a still picture every object needs an outline")
    if places is not None and (picture is None or len(places) != frames):
        raise ValueError("places: one for every video frame, on a still picture")
    fps = clip.fps * clip.every
    width, height = frame_wh if picture is None else (picture.shape[1], picture.shape[0])
    areas = [*page.areas]
    names = {area.name for area in areas}
    if page.saved is not None:
        areas += [area for area in saved_areas(page.saved) if area.name not in names]

    items, stamps, corners = [], [np.zeros(0)], [np.zeros((0, 4, 2))]
    offset = 0
    for item in found:
        shown = np.flatnonzero(np.asarray(item.frames) % clip.every == 0)
        stamps.append(np.asarray(item.frames)[shown] // clip.every)
        corners.append(np.asarray(item.boxes, float).reshape(-1, 4, 2)[shown])
        first, last = (int(item.frames[0]), int(item.frames[-1])) if len(item.frames) else \
            (item.at, item.at)
        items.append({
            "id": item.id, "label": item.label, "state": item.state, "from": offset,
            "n": len(shown), "at": round(item.at / fps, 3), "first": round(first / fps, 2),
            "last": round(last / fps, 2), "seen": len(item.frames),
            "numbers": {key: None if value is None or not math.isfinite(value)
                        else round(float(value), 3) for key, value in item.numbers.items()},
            "sure": None if item.sure is None else round(item.sure, 3), "doubt": item.doubt,
            "counted": item.counted, "outline": _ring(item.outline), "trail": _ring(item.trail),
            "photo": base64.b64encode(item.photo).decode(),
            "facts": {key: str(value) for key, value in item.facts.items()},
        })
        offset += len(shown)
    length = max(1, math.ceil(frames / clip.every)) / clip.fps
    return {
        "title": page.title, "note": page.note, "question": page.question, "noun": list(noun),
        "width": int(width), "height": int(height), "frame": [int(v) for v in frame_wh],
        "fps": round(clip.fps, 5), "pace": clip.pace, "parts": [[0, round(length, 4), 0]],
        "start": round(start / fps, 3), "best": start_label,
        "picture": "" if picture is None else base64.b64encode(_still(picture)).decode(),
        "places": "" if places is None else
        _blob(np.asarray(places, float)[::clip.every].transpose(0, 2, 1).reshape(-1), "<f4"),
        "route": None if route is None else {
            "label": route.label, "limit": route.limit,
            "stops": [{
                "at": round(int(frame) / fps, 3), "x": round(float(x), 1), "y": round(float(y), 1),
                "value": None if value is None else round(float(value), 3),
                "weak": bool(route.weak[k]) if len(route.weak) else False,
                "facts": dict(route.facts[k]) if len(route.facts) else {},
            } for k, (frame, (x, y), value) in enumerate(
                zip(route.frames, route.points, route.values, strict=True))],
        },
        "classes": list(classes), "states": list(states), "bins": bins,
        "measures": [{"key": m.key, "label": m.label, "kind": m.kind, "unit": m.unit,
                      "digits": m.digits, "chart": m.chart} for m in measures],
        "scale": scale, "unit": None if unit is None else [unit[0], round(float(unit[1]), 3)],
        "areas": [{"name": area.name,
                   "area": np.round(area.to_pixels(width, height, exact=True), 1).tolist()}
                  for area in areas],
        "items": items,
        "stamps": _blob(np.concatenate(stamps), "<i4"),
        "boxes": _blob(np.clip(np.round(np.concatenate(corners)), -32768, 32767).reshape(-1),
                       "<i2"),
    }


def _still(picture: np.ndarray) -> bytes:
    largest = max(picture.shape[:2])
    if largest > PICTURE_SIDE:
        factor = PICTURE_SIDE / largest
        picture = cv2.resize(picture, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("the picture could not be encoded")
    return data.tobytes()


def write_survey(out: str | Path, page: SurveyPage, clip: PageClip, found: Sequence[Found],
                 **parts) -> dict[str, Path]:
    """Write the page to ``out``; the other arguments are those of :func:`survey_data`. Returns
    ``{"page": out}``, with ``"video"`` when the video was too large to go into it."""
    data = survey_data(page, clip, found, **parts)
    return write_page(TEMPLATE, Path(out), data, clip.take(), page.embed_mb)
