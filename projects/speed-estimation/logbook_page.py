"""The speed log: one record per measured vehicle with its picture, its way over the road, its part
of the video and its speed, in the shared logbook (``core/logbook.py``).

Every number is the one of ``logic.py`` and of ``<stem>_vehicles.csv``; nothing is decided here. A
person can correct what a vehicle is or leave one out, and the mean speeds follow. The speed itself
cannot be typed: nobody can read a speed off a picture.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from logic import RoadPlane, SpeedEstimator, VehicleSpeed

from core.annotate import BLACK, YELLOW
from core.finder import Clip
from core.logbook import (
    Curve,
    Entry,
    LogbookPage,
    Result,
    Total,
    Value,
    photo,
    write_logbook,
)

CAVEAT = ("Estimates from a rectangle measured on the road, not from an approved instrument: for a "
          "survey, never for a fine.")
MARGIN = 0.03
"""A speed this close to the threshold (as a share of it) can be on either side. 2 to 3 % is what a
careful calibration is worth (README, "Uncertainty")."""
SHORT_WINDOWS = 1.5
"""A vehicle measured for less than this many speed windows has hardly more than one reading."""
UNSTEADY = 0.5
"""Readings that lie further apart than this share of the mean speed: it braked hard, or something
covered its wheels."""
MEANS = 4
"""Kinds of vehicle with their own mean at the top; the table has them all."""
DOT_SECONDS = 0.5
WAY = (249, 142, 165)


# -- the best picture of every vehicle ---------------------------------------------------------

@dataclass
class View:
    """The frame that shows one vehicle largest."""

    index: int
    box: tuple[float, ...]
    image: np.ndarray | bytes
    """The frame itself while the vehicle is on the road, a JPEG once it is gone."""

    def frame(self) -> np.ndarray:
        if isinstance(self.image, bytes):
            return cv2.imdecode(np.frombuffer(self.image, np.uint8), cv2.IMREAD_COLOR)
        return self.image


class Views:
    """Keeps a :class:`View` of every vehicle. ``patience``: a vehicle not seen for this many
    frames is gone, so memory holds full frames only of those on the road."""

    def __init__(self, patience: int) -> None:
        self.patience = patience
        self.views: dict[int, View] = {}
        self._seen: dict[int, int] = {}

    def add(self, index: int, frame: np.ndarray, ids: Sequence[int], boxes: np.ndarray) -> None:
        for tracker_id, box in zip((int(i) for i in ids), boxes, strict=True):
            box = tuple(float(v) for v in box)
            view = self.views.get(tracker_id)
            if view is None or _area(box) > _area(view.box):
                self.views[tracker_id] = View(index, box, frame)
            self._seen[tracker_id] = index
        for tracker_id in [i for i, last in self._seen.items() if index - last > self.patience]:
            del self._seen[tracker_id]
            view = self.views[tracker_id]
            if not isinstance(view.image, bytes):
                view.image = photo(view.image, view.image.shape[1], quality=90)


def _area(box: Sequence[float]) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def close_up(frame: np.ndarray, box: Sequence[float], ratio: float = 1.6) -> np.ndarray:
    """The vehicle and little else, so that nobody takes the one next to it for it."""
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = box
    h = min(height, width / ratio, max(1.3 * (y1 - y0), 1.3 * (x1 - x0) / ratio, 0.15 * height))
    w = h * ratio
    left = float(np.clip((x0 + x1 - w) / 2, 0, width - w))
    top = float(np.clip((y0 + y1 - h) / 2, 0, height - h))
    return frame[int(top):round(top + h), int(left):round(left + w)]


def draw_way(frame: np.ndarray, plane: RoadPlane, frames: Sequence[int],
             positions: np.ndarray, fps: float) -> np.ndarray:
    """The measured way of a vehicle on the frame: an arrow through every contact point, a dot
    each half second, and the calibration rectangle the metres come from."""
    scene = frame.copy()
    size = max(2, round(min(scene.shape[:2]) / 240))
    quad = np.rint(plane.image_points).astype(np.int32)
    cv2.polylines(scene, [quad], True, YELLOW, max(1, size // 2), cv2.LINE_AA)
    spots = plane.to_image(positions)
    line = np.rint(spots).astype(np.int32)
    back = line[max(0, len(line) - 1 - max(1, round(fps / 5)))]  # the arrow head points along this
    for colour, thick in ((BLACK, size + 3), (WAY, size)):
        cv2.polylines(scene, [line.reshape(-1, 1, 2)], False, colour, thick, cv2.LINE_AA)
        length = max(1.0, float(np.hypot(*(line[-1] - back))))
        cv2.arrowedLine(scene, _pixel(back), _pixel(line[-1]), colour, thick, cv2.LINE_AA,
                        tipLength=min(1.0, 8 * size / length))
    step = max(1, round(DOT_SECONDS * fps))
    for spot, index in zip(line, frames, strict=True):
        if (index - frames[0]) % step == 0:
            cv2.circle(scene, _pixel(spot), size + 2, BLACK, -1, cv2.LINE_AA)
            cv2.circle(scene, _pixel(spot), size, (255, 255, 255), -1, cv2.LINE_AA)
    return scene


def _pixel(point: Sequence[float]) -> tuple[int, int]:
    return int(point[0]), int(point[1])


# -- what the page says about a vehicle ----------------------------------------------------------

def close_to(speed: float, limit: float | None) -> bool:
    return limit is not None and abs(speed - limit) <= MARGIN * limit


def doubt(vehicle: VehicleSpeed, readings: np.ndarray, seconds: float, window: float,
          limit: float | None) -> str:
    """Why a person should look at a vehicle, from the measurement itself (``readings``: its
    smoothed speeds along the way)."""
    reasons = []
    if seconds < SHORT_WINDOWS * window:
        reasons.append(f"measured for only {seconds:.1f} s")
    low, high = float(readings.min()), float(readings.max())
    if high - low > UNSTEADY * vehicle.mean_kmh:
        reasons.append(f"reads from {low:.0f} to {high:.0f} km/h along the way: look whether "
                       "something covered its wheels")
    if close_to(vehicle.mean_kmh, limit):
        reasons.append(f"too close to the threshold of {limit:g} km/h to say on which side it is")
    return "; ".join(reasons)


def facts(vehicle: VehicleSpeed, readings: np.ndarray, seconds: float,
          limit: float | None) -> dict[str, str]:
    found = {
        "Median": f"{vehicle.median_kmh:.1f} km/h",
        "Along the way": f"{readings.min():.1f} to {readings.max():.1f} km/h",
        "Measured over": f"{vehicle.distance_m:.1f} m in {seconds:.1f} s",
    }
    if vehicle.over_limit:
        found[f"Above {limit:g} km/h"] = f"by {vehicle.mean_kmh - limit:.1f} km/h"
    return found


def kinds(found: Sequence[str], classes: Sequence[str], directions: Sequence[str]) -> list[str]:
    """What a vehicle can be: every class of the config in each direction, and what was found."""
    return list(dict.fromkeys([*(f"{name} {way}" for name in classes for way in directions),
                               *found]))


def dots(points: Sequence[tuple[float, float]]) -> list[tuple[float, float | None]]:
    """A break after every vehicle: a line from one to the next would read as one vehicle that
    changes its speed."""
    return [point for t, speed in sorted(points) for point in ((t, speed), (t, None))]


def write_page(out: Path, page: LogbookPage, estimator: SpeedEstimator, views: Mapping[int, View],
               video: Path, frames: int, class_names: Mapping[int, str], classes: Sequence[str],
               directions: Sequence[str]) -> Path:
    """``video``: the annotated one. ``classes``: what the config looks for (empty: any)."""
    fps, limit = estimator.fps, estimator.limit_kmh
    clips = [Clip("Speeds", video, frames / fps)] if video.is_file() else []
    entries, points = [], {way: [] for way in directions}
    for vehicle in estimator.vehicles(final=True):
        kept, readings, positions = estimator.course(vehicle.tracker_id)
        start, end = vehicle.first_frame / fps, vehicle.last_frame / fps
        way = directions[vehicle.direction]
        name = class_names.get(vehicle.class_id, str(vehicle.class_id))
        at, pictures = (start + end) / 2, []
        if (view := views.get(vehicle.tracker_id)) is not None:
            at = min(max(view.index / fps, start), end)
            frame = view.frame()
            pictures = [("The vehicle", photo(close_up(frame, view.box))),
                        ("Its way, a dot each half second",
                         photo(draw_way(frame, estimator.plane, kept, positions, fps), 960))]
        points[way].append((at, vehicle.mean_kmh))
        entries.append(Entry(
            f"v{vehicle.tracker_id}", f"Vehicle #{vehicle.tracker_id}", start, end, at=at,
            value=vehicle.mean_kmh, result=f"{name} {way}",
            doubt=doubt(vehicle, readings, end - start, estimator.window, limit),
            facts=facts(vehicle, readings, end - start, limit), pictures=pictures,
            clip=0 if clips else None))

    found = Counter(entry.result for entry in entries)
    names = kinds(list(found), classes, directions)
    means = sorted((kind for kind, _ in found.most_common(MEANS)), key=names.index)
    totals = [Total("Vehicles measured"),
              *(Total(f"{kind[:1].upper()}{kind[1:]}, mean", "mean", kind) for kind in means),
              Total("Fastest", "max")]
    if limit is not None:
        totals.append(Total(f"Above {limit:g} km/h", "above", limit=limit))
    curves = [Curve(way, "km/h", dots(points[way]), chart="Speed of each vehicle",
                    marks=[] if limit is None or number else [(limit, f"Threshold {limit:g}")])
              for number, way in enumerate(way for way in directions if points[way])]
    page = page.model_copy(update={"note": f"{CAVEAT} {page.note}".strip()})
    return write_logbook(
        out, page, frames / fps, entries, clips=clips, curves=curves, totals=totals,
        value=Value("Mean speed", "km/h"), results=[Result(name) for name in names],
        result_label="Kind", noun=("vehicle", "vehicles"))
