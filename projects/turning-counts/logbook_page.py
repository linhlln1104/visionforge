"""The junction log: one record per vehicle with its picture, its way through the junction, its clip
and its movement ("far to left"), in the shared logbook (``core/logbook.py``).

The movements are those of ``core.turning`` and of ``<stem>_vehicles.csv``; nothing is counted here.
Two kinds of vehicle wait for a person: one that was lost before both of its arms were seen, so it
has no movement yet, and one whose movement rests on a guess, because two tracks were joined over a
gap. The counts per movement follow every answer.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from logic import (
    IN_PROGRESS,
    INSIDE_ONLY,
    NEVER_ENTERED,
    NEVER_LEFT,
    Movement,
    TurningCounter,
    Vehicle,
)

from core.annotate import BLACK, draw_polygons, draw_tag
from core.finder import Clip
from core.logbook import (
    Curve,
    Entry,
    LogbookPage,
    Result,
    Total,
    photo,
    write_logbook,
)

UNFINISHED = {NEVER_LEFT: "exit unseen", NEVER_ENTERED: "entry unseen",
              INSIDE_ONLY: "no arm seen", IN_PROGRESS: "still inside"}
"""What the page calls a vehicle without a movement. All but the last wait for an answer: a vehicle
that is still in the junction when the recording stops has no movement to find."""
TOP = 5
"""Movements with their own number at the top; the table has them all."""
WAY, GUESS = (249, 142, 165), (141, 96, 248)


# -- pictures kept while the video runs ----------------------------------------------------------

@dataclass
class View:
    """One vehicle on one frame."""

    index: int
    box: tuple[float, ...]
    image: np.ndarray | bytes
    """The frame itself while its vehicle is in the picture, then a JPEG."""
    worth: float = 0.0
    """The size of the vehicle; one cut by the edge of the picture counts for less."""

    def frame(self) -> np.ndarray:
        if isinstance(self.image, bytes):
            return cv2.imdecode(np.frombuffer(self.image, np.uint8), cv2.IMREAD_COLOR)
        return self.image

    def packed(self) -> View:
        if isinstance(self.image, bytes):
            return self
        return View(self.index, self.box, photo(self.image, self.image.shape[1], 90), self.worth)


@dataclass
class Join:
    """Two tracks taken for one vehicle: the last sight before the gap, the first after it."""

    before: View
    after: View

    @property
    def gap(self) -> int:
        return self.after.index - self.before.index


class Views:
    """The best picture of every vehicle and both sides of every join. ``patience``: a track not
    seen for this many frames is gone, so memory holds full frames only of those in the picture."""

    def __init__(self, patience: int) -> None:
        self.patience = patience
        self.best: dict[int, View] = {}
        self.joins: dict[int, list[Join]] = {}
        self._last: dict[int, tuple[int, View]] = {}
        """Track -> its vehicle and its latest view."""

    def add(self, index: int, frame: np.ndarray, vehicles: Sequence[Vehicle],
            tracker_ids: Sequence[int], boxes: np.ndarray) -> None:
        height, width = frame.shape[:2]
        for vehicle, tracker_id, box in zip(vehicles, tracker_ids, boxes, strict=True):
            x0, y0, x1, y1 = box = tuple(float(v) for v in box)
            cut = min(x0, y0) <= 2 or x1 >= width - 3 or y1 >= height - 3
            view = View(index, box, frame, (x1 - x0) * (y1 - y0) * (0.2 if cut else 1.0))
            number, ids = vehicle.vehicle_id, vehicle.tracker_ids
            if tracker_id not in self._last and tracker_id in ids[1:]:
                before = self._last.get(ids[ids.index(tracker_id) - 1])
                if before is not None:
                    self.joins.setdefault(number, []).append(Join(before[1].packed(),
                                                                  view.packed()))
            self._last[tracker_id] = (number, view)
            if number not in self.best or view.worth > self.best[number].worth:
                self.best[number] = view
        for tracker_id, (number, view) in list(self._last.items()):
            if index - view.index > self.patience:
                del self._last[tracker_id]
                self.best[number] = self.best[number].packed()


# -- the pictures of a record --------------------------------------------------------------------

def _pixel(point: Sequence[float]) -> tuple[int, int]:
    return round(float(point[0])), round(float(point[1]))


def close_up(frame: np.ndarray, box: Sequence[float], ratio: float = 1.6, zoom: float = 1.3
             ) -> np.ndarray:
    """The vehicle and, with a small ``zoom``, little else: others are next to it."""
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = box
    h = min(height, width / ratio, max(zoom * (y1 - y0), zoom * (x1 - x0) / ratio, 0.15 * height))
    w = h * ratio
    left = float(np.clip((x0 + x1 - w) / 2, 0, width - w))
    top = float(np.clip((y0 + y1 - h) / 2, 0, height - h))
    return frame[int(top):round(top + h), int(left):round(left + w)]


def draw_way(frame: np.ndarray, vehicle: Vehicle, movement: Movement, counter: TurningCounter,
             joins: Sequence[Join]) -> np.ndarray:
    """The way of a vehicle on the frame, from the ring to the arrow, with the arms it used. Where
    two tracks were joined the way is a dotted guess."""
    gates = counter.gates
    ends = {movement.origin: "in: ", movement.destination: "out: "}
    if movement.u_turn:
        ends = {movement.origin: "in and out: "}
    used = [gate for gate in ends if gate is not None]
    scene = draw_polygons(frame.copy(), [np.rint(gates.polygons[g]).astype(np.int32)
                                         for g in used], colors=[WAY] * len(used),
                          fill_opacity=0.18)
    size = max(2, round(min(scene.shape[:2]) / 240))
    spots = [(s.x, s.y) for s in vehicle.samples]
    guessed = {join.after.index for join in joins}
    for thick, colour, guess in ((size + 3, BLACK, BLACK), (size, WAY, GUESS)):
        for k in range(1, len(spots)):
            a, b = np.array(spots[k - 1]), np.array(spots[k])
            if vehicle.samples[k].frame not in guessed:
                cv2.line(scene, _pixel(a), _pixel(b), colour, thick, cv2.LINE_AA)
                continue
            dot = size if thick == size else size + 1
            count = max(2, round(float(np.hypot(*(b - a))) / (4 * size)))
            for part in range(1, count):
                cv2.circle(scene, _pixel(a + (b - a) * part / count), dot, guess, -1,
                           cv2.LINE_AA)
        back = next((s for s in reversed(spots) if np.hypot(s[0] - spots[-1][0],
                                                            s[1] - spots[-1][1]) > 6 * size), None)
        if back is not None:
            length = float(np.hypot(spots[-1][0] - back[0], spots[-1][1] - back[1]))
            cv2.arrowedLine(scene, _pixel(back), _pixel(spots[-1]), colour, thick, cv2.LINE_AA,
                            tipLength=min(1.0, 7 * size / length))
        cv2.circle(scene, _pixel(spots[0]), 2 * size, colour, thick, cv2.LINE_AA)
    for gate in used:  # above the arm: a short way may lie inside it
        polygon = gates.polygons[gate]
        draw_tag(scene, ends[gate] + gates.names[gate],
                 _pixel((polygon[:, 0].mean(), polygon[:, 1].min() - 6 * size)), color=WAY)
    return scene


def both_sides(join: Join, height: int = 420) -> np.ndarray:
    """The vehicle before and after the gap, side by side and marked."""
    halves = []
    for view in (join.before, join.after):
        frame = view.frame().copy()
        size = max(1, round(min(frame.shape[:2]) / 360))
        cv2.rectangle(frame, _pixel(view.box[:2]), _pixel(view.box[2:]), GUESS, size, cv2.LINE_AA)
        half = close_up(frame, view.box, ratio=0.9, zoom=1.8)
        halves.append(cv2.resize(half, (round(0.9 * height), height),
                                 interpolation=cv2.INTER_CUBIC))
    return np.hstack([halves[0], np.zeros((height, 6, 3), np.uint8), halves[1]])


# -- what the page says about a vehicle ----------------------------------------------------------

def movement_name(origin: str, destination: str) -> str:
    return f"{origin} to {destination}" + (" (U-turn)" if origin == destination else "")


def result_of(movement: Movement, names: Sequence[str]) -> str:
    if movement.complete:
        return movement_name(names[movement.origin], names[movement.destination])
    return UNFINISHED[movement.status]


def doubt(movement: Movement, names: Sequence[str], joins: Sequence[Join], fps: float) -> str:
    """Why a person should look at a vehicle: an arm that was not seen, or a join."""
    if movement.status == NEVER_LEFT:
        return (f"came in from {names[movement.origin]}, then lost: where did it go, or is it a "
                "piece of another vehicle?")
    if movement.status == NEVER_ENTERED:
        return f"left to {names[movement.destination]}, but nobody saw it come in: from where?"
    if movement.status == INSIDE_ONLY:
        return "only seen between the arms: where did it come from, and where did it go?"
    if joins:
        gap = max(join.gap for join in joins) / fps
        return (f"{len(joins) + 1} tracks joined over a gap of {gap:.1f} s: "
                "is it the same vehicle?")
    return ""


def span(vehicle: Vehicle, movement: Movement) -> tuple[int, int]:
    """The frames of the record: inside the junction as far as that is known."""
    first = vehicle.first_frame if movement.entry_frame is None else movement.entry_frame
    last = vehicle.last_frame if movement.exit_frame is None else movement.exit_frame
    return (first, last) if last > first else (vehicle.first_frame, vehicle.last_frame)


def inside(results: Sequence[tuple[Vehicle, Movement]], length: int, fps: float
           ) -> list[tuple[float, int]]:
    """How many vehicles were between their two arms at once, as steps. One without an exit counts
    until it was last seen."""
    changes: Counter[int] = Counter()
    for vehicle, movement in results:
        if movement.entry_frame is not None:
            changes[movement.entry_frame] += 1
            changes[movement.exit_frame if movement.complete else vehicle.last_frame + 1] -= 1
    steps, now = [(0.0, 0)], 0
    for frame in sorted(changes):
        if changes[frame] and frame < length:
            steps += [(frame / fps, now), (frame / fps, now + changes[frame])]
            now += changes[frame]
    return [*steps, (length / fps, now)]


def write_page(out: Path, page: LogbookPage, counter: TurningCounter,
               results: Sequence[tuple[Vehicle, Movement]], views: Views, video: Path,
               frames: int, class_names: Mapping[int, str]) -> Path:
    """``results``: the reported vehicles; ``video``: the annotated one."""
    fps, names = counter.fps, counter.gates.names
    clips = [Clip("Junction", video, frames / fps)] if video.is_file() else []
    entries = []
    for vehicle, movement in results:
        joins = views.joins.get(vehicle.vehicle_id, [])
        first, last = span(vehicle, movement)
        facts = {"Class": class_names.get(vehicle.class_id, str(vehicle.class_id)),
                 "In the picture": f"{vehicle.first_frame / fps:.1f} to "
                                   f"{vehicle.last_frame / fps:.1f} s"}
        pictures, at = [], (first + last) / 2
        if (best := views.best.get(vehicle.vehicle_id)) is not None:
            frame, at = best.frame(), min(max(best.index, first), last)
            pictures = [("The vehicle", photo(close_up(frame, best.box))),
                        ("Its way", photo(draw_way(frame, vehicle, movement, counter, joins),
                                          960))]
        if joins:
            facts["Tracks joined"] = ", ".join(f"#{number}" for number in vehicle.tracker_ids)
            join = max(joins, key=lambda join: join.gap)
            pictures.append(("Before and after the gap", photo(both_sides(join), 960)))
        entries.append(Entry(
            f"v{vehicle.vehicle_id}", f"Vehicle #{vehicle.vehicle_id}", first / fps, last / fps,
            at=at / fps, result=result_of(movement, names),
            doubt=doubt(movement, names, joins, fps), facts=facts, pictures=pictures,
            clip=0 if clips else None))

    movements = [movement_name(a, b) for a in names for b in names]
    found = Counter(entry.result for entry in entries if entry.result in movements)
    return write_logbook(
        out, page, frames / fps, entries, clips=clips,
        curves=[Curve("Vehicles in the junction at once", "", inside(results, frames, fps),
                      digits=0)],
        totals=[Total("Movements"),
                *(Total(name[:1].upper() + name[1:], result=name)
                  for name, _ in found.most_common(TOP)),
                Total("In the junction, mean", "mean_time")],
        results=[*(Result(name) for name in movements),
                 *(Result(name, open=status != IN_PROGRESS, counts=False)
                   for status, name in UNFINISHED.items())],
        result_label="Movement", lanes="result", noun=("vehicle", "vehicles"), addable=True)
