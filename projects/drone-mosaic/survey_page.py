"""The street sheet of a flight (``core/survey.py``): the stitched map with every vehicle on it,
the way of the camera with the quality of each join, and the video playing in its place on the map.

The vehicles are those of :func:`logic.build_map_objects`; nothing is counted here. Two things are
added for the person who checks them. Why a vehicle is doubtful, from the program's own signals: a
low confidence, a class that changed from frame to frame, a car that was almost never fully in
view. And the places where the model found something several times but never surely enough for the
tracker to follow it: dark cars in the shade, mostly. They are drawn as "found, not counted" and
count only once a person has said yes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import supervision as sv
from backend import CORNERS, order_corners
from logic import MIN_WHOLE, Keyframe, MapObject, similarity_params, transform_points

from core.recording import PageClip
from core.survey import (
    Found,
    Measure,
    Route,
    Sighting,
    Sightings,
    SurveyPage,
    class_share,
    confidence,
    write_survey,
)
from core.video import VideoInfo

SURE = 0.5
"""A vehicle found with a middle confidence under this is put before a person."""
SAME_CLASS = 0.8
"""So is one that the model called something else in more than a fifth of its frames."""
LEAST = 3
"""A place where the model found something in at least this many frames, without the tracker
following it, is shown as "found, not counted"."""
STATES = ("parked", "moving")
MEASURES = (
    Measure("length", "Length", "length", chart=True),
    Measure("width", "Width", "length"),
    Measure("heading", "Heading", "angle", chart=True),
    Measure("travelled", "Place varies by", "length"),
)


class SurveyRecorder:
    """Collects what the sheet needs while the video runs. ``info`` is that of the frames the
    pipeline works on, after a crop."""

    def __init__(self, page: SurveyPage, info: VideoInfo, frame_wh: tuple[int, int]) -> None:
        self.page = page
        self.info = replace(info, width=frame_wh[0], height=frame_wh[1])
        self.sightings = Sightings(frame_wh, CORNERS)
        self.clip = PageClip(self.info, page.width, page.fps, page.crf)
        self.frames = 0

    def add(self, frame: np.ndarray, index: int, tracked: sv.Detections,
            detections: sv.Detections | None) -> None:
        self.frames = index + 1
        self.sightings.add(frame, index, tracked, detections)
        self.clip.add(frame, index)

    def write(self, out: Path, picture: np.ndarray, places: np.ndarray,
              keyframes: Sequence[Keyframe], objects: Sequence[MapObject], length: float,
              to_picture, class_names: Mapping[int, str], min_inliers: int, merge: float
              ) -> dict[str, Path]:
        """``places``: from pixels of every frame to pixels of ``picture``; ``to_picture``: from
        map coordinates. ``length``: of a middle vehicle, in pixels of the picture; ``merge``: how
        close two sightings of one vehicle lie, in such lengths."""
        found = [vehicle(obj, self.sightings, places, to_picture, class_names) for obj in objects]
        used = {track for obj in objects for track in obj.track_ids}
        found += possible(self.sightings, used, places, found, merge * length, class_names)
        count = {name: sum(item.label == name for item in found) for name in class_names.values()}
        return write_survey(
            out, self.page, self.clip, found, classes=sorted(count, key=lambda n: -count[n]),
            states=STATES, measures=MEASURES, noun=("vehicle", "vehicles"),
            frame_wh=(self.info.width, self.info.height), frames=self.frames, picture=picture,
            places=places, route=route(keyframes, places, self.sightings.frame_wh, min_inliers),
            unit=("car lengths", length) if length > 0 else None)


def route(keyframes: Sequence[Keyframe], places: np.ndarray, frame_wh: tuple[int, int],
          min_inliers: int) -> Route:
    """The way of the camera, with how many points each keyframe shares with the one before."""
    middle = np.array([frame_wh[0] / 2, frame_wh[1] / 2, 1.0])
    return Route(
        frames=[key.frame for key in keyframes],
        points=np.array([places[key.frame] @ middle for key in keyframes]).reshape(-1, 2),
        values=[key.inliers if k else None for k, key in enumerate(keyframes)],
        limit=min_inliers, weak=[key.fallback for key in keyframes],
        facts=[{"Drawn at": f"{similarity_params(key.transform)[0]:.1%} of the first frame's size"}
               for key in keyframes])


def on_picture(seen: Sequence[Sighting], places: np.ndarray) -> np.ndarray:
    """The boxes ``(n, 4, 2)`` of sightings, on the picture."""
    return np.array([transform_points(np.vstack([places[s.frame], [0, 0, 1]]), s.corners)
                     for s in seen]).reshape(-1, 4, 2)


def middle_box(boxes: np.ndarray) -> tuple[float, float, float]:
    """Middle length and width of boxes, and the mean axis of their long sides (degrees modulo
    180, counter-clockwise on screen)."""
    boxes = order_corners(boxes)
    sides = np.roll(boxes, -1, axis=1) - boxes
    size = np.linalg.norm(sides, axis=2)
    along = (size[:, 0] + size[:, 2] >= size[:, 1] + size[:, 3]).astype(int)  # 1: side 0 is long
    rows = np.arange(len(boxes))
    long, short = sides[rows, 1 - along], size[rows, along]
    angle = 2 * np.arctan2(-long[:, 1], long[:, 0])
    heading = math.degrees(math.atan2(np.sin(angle).mean(), np.cos(angle).mean())) / 2 % 180
    return float(np.median(size[rows, 1 - along])), float(np.median(short)), heading


def rectangle(centre: np.ndarray, length: float, width: float, heading: float) -> np.ndarray:
    turn = math.radians(heading)
    along = np.array([math.cos(turn), -math.sin(turn)]) * length / 2
    across = np.array([math.sin(turn), math.cos(turn)]) * width / 2
    return np.array([centre + along + across, centre - along + across, centre - along - across,
                     centre + along - across])


def doubts(seen: Sequence[Sighting], label: int, name: str) -> str:
    """Why a person should look at a vehicle; empty when nothing speaks against it."""
    sure, same = confidence(seen), class_share(seen, label)
    reasons = []
    if sum(not s.cut for s in seen) < MIN_WHOLE:
        reasons.append("almost never fully in view, so its place and size are rough")
    if sure < SURE:
        reasons.append(f"the model was only {sure:.0%} sure")
    if same < SAME_CLASS:
        reasons.append(f"called {name} in only {same:.0%} of its frames")
    text = "; ".join(reasons)
    return text[:1].upper() + text[1:]


def vehicle(obj: MapObject, sightings: Sightings, places: np.ndarray, to_picture,
            class_names: Mapping[int, str]) -> Found:
    """A vehicle of the map: placed where the program puts it, with the middle size and heading of
    the sightings that place it."""
    seen = sightings.of(obj.track_ids)
    whole = [s for s in seen if not s.cut]
    length, width, heading = middle_box(
        on_picture(whole if len(whole) >= MIN_WHOLE else seen, places))
    centre = to_picture([[obj.x, obj.y]])[0]
    name = class_names.get(obj.class_id, str(obj.class_id))
    at, photo = sightings.best(obj.track_ids)
    moving = obj.kind == "moving"
    scale = float(np.linalg.norm(np.subtract(*to_picture([[1, 0], [0, 0]]))))
    return Found(
        id=f"{'M' if moving else 'P'}{obj.id}", label=name, state=STATES[moving],
        frames=sightings.frames(obj.track_ids), boxes=sightings.boxes(obj.track_ids), at=at,
        photo=photo, outline=rectangle(centre, length, width, heading),
        trail=to_picture(obj.path) if moving and len(obj.path) > 1 else None,
        numbers={"length": length, "width": width, "heading": heading,
                 "travelled": obj.travelled * scale},
        sure=confidence(seen), doubt=doubts(seen, obj.class_id, name),
        facts={"Followed": f"in {len(obj.track_ids)} pieces, joined by place"}
        if len(obj.track_ids) > 1 else {})


def possible(sightings: Sightings, used: set[int], places: np.ndarray, found: Sequence[Found],
             reach: float, class_names: Mapping[int, str]) -> list[Found]:
    """Places where the model found something in at least :data:`LEAST` frames that is not on the
    map, the most often seen first. ``used``: the tracks that are; a track too short to be put on
    the map is among the rest."""
    loose = sightings.loose + [(seen, sightings.best([track])[1]) for track, rows
                               in sightings.tracks.items() if track not in used for seen in rows]
    if not loose or reach <= 0:
        return []
    boxes = on_picture([seen for seen, _ in loose], places)
    centres = boxes.mean(axis=1)
    known = np.concatenate([np.zeros((0, 2)), *(
        np.vstack([item.outline.mean(axis=0)[None], np.zeros((0, 2)) if item.trail is None
                   else item.trail]) for item in found)])
    free = np.ones(len(loose), dtype=bool)
    if len(known):
        free &= np.linalg.norm(centres[:, None] - known[None], axis=2).min(axis=1) > reach
    groups = []
    for best in sorted(np.flatnonzero(free), key=lambda n: -loose[n][0].confidence):
        if free[best]:
            near = free & (np.linalg.norm(centres - centres[best], axis=1) <= reach)
            free &= ~near
            groups.append((best, np.flatnonzero(near)))
    groups = [(best, near) for best, near in groups
              if len({loose[n][0].frame for n in near}) >= LEAST]
    items = []
    for number, (best, near) in enumerate(sorted(groups, key=lambda g: -len(g[1])), 1):
        rising = sorted(near, key=lambda n: loose[n][0].confidence)
        by_frame = {loose[n][0].frame: n for n in rising}  # of two in one frame, the surer
        rows = [by_frame[frame] for frame in sorted(by_frame)]
        seen = [loose[n][0] for n in rows]
        length, width, heading = middle_box(boxes[rows])
        centre = np.median(centres[rows], axis=0)
        votes: dict[int, float] = {}
        for s in seen:
            votes[s.label] = votes.get(s.label, 0.0) + s.confidence
        label = max(votes, key=votes.get)
        items.append(Found(
            id=f"?{number}", label=class_names.get(label, str(label)), state=STATES[0],
            frames=np.array([s.frame for s in seen]), boxes=np.array([s.corners for s in seen]),
            at=loose[best][0].frame, photo=loose[best][1], counted=False,
            outline=rectangle(centre, length, width, heading),
            numbers={"length": length, "width": width, "heading": heading,
                     "travelled": float(np.linalg.norm(centres[rows] - centre, axis=1).max())},
            sure=confidence(seen),
            doubt=f"Found in {len(seen)} frames, but never surely enough to count"))
    return items
