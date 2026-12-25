"""The survey sheet of a hovering or passing drone (``core/survey.py``): any frame of the video as
the picture, its vehicles, ships or planes with size and heading, the two counts (in this picture,
in the whole clip), and the objects a person should look at.

The objects, their class, size and heading are those of :class:`logic.SurveyTally`; nothing is
counted here. What this module adds is why one of them is doubtful, from what the model and the
tracker themselves reported: a low confidence, a class that changed from frame to frame, a track
that was barely long enough to count, or not long enough.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import supervision as sv
from logic import CORNERS, SurveyTally, TrackRecord

from core.recording import PageClip
from core.survey import (
    Found,
    Measure,
    Sighting,
    Sightings,
    SurveyPage,
    class_share,
    confidence,
    write_survey,
)
from core.video import VideoInfo

SURE = 0.5
"""An object found with a middle confidence under this is put before a person: the sign that the
sample counts as a car has 0.38, most cars 0.6 to 0.8 (README)."""
SAME_CLASS = 0.8
"""So is one that the model called something else in more than a fifth of its frames."""
BRIEF = 1.5
"""And one seen for less than this many times the frames that count."""
STILL = 0.3
"""An object that ends up within this many of its own lengths of where it began did not move. On
the sample what stands stays under 0.2 and the slightest movement is 0.47 (a car that drives in
just before the end)."""
STATES = ("standing", "moving")
MEASURES = (
    Measure("length", "Length", "length", chart=True),
    Measure("width", "Width", "length"),
    Measure("heading", "Heading", "angle", chart=True),
    Measure("moved", "Moved", "length"),
)
VEHICLES = {"small vehicle", "large vehicle"}


class SurveyRecorder:
    """Collects what the sheet needs while the video runs."""

    def __init__(self, page: SurveyPage, info: VideoInfo) -> None:
        self.page = page
        self.info = info
        self.sightings = Sightings(info.resolution_wh, CORNERS)
        self.clip = PageClip(info, page.width, page.fps, page.crf)
        self.frames = 0

    def add(self, frame: np.ndarray, index: int, tracked: sv.Detections,
            detections: sv.Detections) -> None:
        self.frames = index + 1
        self.sightings.add(frame, index, tracked, detections)
        self.clip.add(frame, index)

    def write(self, out: Path, tally: SurveyTally, class_names: Mapping[int, str],
              metres_per_pixel: float | None, bins: int) -> dict[str, Path]:
        found = objects(tally, self.sightings, class_names, self.info.fps)
        vehicles = set(class_names.values()) <= VEHICLES
        lengths = [item.numbers["length"] for item in found if item.counted]
        return write_survey(
            out, self.page, self.clip, found, classes=order(tally, class_names), states=STATES,
            measures=MEASURES, noun=("vehicle", "vehicles") if vehicles else ("object", "objects"),
            frame_wh=self.info.resolution_wh, frames=self.frames, start=fullest(self.sightings),
            start_label="Fullest picture", scale=metres_per_pixel, bins=bins,
            unit=("car lengths", float(np.median(lengths))) if vehicles and lengths else None)


def order(tally: SurveyTally, class_names: Mapping[int, str]) -> list[str]:
    """The class names, the most frequent first."""
    return [class_names[key] for key in sorted(class_names, key=lambda key: -tally.unique[key])]


def fullest(sightings: Sightings) -> int:
    """The frame with the most objects; of several, the one where the model was surest."""
    count: dict[int, list[float]] = {}
    for seen in (seen for track in sightings.tracks.values() for seen in track):
        count.setdefault(seen.frame, []).append(seen.confidence)
    return max(count, key=lambda frame: (len(count[frame]), float(np.mean(count[frame]))),
               default=0)


def doubts(record: TrackRecord, seen: list[Sighting], least: int, name: str, fps: float) -> str:
    """Why a person should look at an object; empty when nothing speaks against it."""
    sure, same = confidence(seen), class_share(seen, record.class_id)
    reasons = []
    if record.frames < least:
        return f"Seen for only {record.frames / fps:.1f} s, so it is not counted"
    if record.frames < BRIEF * least:
        reasons.append(f"seen for only {record.frames / fps:.1f} s")
    if sure < SURE:
        reasons.append(f"the model was only {sure:.0%} sure")
    if same < SAME_CLASS:
        reasons.append(f"called {name} in only {same:.0%} of its frames")
    text = "; ".join(reasons)
    return text[:1].upper() + text[1:]


def objects(tally: SurveyTally, sightings: Sightings, class_names: Mapping[int, str], fps: float
            ) -> list[Found]:
    """One record per track, in the order of their ids. Those with too few frames to count are
    there as well, marked as not counted."""
    found = []
    for track, record in sorted(tally.tracks.items()):
        seen = sightings.of([track])
        name = class_names.get(record.class_id, str(record.class_id))
        at, photo = sightings.best([track])
        facts = {}
        if sum(s.cut for s in seen) > 0.5 * len(seen):
            facts["At the edge"] = "cut off, may be longer"
        found.append(Found(
            id=str(track), label=name, frames=sightings.frames([track]),
            boxes=sightings.boxes([track]), at=at, photo=photo, facts=facts,
            state=STATES[record.travelled >= STILL * record.length],
            numbers={"length": record.length, "width": record.width, "heading": record.heading,
                     "moved": record.travelled},
            sure=confidence(seen), doubt=doubts(record, seen, tally.min_frames, name, fps),
            counted=record.frames >= tally.min_frames))
    return found
