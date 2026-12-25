"""The vehicle search page: every counted vehicle with its picture, its colour, direction, class
and the seconds it is in view, in the shared search page (``core/finder.py``).

While the video runs, :class:`Sightings` keeps the boxes of every track and a small picture of
its best view; :func:`write_page` puts those of the counted vehicles into the page.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import supervision as sv

from core.finder import Clip, Facet, FinderPage, Item, crop_thumb, write_finder

BOXES_PER_SECOND = 12


class Sightings:
    """Where every track was, and a picture of the frame its colour sample comes from."""

    def __init__(self, fps: float, width: int, height: int) -> None:
        self.fps = fps
        self.size = np.array([width, height, width, height], dtype=float)
        self.every = max(1, round(fps / BOXES_PER_SECOND))
        self.boxes: dict[int, list[tuple[float, ...]]] = {}
        self.span: dict[int, list[int]] = {}
        self.pictures: dict[int, tuple[int, bytes]] = {}

    def add(self, index: int, frame: np.ndarray, tracked: sv.Detections,
            best_frame: Mapping[int, int]) -> None:
        """``best_frame``: the frame number of each track's best view so far."""
        if len(tracked) == 0:
            return
        for box, track in zip(tracked.xyxy, tracked.tracker_id.tolist(), strict=True):
            self.span.setdefault(track, [index, index])[1] = index
            if index % self.every == 0:
                place = np.clip(box / self.size, 0, 1)
                self.boxes.setdefault(track, []).append((index / self.fps, *place.tolist()))
            if best_frame.get(track) == index:
                self.pictures[track] = (index, crop_thumb(frame, box))

    def item(self, row: Mapping, tracks: Sequence[int], best: int | None, swatch: str,
             label: str) -> Item:
        """The entry of one counted vehicle (``row`` of the vehicle table)."""
        spans = [self.span[track] for track in tracks if track in self.span]
        pictures = [self.pictures[track] for track in tracks if track in self.pictures]
        frame, thumb = next((p for p in pictures if p[0] == best),
                            pictures[0] if pictures else (round(row["time_s"] * self.fps), b""))
        return Item(
            clip=0, id=str(row["id"]), label=label,
            start=min((first for first, _ in spans), default=frame) / self.fps,
            end=(max((last for _, last in spans), default=frame) + 1) / self.fps,
            at=frame / self.fps, thumb=thumb, swatch=swatch,
            boxes=sorted(box for track in tracks for box in self.boxes.get(track, [])),
            facets={"colour": row["colour"], "direction": row["direction"],
                    "class": row["class"]},
            details={"Counted at": f"{row['time_s']:.1f} s", "Number": f"#{row['id']}",
                     "Colour certainty": f"{row['colour_confidence']:.0%}"},
            score=float(row["colour_confidence"]))


def write_page(out: Path, page: FinderPage, video: Path | None, title: str, seconds: float,
               items: Sequence[Item], swatches: Mapping[str, tuple[int, int, int]]) -> Path:
    """``swatches``: colour name -> BGR, in the order of the buttons."""
    colours = {name: f"#{r:02x}{g:02x}{b:02x}" for name, (b, g, r) in swatches.items()}
    facets = [Facet("colour", "Colour", colours, fixable=True), Facet("class", "Vehicle"),
              Facet("direction", "Direction")]
    return write_finder(out, page, [Clip(title, video, seconds)], items, facets,
                        noun=("vehicle", "vehicles"))
