"""From "which bays are taken in this picture" to "which vehicle stood where, from when to when".

A camera that takes a picture every few minutes never shows a vehicle on the move, so there is
nothing to track. Two questions remain for each bay, and both are answered by comparing pictures
of the bay itself:

* the model sees no vehicle, but did a moment ago: is the bay empty, or was the vehicle missed?
* the bay is taken in two pictures in a row: is it still the same vehicle?

:class:`BayPictures` compares edge directions instead of brightness, so a cloud or a moving
shadow changes little and another vehicle changes a lot. :func:`find_stays` turns the answers
into one :class:`Stay` per vehicle and bay. No model in this file.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from pydantic import Field

from core.config import StrictModel


class StayRules(StrictModel):
    """When two pictures of a bay show the same vehicle (likeness from -1 to 1)."""

    same_vehicle: float = Field(0.45, ge=-1, le=1)
    """Taken in two pictures in a row: the same vehicle from this likeness on."""
    still_there: float = Field(0.55, ge=-1, le=1)
    """No vehicle found, but the bay looks like the last picture with one: it was missed."""
    bridge_pictures: int = Field(24, ge=0)
    """How many pictures back that last one may be."""
    shift_px: int = Field(2, ge=0, le=10)
    """How far the picture may have moved between two shots."""
    join_moving: bool = True
    """A vehicle seen in one picture only, directly before or after a longer stay, is taken for
    that vehicle on its way in or out: it stands elsewhere in the bay, so it looks different."""
    unsure: float = Field(0.15, ge=0, le=1)
    """A decision this close to ``same_vehicle`` is one for a person to check."""


@dataclass(frozen=True)
class Stay:
    """One vehicle in one bay: the first and the last picture that show it."""

    bay: int
    first: int
    last: int
    after: float | None = None
    """How much it looks like the vehicle that stood there one picture earlier, if one did."""
    weakest: float = 1.0
    """The least likeness between two pictures of it..."""
    weakest_at: int | None = None
    """...and the later of the two."""

    def doubt(self, rules: StayRules) -> str:
        """Why a person should look at this stay; empty when nothing is odd."""
        if self.after is not None and self.after >= rules.same_vehicle - rules.unsure:
            return "same as before"  # perhaps not a new vehicle
        if self.weakest < rules.same_vehicle + rules.unsure:
            return "two vehicles"  # perhaps two vehicles that look alike
        if self.first == self.last:
            return "one picture"  # perhaps only driving past
        return ""


class BayPictures:
    """Every bay in every picture, small and grey, to compare a bay with itself over time."""

    def __init__(self, outlines: Sequence[np.ndarray], shift_px: int = 2) -> None:
        self.shift = shift_px
        self.margin = shift_px + 4
        """Room for the shift and for the filters below."""
        self.boxes: list[tuple[int, int, int, int]] = []
        self.masks: list[np.ndarray] = []
        self.crops: list[list[np.ndarray]] = [[] for _ in outlines]
        for outline in outlines:
            points = np.asarray(outline, dtype=float).reshape(-1, 2)
            x0, y0 = np.floor(points.min(axis=0)).astype(int)
            x1, y1 = np.ceil(points.max(axis=0)).astype(int) + 1
            mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(mask, [np.rint(points - [x0, y0]).astype(np.int32)], 1)
            self.boxes.append((int(x0), int(y0), int(x1), int(y1)))
            self.masks.append(np.dstack([mask, mask]).astype(np.float32))
        self._edges: dict[tuple[int, int], np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.crops[0]) if self.crops else 0

    def add(self, frame: np.ndarray) -> None:
        """Keep every bay of the next picture."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        m = self.margin
        padded = cv2.copyMakeBorder(gray, m, m, m, m, cv2.BORDER_REPLICATE)
        height, width = gray.shape
        for crops, (x0, y0, x1, y1) in zip(self.crops, self.boxes, strict=True):
            if x0 < 0 or y0 < 0 or x1 > width or y1 > height:  # a bay cut by the picture's edge
                rows = np.clip(np.arange(y0 - m, y1 + m), 0, height - 1)
                columns = np.clip(np.arange(x0 - m, x1 + m), 0, width - 1)
                crops.append(gray[np.ix_(rows, columns)])
            else:
                crops.append(padded[y0:y1 + 2 * m, x0:x1 + 2 * m].copy())

    def edges(self, bay: int, picture: int) -> np.ndarray:
        """Edge direction per pixel, close to length 1 at an edge and to 0 on a plain surface."""
        key = (bay, picture)
        if key not in self._edges:
            if len(self._edges) > 4096:
                self._edges.clear()
            level = cv2.GaussianBlur(self.crops[bay][picture].astype(np.float32), (0, 0), 0.8)
            level = np.log(level + 8)  # a shadow becomes a shift, which the next line removes
            slope = np.stack([cv2.Sobel(level, cv2.CV_32F, 1, 0),
                              cv2.Sobel(level, cv2.CV_32F, 0, 1)], axis=2)
            self._edges[key] = slope / (np.linalg.norm(slope, axis=2, keepdims=True) + 0.12)
        return self._edges[key]

    def alike(self, bay: int, a: int, b: int) -> float:
        """How much two pictures of a bay agree, at the best small shift."""
        mask, m, k = self.masks[bay], self.margin, self.margin - self.shift
        height, width = mask.shape[:2]
        one = self.edges(bay, a)[m:m + height, m:m + width]
        other = self.edges(bay, b)[k:height + 2 * m - k, k:width + 2 * m - k]
        match = cv2.matchTemplate(other, one, cv2.TM_CCORR_NORMED, mask=mask)
        return float(np.nan_to_num(match, nan=-1.0, posinf=-1.0, neginf=-1.0).max())


def find_stays(found: np.ndarray, alike: Callable[[int, int, int], float],
               rules: StayRules) -> list[Stay]:
    """Stays in the order the vehicles arrived.

    ``found`` is ``(pictures, bays)`` booleans: the model saw a vehicle in the bay. ``alike(bay,
    a, b)`` compares two pictures of a bay.
    """
    found = np.asarray(found, dtype=bool)
    stays = [stay for bay in range(found.shape[1])
             for stay in _stays_of(bay, found[:, bay], alike, rules)]
    return sorted(stays, key=lambda stay: (stay.first, stay.bay))


def _stays_of(bay: int, found: np.ndarray, alike: Callable[[int, int, int], float],
              rules: StayRules) -> list[Stay]:
    count = len(found)
    taken = found.copy()
    shown = np.where(found, np.arange(count), -1)
    """The picture that stands for each one: itself, or for a missed vehicle the one it was
    recognised from."""
    for order, step in ((range(1, count), 1), (range(count - 2, -1, -1), -1)):
        for picture in order:
            before = picture - step
            if taken[picture] or not taken[before]:
                continue
            seen = int(shown[before])
            if abs(picture - seen) <= rules.bridge_pictures \
                    and alike(bay, seen, picture) >= rules.still_there:
                taken[picture], shown[picture] = True, seen

    def likeness(picture: int) -> float:
        """Is the vehicle in this picture the one of the picture before?"""
        a, b = int(shown[picture - 1]), int(shown[picture])
        value = 1.0 if a == b else alike(bay, a, b)
        if value >= rules.same_vehicle + rules.unsure:
            return value
        # One bad picture must not split a stay: ask the neighbours on both sides too.
        before = [int(shown[k]) for k in range(max(0, picture - 3), picture)
                  if taken[k:picture].all()]
        after = [int(shown[k]) for k in range(picture, min(count, picture + 3))
                 if taken[picture:k + 1].all()]
        return max([value] + [alike(bay, x, y) for x in before for y in after])

    stays: list[Stay] = []
    first = after = None
    weakest: tuple[float, int | None] = (1.0, None)
    for picture in range(count + 1):
        here = picture < count and bool(taken[picture])
        value = likeness(picture) if here and first is not None else None
        if first is not None and (value is None or value < rules.same_vehicle):
            stays.append(Stay(bay, first, picture - 1, after, *weakest))
            first, weakest = None, (1.0, None)
        if here and first is None:
            first, after = picture, value
        elif value is not None and value < weakest[0]:
            weakest = (value, picture)
    return _join_moving(stays) if rules.join_moving else stays


def _join_moving(stays: list[Stay]) -> list[Stay]:
    """See ``StayRules.join_moving``; ``stays`` are those of one bay, in order."""
    joined: list[Stay] = []
    for stay in stays:
        before = joined[-1] if joined and joined[-1].last + 1 == stay.first else None
        if before is None or (before.first == before.last) == (stay.first == stay.last):
            joined.append(stay)
            continue
        value = -1.0 if stay.after is None else stay.after
        parts = [(before.weakest, before.weakest_at), (stay.weakest, stay.weakest_at),
                 (value, stay.first)]
        joined[-1] = Stay(stay.bay, before.first, stay.last, before.after, *min(parts))
    return joined
