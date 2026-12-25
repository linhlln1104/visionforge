"""A close look at the rim, without a model: did the net move, and did something as large as the
ball fly past it?

The picture around the rim is cut out in rim units (``logic.rim_units``), so it has the same size
whatever the distance, zoom or movement of the camera:

- :meth:`RimWatch.net` keeps the part with the net. :func:`logic.net_change` compares it just
  before and just after a shot;
- :meth:`RimWatch.balls` finds moving spots as large as the ball by comparing the cut-out with its
  own last seconds. A small ball in front of a bright backboard is lost by the detector for up to
  half a second, at the very moment that counts. Only for a camera that stands still.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from logic import NetLook, from_rim_units, rim_units

CELL = 40
"""Pixels of the cut-out per rim width."""
AROUND = (-2.5, 3.5, -1.8, 2.2)
"""The cut-out: u from, u to, v from, v to, in rim widths."""
NET = (-0.15, 1.15, 0.1, 1.35)
"""The part of it with the net."""
BALL = 0.53
"""Diameter of the ball in rim widths (24 cm against 45 cm)."""


@dataclass(frozen=True)
class Spot:
    """Something moving, as large as the ball: centre and size in pixels of the frame."""

    x: float
    y: float
    size: float


class RimWatch:
    """Feed every frame with its rim. ``memory``: seconds the cut-out is compared with."""

    def __init__(self, fps: float, *, difference: float = 22.0, memory: float = 2.0,
                 looks: int = 13) -> None:
        self.difference = difference
        self.every = max(1, round(memory * fps / looks))
        self.past: deque[np.ndarray] = deque(maxlen=looks)
        self.usual: np.ndarray | None = None
        self.count = 0

    def forget(self) -> None:
        """Another scene, or another rim."""
        self.past.clear()
        self.usual = None
        self.count = 0

    @staticmethod
    def cut_out(frame: np.ndarray, rim: np.ndarray, area: Sequence[float] = AROUND,
                cell: int = CELL) -> np.ndarray:
        """The picture between ``area`` (rim units), ``cell`` pixels per rim width."""
        u0, u1, v0, v1 = area
        corners = np.float32([from_rim_units(u, v, rim)
                              for u, v in ((u0, v0), (u1, v0), (u0, v1))])
        size = round((u1 - u0) * cell), round((v1 - v0) * cell)
        move = cv2.getAffineTransform(corners, np.float32([(0, 0), (size[0], 0), (0, size[1])]))
        return cv2.warpAffine(frame, move, size, flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)

    def net(self, frame: np.ndarray, rim: np.ndarray, boxes: np.ndarray) -> NetLook:
        """The net on this frame, and which part of it the ``boxes`` (ball, players) cover."""
        picture = cv2.cvtColor(self.cut_out(frame, rim, NET, CELL // 2), cv2.COLOR_BGR2GRAY)
        covered = np.zeros(picture.shape, dtype=bool)
        for x0, y0, x1, y1 in np.asarray(boxes, dtype=float).reshape(-1, 4):
            corners = [rim_units(x, y, rim) for x in (x0, x1) for y in (y0, y1)]
            us, vs = zip(*corners, strict=True)
            left, right = ((u - NET[0]) * CELL / 2 for u in (min(us) - 0.08, max(us) + 0.08))
            top, bottom = ((v - NET[2]) * CELL / 2 for v in (min(vs) - 0.08, max(vs) + 0.08))
            covered[max(0, int(top)):max(0, int(np.ceil(bottom))),
                    max(0, int(left)):max(0, int(np.ceil(right)))] = True
        return NetLook(picture, covered)

    def balls(self, frame: np.ndarray, rim: np.ndarray, people: np.ndarray) -> list[Spot]:
        """Moving spots as large as the ball, outside the net and outside the ``people`` boxes."""
        now = cv2.GaussianBlur(self.cut_out(frame, rim), (5, 5), 0)
        usual = self.usual
        if self.count % self.every == 0:
            self.past.append(now)
            self.usual = np.median(np.stack(self.past), axis=0).astype(np.uint8)
        self.count += 1
        if usual is None or len(self.past) < 5:
            return []
        moving = (cv2.absdiff(now, usual).max(axis=2) > self.difference).astype(np.uint8)
        u0, _, v0, _ = AROUND
        moving[round((0.1 - v0) * CELL):round((NET[3] - v0) * CELL),
               round((NET[0] - u0) * CELL):round((NET[1] - u0) * CELL)] = 0  # the net itself
        moving = cv2.morphologyEx(moving, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        moving = cv2.morphologyEx(moving, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        count, _, stats, centres = cv2.connectedComponentsWithStats(moving)
        ball = BALL * CELL
        rim = np.asarray(rim, dtype=float)
        width = float(np.hypot(*(rim[1] - rim[0])))
        spots = []
        for k in range(1, count):
            _, _, w, h, area = stats[k]
            if not (0.35 * ball**2 * np.pi / 4 <= area <= 2.2 * ball**2 * np.pi / 4
                    and max(w, h) <= 2.4 * ball and area >= 0.45 * w * h):
                continue
            x, y = from_rim_units(centres[k][0] / CELL + u0, centres[k][1] / CELL + v0, rim)
            if not any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in people):
                spots.append(Spot(x, y, max(w, h) / CELL * width))
        return spots
