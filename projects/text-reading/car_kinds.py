"""What kind of car it is, from its outline and the edges on its side.

One linear classifier over a small picture of the car in the unrolled strip. Its weights
(``kinds.npz``) were learnt from the cars of one American freight train; how well it does on cars
it was not shown is in the README. No download, and nothing to run on a GPU.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from cars import BogieFilter

KINDS = ("tank car", "hopper", "boxcar", "gondola", "container car", "engine")
"""``container car`` stands for everything that carries containers and trailers."""
WIDE, HIGH = 128, 48
"""Size of the small picture; 6 m of height, and the whole car in its length."""


def features(strip: np.ndarray, top: np.ndarray, ppm: float, low: float, left: float,
             right: float) -> np.ndarray | None:
    """``strip`` as unrolled, its lower edge ``low`` metres above the rail; ``top`` the highest
    row of the train in each column; the car from ``left`` to ``right`` metres."""
    a, b = max(0, round(left * ppm)), min(strip.shape[1], round(right * ppm))
    if b - a < 2 * ppm:
        return None
    rail = strip.shape[0] + round(low * ppm)
    grey = cv2.cvtColor(strip[max(0, rail - round(6 * ppm)):rail, a:b], cv2.COLOR_BGR2GRAY)
    small = cv2.resize(grey, (WIDE, HIGH), interpolation=cv2.INTER_AREA)
    edges = BogieFilter.edges(small).ravel()
    height = np.clip((rail - top[a:b]) / ppm, 0, 6.3).astype(np.float32)
    outline = cv2.resize(height[None], (24, 1), interpolation=cv2.INTER_AREA).ravel() / 3 - 1
    return np.concatenate([edges, outline, [(right - left) / 15 - 1, height.std()]]
                          ).astype(np.float32)


class KindFilter:
    def __init__(self, weights: np.ndarray, bias: np.ndarray) -> None:
        self.weights, self.bias = weights.astype(np.float32), bias.astype(np.float32)

    @classmethod
    def load(cls, path: Path) -> KindFilter:
        with np.load(path) as data:
            return cls(data["w"], data["b"])

    def name(self, strip: np.ndarray, top: np.ndarray, ppm: float, low: float, left: float,
             right: float, engine: bool = True) -> tuple[str, float]:
        """The kind and how sure it is, 0 to 1. ``engine``: whether it can be one."""
        x = features(strip, top, ppm, low, left, right)
        if x is None:
            return "", 0.0
        score = self.weights @ x + self.bias
        if not engine:
            score[KINDS.index("engine")] = -np.inf
        share = np.exp(score - score.max())
        best = int(score.argmax())
        return KINDS[best], float(share[best] / share.sum())
