"""Name the colour of a parked vehicle, measured against the road next to it.

A white car in the shadow of a house is darker than a black one in the sun. The road beside the
bay lies in the same light, so every picture is first made as bright as if that road were a plain
middle grey, and the median over several pictures decides. Six names are enough to look for a car:
white, silver/grey, black, red, blue and green.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

NAMES = ("white", "silver/grey", "black", "red", "blue", "green")
ROAD = 0.40
"""The brightness the road is brought to (linear light, 0-1)."""


def to_linear(values: np.ndarray) -> np.ndarray:
    """sRGB values (0-1) to linear light."""
    values = np.asarray(values, dtype=np.float32)
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def to_srgb(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float32), 0, 1)
    return np.where(values <= 0.0031308, values * 12.92, 1.055 * values ** (1 / 2.4) - 0.055)


def look(car: np.ndarray, road: np.ndarray) -> np.ndarray:
    """What one picture says: the shares of red, blue and green paint and two brightness levels.

    ``car`` and ``road`` are ``(N, 3)`` BGR pixels, 0-255.
    """
    light = np.median(to_linear(np.asarray(road, dtype=np.float32) / 255), axis=0)
    gain = np.clip(ROAD / np.maximum(light, 1e-3), 0.3, 12)
    even = to_srgb(to_linear(np.asarray(car, dtype=np.float32) / 255) * gain).astype(np.float32)
    lightness, a, b = cv2.cvtColor(even.reshape(1, -1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).T
    chroma, hue = np.hypot(a, b), np.degrees(np.arctan2(b, a)) % 360
    return np.array([((chroma > 24) & ((hue < 48) | (hue > 345))).mean(),
                     ((chroma > 24) & (hue > 235) & (hue < 312)).mean(),
                     ((chroma > 14) & (hue > 130) & (hue < 225)).mean(),
                     *np.percentile(lightness, [50, 65])])


def name(looks: Sequence[np.ndarray]) -> str:
    """The colour most pictures agree on (:func:`look` of each)."""
    red, blue, green, middle, upper = np.median(np.asarray(looks), axis=0)
    if red > 0.2:
        return "red"
    if blue > 0.42:
        return "blue"
    if green > 0.4:
        return "green"
    if middle < 41 or upper <= 52:
        return "black"
    return "white" if upper > 74 else "silver/grey"
