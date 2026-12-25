"""Decisions of the herd check: which finds are the same animal, how far it walked, its coat, who
stands apart.

A drone hangs over the pasture and drifts. Every find is therefore put where it stands on the
field (pixels of the first picture, ``field.py``), and an animal is followed there: it is a slow
thing two metres long that cannot jump, whatever the camera does. No model and no video in here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

COATS = ("black", "black and white", "white", "red", "red and white")
FAR = 1e6


@dataclass(frozen=True)
class Find:
    """One animal in one of the pictures that were searched."""

    sample: int
    at: tuple[float, float]
    """Middle of the animal on the field."""
    length: float
    """Along the body, in pixels of the field."""
    score: float
    shares: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """How much of it is black, white and red."""
    cut: bool = False
    """It touches the edge of the picture."""
    angle: float = 0.0
    """Direction of the body in the picture, in degrees."""


@dataclass
class Animal:
    finds: list[Find] = field(default_factory=list)

    @property
    def first(self) -> int:
        return self.finds[0].sample

    @property
    def last(self) -> int:
        return self.finds[-1].sample

    @property
    def length(self) -> float:
        whole = [f.length for f in self.finds if not f.cut] or [f.length for f in self.finds]
        return float(np.median(whole))

    @property
    def score(self) -> float:
        return float(np.median([f.score for f in self.finds]))

    @property
    def cut(self) -> bool:
        """Often at the edge of the picture."""
        return float(np.mean([f.cut for f in self.finds])) > 0.2

    def shares(self, last: int = 9) -> tuple[float, float, float]:
        """Its coat in the latest finds."""
        return tuple(np.median([f.shares for f in self.finds[-last:]], axis=0))

    def share_seen(self, samples: int) -> float:
        """Of the pictures since its first, those it was found in. An animal does not vanish from
        the middle of a pasture; only after it left over the edge the pictures do not count."""
        left = any(f.cut for f in self.finds[-3:])
        return len(self.finds) / ((self.last + 1 if left else samples) - self.first)

    def places(self, samples: int, smooth: int = 5) -> np.ndarray:
        """Where it stood in every searched picture, ``(samples, 2)``: gaps filled in between two
        finds, and a running median against the shaking of the outlines."""
        known = [f.sample for f in self.finds]
        spots = np.array([f.at for f in self.finds], dtype=float)
        half = smooth // 2
        calm = np.array([np.median(spots[max(0, i - half):i + half + 1], axis=0)
                         for i in range(len(spots))])
        every = np.arange(samples)
        return np.stack([np.interp(every, known, calm[:, k]) for k in (0, 1)], axis=1)


@dataclass(frozen=True)
class Rules:
    """How finds become animals. Distances are in body lengths."""

    start_score: float = 0.3
    """A find this sure begins a new animal; weaker ones only continue one."""
    reach: float = 0.45
    """An animal is looked for this close to where it was ..."""
    walk: float = 0.5
    """... and this much further for every second since."""
    coat: float = 0.4
    """Matching a find of a quite different coat costs as much as this distance."""
    miss: float = 0.6
    """Leaving an animal unfound costs this much more than the longest step between two pictures.
    Were it dear, a cow that is not found would take the find of the cow beside it, that one the
    next, and so on. It costs the same however long an animal is lost, for the same reason."""
    part: float = 0.6
    """A find shorter than this is a piece of an animal: it does not begin a new one."""
    least_s: float = 3.0
    least_share: float = 0.35
    """Found for a shorter time, or in fewer of the pictures since: not an animal."""


def one_each(overlap: np.ndarray, areas: Sequence[float], scores: Sequence[float],
             most: float = 0.5) -> list[int]:
    """Which finds of one picture to keep, when half an animal was found as well as the whole.

    ``overlap[i, j]``: the pixels two finds share. A find that lies mostly inside another is a piece
    of it, unless the larger one is much less sure: then that one is two animals taken for one.
    """
    kept: list[int] = []
    for i in sorted(range(len(areas)), key=lambda k: -areas[k]):
        inside = [k for k in kept if overlap[i, k] > most * areas[i]]
        if all(scores[k] < 0.5 * scores[i] for k in inside):
            kept = [k for k in kept if k not in inside] + [i]
    return sorted(kept)


def body_length(finds: Sequence[Find], sure: float = 0.0) -> float:
    """The usual length of an animal here, the unit of all distances."""
    whole = [f.length for f in finds if not f.cut and f.score >= sure]
    return float(np.median(whole or [f.length for f in finds])) if finds else 1.0


def follow(finds: Sequence[Find], samples: int, step_s: float, rules: Rules = Rules()
           ) -> list[Animal]:
    """Put the finds together to animals, in reading order of where they stand first.

    Picture by picture the finds go to the animals so that all together move least and coats fit
    best. An animal that is not found keeps its place: it is still standing there.
    """
    if not finds:
        return []
    unit = body_length(finds, rules.start_score)
    pictures: list[list[Find]] = [[] for _ in range(samples)]
    for find in finds:
        pictures[find.sample].append(find)
    animals: list[Animal] = []
    step = rules.reach + rules.walk * step_s
    for sample, found in enumerate(pictures):
        taken: set[int] = set()
        if animals and found:
            was = np.array([a.finds[-1].at for a in animals])
            now = np.array([f.at for f in found])
            far = np.linalg.norm(was[:, None] - now[None], axis=2) / unit
            since = np.array([sample - a.last for a in animals]) * step_s
            reach = rules.reach + rules.walk * since
            other = np.abs(np.array([a.shares() for a in animals])[:, None]
                           - np.array([f.shares for f in found])[None]).sum(axis=2) / 2
            cost = np.where(far <= reach[:, None], far * (step / reach)[:, None]
                            + rules.coat * other, FAR)
            unfound = np.full((len(animals), len(animals)), step + rules.miss)
            for a, f in zip(*linear_sum_assignment(np.hstack([cost, unfound])), strict=True):
                if f < len(found) and cost[a, f] < FAR:
                    animals[a].finds.append(found[f])
                    taken.add(f)
        animals += [Animal([f]) for k, f in enumerate(found)
                    if k not in taken and f.score >= rules.start_score
                    and (f.cut or f.length >= rules.part * unit)]
    real = [a for a in animals if len(a.finds) * step_s >= rules.least_s
            and a.share_seen(samples) >= rules.least_share]
    return reading_order(real, unit)


def reading_order(animals: Sequence[Animal], unit: float, row: float = 3.0) -> list[Animal]:
    """From the top row to the bottom row, each from left to right: numbers are easy to find."""
    return sorted(animals, key=lambda a: (int(a.finds[0].at[1] // (row * unit)),
                                          a.finds[0].at[0]))


def walked(places: np.ndarray, unit: float, still: float = 0.25) -> float:
    """How far it went, in body lengths. A step counts once the animal is ``still`` away from where
    it last stood, so that shaking outlines do not add up to a walk."""
    here, total = places[0], 0.0
    for place in places[1:]:
        step = float(np.linalg.norm(place - here)) / unit
        if step >= still:
            total += step
            here = place
    return total


def neighbours(places: np.ndarray, unit: float) -> tuple[np.ndarray, np.ndarray]:
    """For each of ``(n, 2)`` animals: which one stands nearest, and how many lengths away."""
    if len(places) < 2:
        return np.full(len(places), -1), np.full(len(places), np.inf)
    far = np.linalg.norm(places[:, None] - places[None], axis=2) / unit
    np.fill_diagonal(far, np.inf)
    return far.argmin(axis=1), far.min(axis=1)


def moving(places: np.ndarray, unit: float, step_s: float, window_s: float = 3.0,
           least: float = 0.3) -> np.ndarray:
    """For ``(animals, samples, 2)``: who is on the move, judged by the way made in ``window_s``."""
    half = max(1, round(window_s / step_s / 2))
    samples = places.shape[1]
    before = np.maximum(np.arange(samples) - half, 0)
    after = np.minimum(np.arange(samples) + half, samples - 1)
    return np.linalg.norm(places[:, after] - places[:, before], axis=2) / unit > least


def side_by_side(places: np.ndarray, unit: float, close: float = 0.5, share: float = 0.5
                 ) -> list[tuple[int, int]]:
    """Pairs that stand closer than ``close`` for more than ``share`` of the time: two animals
    flank to flank, or one that was taken for two."""
    far = np.linalg.norm(places[:, None] - places[None], axis=3) / unit
    often = (far < close).mean(axis=2) > share
    return [(int(a), int(b)) for a, b in np.argwhere(np.triu(often, 1))]


def coat(shares: Sequence[Sequence[float]], spots: float = 0.15, patches: float = 0.32,
         close: float = 0.02) -> tuple[str, str]:
    """The coat in words, and a second word when it was a close call (else empty).

    ``shares``: of several pictures, how much of the animal is black, white and red. The second
    colour of a black or white animal counts from ``spots`` of it. A red one is red and white from
    ``patches``: what looks black on it is its shaded side.
    """
    black, white, red = np.median(np.asarray(shares, dtype=float), axis=0)
    if red > 0.2:
        part, limit = white / (white + red), patches
        words = ("red and white", "red")
    else:
        part, limit = min(black, white) / max(black + white, 1e-6), spots
        words = ("black and white", "black" if black > white else "white")
    name, other = words if part > limit else words[::-1]
    return name, other if abs(part - limit) < close else ""
