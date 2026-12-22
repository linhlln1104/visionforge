"""Place complete vehicle tracks on one timeline without changing any track's speed."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass(frozen=True)
class Patch:
    """A source crop and its tight binary silhouette. Coordinates are input pixels."""

    source: int
    left: int
    top: int
    image: np.ndarray
    mask: np.ndarray
    partial: str = ""

    @property
    def right(self) -> int:
        return self.left + self.mask.shape[1]

    @property
    def bottom(self) -> int:
        return self.top + self.mask.shape[0]

    def conflicts(self, other: Patch, gap: int) -> bool:
        return (self.left < other.right + gap and self.right + gap > other.left
                and self.top < other.bottom + gap and self.bottom + gap > other.top)


def partial_reason(mask: np.ndarray, left: int, top: int,
                   boxes: np.ndarray, own: int) -> str:
    """Look for visible signs of occlusion, without painting missing pixels.

    The foreground vehicle's lower edge typically lies below the object it hides
    in this camera geometry. A deep notch or split silhouette can also be caused
    by a pole or by an inaccurate mask, so these are warnings, not ground truth.
    """
    h, w = mask.shape
    right, bottom = left + w, top + h
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        if i == own or y2 <= bottom:
            continue
        dx = min(right, x2) - max(left, x1)
        dy = min(bottom, y2) - max(top, y1)
        if dx > 0 and dy > 0 and dx * dy >= .15 * w * h:
            return "foreground_box"
    outlines = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if outlines:
        hull = cv2.convexHull(np.vstack(outlines))
        filled = cv2.fillConvexPoly(np.zeros_like(mask), hull, 1)
        if cv2.countNonZero(mask) < .8 * cv2.countNonZero(filled):
            return "mask_gap"
    return ""


def _appearance(samples: list[Patch]) -> np.ndarray:
    """Median of five masked mean colours. Prefer less occluded observations."""
    clean = [s for s in samples if not s.partial]
    candidates = clean if len(clean) >= 3 else samples
    selected = np.linspace(0, len(candidates) - 1, min(5, len(candidates))).round().astype(int)
    return np.median([cv2.mean(candidates[j].image, mask=candidates[j].mask)[:3]
                      for j in selected], axis=0)


def _direction(samples: list[Patch]) -> np.ndarray | None:
    centres = np.array([((p.left + p.right) / 2, (p.top + p.bottom) / 2)
                        for p in samples])
    n = max(1, len(samples) // 4)
    delta = np.median(centres[-n:], axis=0) - np.median(centres[:n], axis=0)
    distance = np.linalg.norm(delta)
    size = np.median([max(p.mask.shape) for p in samples])
    return delta / distance if distance > .25 * size else None


def check_link(before: list[Patch], after: list[Patch], fps: float) -> dict:
    """Veto a proposed join using up to a second on either side of the gap.

    A weak link becomes two separate tracks. This never invents a new association.
    """
    if min(len(before), len(after)) < 3:
        return {"reason": "few_observations"}
    if before[-1].source >= after[0].source:
        return {"reason": "simultaneous_tracks"}
    end, start = before[-1].source, after[0].source
    a = [p for p in before if end - p.source < fps]
    b = [p for p in after if p.source - start < fps]
    if min(len(a), len(b)) < 3:
        return {"reason": "few_observations"}
    u, v = _direction(a), _direction(b)
    cosine = None if u is None or v is None else float(u @ v)
    change = float(np.sqrt(np.mean((_appearance(a) - _appearance(b)) ** 2)))
    reason = ""
    if cosine is not None and cosine < -.5:
        reason = "opposite_motion"
    elif change > 64:
        reason = "colour_change"
    return {"reason": reason, "colour_delta": round(change, 2),
            "direction_cosine": round(cosine, 3) if cosine is not None else None}


@dataclass
class Plan:
    """For each visible crop the source time is (replay frame + offset) / fps."""

    slots: dict[int, list[tuple[int, Patch]]] = field(default_factory=dict)
    offsets: dict[int, int] = field(default_factory=dict)
    reason: str = ""

    @property
    def frames(self) -> int:
        return max(self.slots, default=-1) + 1

    @property
    def composite(self) -> bool:
        return not self.reason


def schedule(tracks: dict[int, list[Patch]], source_frames: int, gap: int,
             *, work_limit: int = 5_000_000) -> Plan:
    """First fit, longest first. Drop no observations when moving a track in time.

    The work limit counts attempted patch placements. If exhausted we return the
    original instead of an incomplete schedule. The caller supplies complete tracks
    only, with crops in increasing frame order.
    """
    if not tracks:
        return Plan(reason="no_complete_tracks")
    if not all(tracks.values()):
        return Plan(reason="missing_masks")
    order = sorted(tracks, key=lambda k: (tracks[k][-1].source - tracks[k][0].source, k),
                   reverse=True)
    plan = Plan()
    for key in order:
        route = tracks[key]
        first = route[0].source
        delay = 0
        while True:
            for patch in route:
                others = plan.slots.get(delay + patch.source - first, ())
                work_limit -= 1 + len(others)
                if work_limit < 0:
                    return Plan(reason="scheduling_limit")
                if any(patch.conflicts(other, gap) for _, other in others):
                    break
            else:
                break
            delay += 1
        plan.offsets[key] = first - delay
        for patch in route:
            index = patch.source - plan.offsets[key]
            plan.slots.setdefault(index, []).append((key, patch))
    if plan.frames >= source_frames:
        plan.reason = "no_time_saved"
    return plan


def review_bounds(row: dict, fps: float, length: int, padding_s: float = 1.0) -> tuple[int, int]:
    """Inclusive first frame, exclusive last frame, on the original video clock."""
    extra = round(fps * padding_s)
    return max(0, row["first_frame"] - extra), min(length, row["last_frame"] + extra + 1)


def median_background(frames: list[np.ndarray]) -> np.ndarray:
    """Median in strips to avoid stacking all full-resolution frames a second time."""
    result = np.empty_like(frames[0])
    for y in range(0, len(result), 32):
        stripe = np.stack([f[y:y + 32] for f in frames])
        result[y:y + 32] = np.median(stripe, axis=0, overwrite_input=True)
    return result
