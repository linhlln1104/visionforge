"""Board geometry and independent human review decisions. No detector dependencies."""

from dataclasses import dataclass
from math import atan2, degrees, dist, floor, hypot, isfinite, radians, sin
from statistics import median

RINGS = (170.0, 160.0, 107.0, 97.0)
SECTORS = (20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5)
MARKS = ["Pending", "Unclear", "OUT", "B25", "B50"] + [
    f"{kind}{i}" for kind in "SDT" for i in range(1, 21)
]
REASONS = {
    "setup": "Check the empty board",
    "suggest": "Compare the tips before deciding",
    "views": "Too few views isolate a new tip",
    "spread": "Tip positions are too far apart",
    "disagree": "Cameras disagree on the bed",
    "wire": "Tip is close to a wire",
    "removal": "Removal check only",
}
Point = tuple[float, float]


@dataclass(frozen=True)
class Reading:
    reason: str
    suggestion: str = ""
    wire: float | None = None


def score(pos: Point):
    """Name a bed and measure clearance in nominal board mm. Top is negative y."""
    x, y = pos
    if not isfinite(x) or not isfinite(y):
        raise ValueError("Nonfinite board position")
    r = hypot(x, y)
    angle = degrees(atan2(x, -y))
    seg = SECTORS[floor((angle + 9) / 18) % 20]
    gap = min(abs(r - r0) for r0 in (*RINGS, 17, 7))
    if r <= 17:
        return ("B50" if r <= 7 else "B25", gap)
    if r > 170:
        return ("OUT", gap)
    gap = min(gap, abs(r * sin(radians((angle % 18) - 9))))
    return (("D" if r >= 160 else "T" if 97 <= r <= 107 else "S") + str(seg), gap)


def new_tip(previous, current):
    """Keep exactly one distinct addition. Reject all ambiguous sets."""
    fresh = [pt for pt in current if all(dist(pt, old) > 5 for old in previous)]
    return fresh[0] if len(fresh) == 1 else None


def decide(tips):
    """One-camera reference or three-camera review. A hold never returns a bed."""
    if len(tips) not in (1, 3):
        raise ValueError("Expected one or three views")
    pts = [p for p in tips if p is not None]
    if len(pts) < (2 if len(tips) > 1 else 1):
        return Reading("views")
    if max(dist(p, q) for p in pts for q in pts) > 6:
        return Reading("spread")
    center = (median(p[0] for p in pts), median(p[1] for p in pts))
    label, gap = score(center)
    if any(score(p)[0] != label for p in pts):
        return Reading("disagree")
    if gap <= 2:
        return Reading("wire", wire=gap)
    return Reading("suggest", label, gap)


def choose(rows, frame, mark):
    """Copy on edit. The reviewer can contradict or clear any proposed bed."""
    if mark not in MARKS or not 0 <= frame < len(rows) or rows[frame]["step"] not in (1, 2, 3):
        raise ValueError("Select a throw and an allowed mark")
    return [dict(r, reviewer=mark) if i == frame else r for i, r in enumerate(rows)]
