"""Basketball shots logic: which detection is the ball, when it is a shot, made or missed.

No model and no video here - plain numbers in, plain numbers out - so every rule is
unit-tested on made-up detections (``tests/test_basketball_shots.py``).

The ball path (steps 1 to 4) is built as in ``projects/ball-trajectory`` - the functions are
copied from its ``logic.py`` (``in_foot_zone``, ``static_candidates``, ``link_tracklets``,
``choose_ball``, ``nearest_person``) - in *reference* coordinates, the frame mapped onto the
first frame of its scene by the camera-motion homography (``motion.py``).

The shot rules (steps 5 to 8) work in **rim units**: a point is described by ``u``, its
position along the rim line (0 at the rim's left side, 1 at its right side) and ``v``, its
distance below the line (negative above it), both in rim widths, measured against the rim of
*its own frame* (the rim follows the camera, ``motion.RimTracker``). Rim units make the
rules independent of the camera's distance and zoom.

1. :func:`in_foot_zone` - a candidate in the bottom part of a player's box is a shoe;
2. :func:`static_candidates` - a candidate that keeps coming back at the same reference spot
   is part of the court (YOLOE sometimes calls the rim itself a ball), not the ball in play;
3. :func:`link_tracklets` - greedy frame-to-frame linking with a constant-velocity prediction;
4. :func:`choose_ball` - one ball per frame from the strongest tracklet that is long enough,
   moves, and is not mostly inside a player's box;
5. :func:`rim_units` - the ball relative to the rim of its frame;
6. :func:`find_shots` - a shot is the ball coming down to the rim from above (it *arrives*:
   it is seen descending in the zone just above the rim, having been at least
   ``from_above`` widths higher). The shot is decided by the first time the ball's path then
   crosses rim height going down (:func:`crossing_u`, across a gap in the detections: the
   ball is hidden inside the rim and the net): inside the rim = made, outside = missed, near
   one of the rim's sides = unclear (:func:`judge`). A ball that bounces back up off the rim
   or the board and is next seen away from the rim is a miss;
7. :func:`find_release` - the release is where the rising part of the flight leaves the
   shooter's hands, when it was seen; the shooter is the person nearest the ball there
   (:func:`nearest_person`);
8. :func:`score_at` - the running score.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

MADE = "made"
MISSED = "missed"
UNCLEAR = "unclear"
RESULTS = (MADE, MISSED, UNCLEAR)


# -- 1 to 4: the ball path (copied from projects/ball-trajectory/logic.py) ------------------

@dataclass
class Candidate:
    """One ball detection: image position, reference position, confidence."""

    frame: int
    x: float
    y: float
    rx: float
    ry: float
    conf: float
    size: float = 0.0
    in_person: bool = False
    """The centre lies inside a person's box (a hand, a head - or the ball being held)."""


@dataclass
class BallPoint:
    """The ball on one frame, from the chosen tracklet."""

    frame: int
    x: float
    y: float
    rx: float
    ry: float
    conf: float = 0.0
    tracklet: int = -1


def in_foot_zone(x: float, y: float, boxes: np.ndarray, fraction: float) -> bool:
    """True if ``(x, y)`` lies in the bottom ``fraction`` of any person box (or just below
    it, by 3 % of its height): shoes, not the ball."""
    if fraction <= 0:
        return False
    for x1, y1, x2, y2 in np.asarray(boxes, dtype=float).reshape(-1, 4):
        height = y2 - y1
        if x1 <= x <= x2 and y2 - fraction * height <= y <= y2 + 0.03 * height:
            return True
    return False


def static_candidates(candidates: Sequence[Candidate], radius: float, min_frames: int,
                      ) -> np.ndarray:
    """Boolean mask: candidates whose reference position is matched (within ``radius``) by
    candidates on at least ``min_frames`` different frames - a fixed thing on the court.

    Give the candidates of one scene only (reference coordinates differ between scenes).
    """
    n = len(candidates)
    static = np.zeros(n, dtype=bool)
    if n == 0:
        return static
    points = np.array([(c.rx, c.ry) for c in candidates], dtype=float)
    frames = np.array([c.frame for c in candidates])
    for start in range(0, n, 512):
        chunk = points[start:start + 512]
        near = np.hypot(chunk[:, None, 0] - points[None, :, 0],
                        chunk[:, None, 1] - points[None, :, 1]) <= radius
        for row, hits in enumerate(near):
            static[start + row] = len(np.unique(frames[hits])) >= min_frames
    return static


def _velocity(track: list[Candidate], span: int) -> tuple[float, float] | None:
    """Velocity (reference px per frame) from the last point and the most recent point at
    least ``span`` frames before it."""
    if len(track) < 2:
        return None
    last = track[-1]
    earlier = next((c for c in reversed(track[:-1]) if last.frame - c.frame >= span), track[0])
    dt = last.frame - earlier.frame
    if dt <= 0:
        return None
    return (last.rx - earlier.rx) / dt, (last.ry - earlier.ry) / dt


def link_tracklets(frames: Sequence[Sequence[Candidate]], *, max_gap: int, gate_px: float,
                   gate_speed: float, start_gate: float, velocity_span: int = 3,
                   ) -> list[list[Candidate]]:
    """Link candidates into tracklets, greedily, frame by frame (one scene, time order).

    A tracklet with two or more points predicts its next position at constant velocity and
    accepts a candidate within ``gate_px + gate_speed * speed * dt`` of the prediction; a
    tracklet of one point accepts anything within ``start_gate * dt``. Closest pairs are
    matched first; a candidate that matches nothing starts a tracklet; a tracklet unmatched
    for more than ``max_gap`` frames is closed.
    """
    tracklets: list[list[Candidate]] = []
    active: list[list[Candidate]] = []
    for candidates in frames:
        if not candidates:
            continue
        frame = candidates[0].frame
        pairs = []
        for k, track in enumerate(active):
            last = track[-1]
            dt = frame - last.frame
            velocity = _velocity(track, velocity_span)
            if velocity is None:
                px, py, gate = last.rx, last.ry, start_gate * dt
            else:
                vx, vy = velocity
                px, py = last.rx + vx * dt, last.ry + vy * dt
                gate = gate_px + gate_speed * float(np.hypot(vx, vy)) * dt
            for j, c in enumerate(candidates):
                distance = float(np.hypot(c.rx - px, c.ry - py))
                if distance <= gate:
                    pairs.append((distance, k, j))
        used_tracks, used_candidates = set(), set()
        for _, k, j in sorted(pairs):
            if k in used_tracks or j in used_candidates:
                continue
            active[k].append(candidates[j])
            used_tracks.add(k)
            used_candidates.add(j)
        for j, c in enumerate(candidates):
            if j not in used_candidates:
                track = [c]
                tracklets.append(track)
                active.append(track)
        active = [t for t in active if frame - t[-1].frame <= max_gap]
    return tracklets


def extent(track: Sequence[Candidate]) -> float:
    """Largest side of the bounding box of a tracklet's reference positions."""
    xs = [c.rx for c in track]
    ys = [c.ry for c in track]
    return max(max(xs) - min(xs), max(ys) - min(ys))


def inside_share(track: Sequence[Candidate]) -> float:
    """Share of a tracklet's points that lie inside a person's box."""
    return sum(c.in_person for c in track) / len(track) if track else 0.0


def choose_ball(tracklets: Sequence[Sequence[Candidate]], *, min_points: int,
                min_extent: float, max_inside: float = 1.0) -> dict[int, BallPoint]:
    """One ball per frame. Tracklets shorter than ``min_points``, moving less than
    ``min_extent`` reference pixels or with more than ``max_inside`` of their points inside
    people's boxes are dropped. On a frame claimed by several tracklets the one with the
    larger score (points x mean confidence) wins."""
    best: dict[int, tuple[float, BallPoint]] = {}
    for number, track in enumerate(tracklets):
        if (len(track) < min_points or extent(track) < min_extent
                or inside_share(track) > max_inside):
            continue
        score = len(track) * float(np.mean([c.conf for c in track]))
        for c in track:
            if c.frame not in best or score > best[c.frame][0]:
                best[c.frame] = (score, BallPoint(c.frame, c.x, c.y, c.rx, c.ry, c.conf,
                                                  number))
    return {frame: point for frame, (_, point) in sorted(best.items())}


def nearest_person(x: float, y: float, boxes: np.ndarray, ids: Sequence[int],
                   ) -> tuple[int | None, float, float]:
    """The person box nearest to ``(x, y)``: ``(id, distance to the box in px - 0 inside it,
    box height)``; ``(None, inf, 0)`` without boxes."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    if len(boxes) == 0:
        return None, float("inf"), 0.0
    dx = np.maximum(np.maximum(boxes[:, 0] - x, 0), x - boxes[:, 2])
    dy = np.maximum(np.maximum(boxes[:, 1] - y, 0), y - boxes[:, 3])
    distance = np.hypot(dx, dy)
    k = int(np.argmin(distance))
    return int(ids[k]), float(distance[k]), float(boxes[k, 3] - boxes[k, 1])


# -- 5: rim units ----------------------------------------------------------------------------

def _rim_axes(rim: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Origin, unit vector along the rim, unit normal pointing down the image, and width."""
    rim = np.asarray(rim, dtype=float).reshape(2, 2)
    along = rim[1] - rim[0]
    width = float(np.hypot(*along))
    if width <= 0:
        raise ValueError("the rim's two points must differ")
    along = along / width
    normal = np.array([-along[1], along[0]])
    if normal[1] < 0:
        normal = -normal
    return rim[0], along, normal, width


def rim_units(x: float, y: float, rim: np.ndarray) -> tuple[float, float]:
    """``(u, v)`` of the image point ``(x, y)`` for the rim line ``rim`` (``(2, 2)`` pixels):
    ``u`` along the rim from its first point (0) to its second (1), ``v`` below the line
    (negative above), both in rim widths."""
    origin, along, normal, width = _rim_axes(rim)
    d = np.array([x, y], dtype=float) - origin
    return float(d @ along / width), float(d @ normal / width)


def from_rim_units(u: float, v: float, rim: np.ndarray) -> tuple[float, float]:
    """The image point of ``(u, v)`` (inverse of :func:`rim_units`)."""
    origin, along, normal, width = _rim_axes(rim)
    point = origin + (u * along + v * normal) * width
    return float(point[0]), float(point[1])


def judge(u: float, band: float) -> str:
    """Made, missed or unclear from where the ball's path crossed rim height: within
    ``band`` rim widths of either side of the rim it is unclear (the ball would touch the
    rim; the picture cannot say on which side it fell), between them made, outside missed."""
    if abs(u) < band or abs(u - 1.0) < band:
        return UNCLEAR
    return MADE if 0.0 < u < 1.0 else MISSED


# -- 6 and 7: shots ----------------------------------------------------------------------------

@dataclass
class Observation:
    """The ball on one frame, in image pixels and in rim units of that frame."""

    frame: int
    x: float
    y: float
    u: float
    v: float
    on_path: bool = True
    """True: a point of the linked ball path. False: a loose detection near the rim (the
    ball inside the net is often seen on too few frames to form a tracklet)."""
    in_person: bool = False
    """The ball lies inside a person's box (still in the shooter's hands at the release)."""


@dataclass(frozen=True)
class ShotRules:
    """Thresholds of :func:`find_shots`; distances in rim widths, times in frames."""

    near: float = 0.75
    """The zone where the ball *arrives* reaches this far left and right of the rim."""
    approach: float = 1.5
    """... and this high above it."""
    from_above: float = 0.25
    """The ball must have been at least this high above the rim before arriving."""
    bounce: float = 0.25
    """Rising this much after its lowest point near the rim = it bounced back up."""
    band: float = 0.12
    """Unclear band on each side of the rim's edges (see :func:`judge`)."""
    max_gap: int = 30
    """The path is followed across at most this many frames without the ball."""
    interpolate_gap: int = 8
    """Across a longer gap the crossing is taken where the ball is first seen below the rim
    (if it is close below it), not on the straight line from the last point above."""
    below: float = 1.2
    """How far below the rim that first point may be (and loose detections are used)."""
    decide: int = 45
    """Frames after the arrival within which the crossing must happen."""
    flight: int = 48
    """Frames before the arrival searched for the rising part and the release."""
    release_gap: int = 9
    """Largest gap inside the rising part (the ball may leave the top of the picture at its
    apex: that step may be longer)."""
    min_rise: float = 1.0
    """The rising part must climb at least this much to count as a seen release."""


@dataclass
class Shot:
    """One shot: where it was released, when it reached the rim, and how it ended."""

    number: int
    scene: int
    arrival: int
    """Frame where the ball was first seen coming down into the zone above the rim."""
    decided: int
    """Frame where the result is known (the crossing, or the last frame looked at)."""
    result: str
    reason: str
    cross_u: float | None = None
    """Where the path crossed rim height, in rim widths (0 and 1 are the rim's sides)."""
    cross_frame: int | None = None
    cross_xy: tuple[float, float] | None = None
    """That crossing in the image of ``cross_frame``."""
    release: Observation | None = None
    """Where the ball left the shooter's hands, when it was seen; else None."""
    apex: Observation | None = None
    shooter: int | None = None
    """Tracker id of the person nearest the ball at the release, if within reach."""
    points: list[Observation] = field(default_factory=list)
    """The flight from the release (or the first point seen) to the decision."""


def in_arrival_zone(o: Observation, rules: ShotRules) -> bool:
    return -rules.near <= o.u <= 1.0 + rules.near and -rules.approach <= o.v < 0.0


def crossing_u(a: Observation, b: Observation, rules: ShotRules) -> float:
    """Where the path from ``a`` (above the rim, ``v < 0``) to ``b`` (at or below it) crosses
    rim height, in rim widths along the rim.

    Over a short gap: on the straight line between them. Over a longer gap the ball may have
    hit the board or the rim on the way (unseen), so a straight line from the last point
    above can be far off; if ``b`` is just below the rim, its own position is used - a ball
    that went through the rim comes out of the net inside the rim's width.
    """
    if b.frame - a.frame > rules.interpolate_gap and b.v <= rules.below:
        return b.u
    t = -a.v / (b.v - a.v) if b.v != a.v else 1.0
    return a.u + (b.u - a.u) * t


def _came_from_above(points: Sequence[Observation], k: int, rules: ShotRules) -> bool:
    frame = points[k].frame
    return any(p.v <= -rules.from_above for p in points[:k + 1]
               if frame - p.frame <= rules.flight)


def find_release(path: Sequence[Observation], arrival: int, rules: ShotRules,
                 ) -> tuple[Observation | None, Observation | None]:
    """The release and the apex of the flight that arrives at frame ``arrival``.

    ``path`` are the linked path points of the scene in time order. Walking back from the
    arrival: first up to the highest point (gaps allowed - the ball may leave the top of the
    picture), then down the rising part while the ball keeps getting lower, with gaps of at
    most ``release_gap`` (the first step below the apex may be longer). If that rising part
    climbed at least ``min_rise`` rim widths, the release is its last point inside a person's
    box (the ball leaving the shooter's hands; a layup is often dribbled up from the floor
    first) or, with none, its lowest point. Otherwise ``(None, apex)``: release not seen.
    """
    points = [p for p in path if arrival - rules.flight <= p.frame <= arrival]
    if not points:
        return None, None
    tolerance = 0.02
    i = len(points) - 1
    while i > 0 and points[i - 1].v <= points[i].v + tolerance:
        i -= 1
    apex = i
    first = True
    while (i > 0 and points[i - 1].v >= points[i].v - tolerance
           and (first or points[i].frame - points[i - 1].frame <= rules.release_gap)):
        i -= 1
        first = False
    if i == apex or points[i].v - points[apex].v < rules.min_rise:
        return None, points[apex]
    # The ball may be dribbled or carried before the shot: the release is the last point of
    # the rising part still in a person's box (the shooter's hands), else its lowest point.
    held = [p for p in points[i:apex] if p.in_person]
    return (held[-1] if held else points[i]), points[apex]


def find_shots(points: Sequence[Observation], rules: ShotRules, scene: int = 0,
               ) -> list[Shot]:
    """All shots in one scene's ball observations (time order; path points and loose
    detections near the rim). Shots are numbered from 1 here; see the module docstring."""
    points = sorted(points, key=lambda p: p.frame)
    path = [p for p in points if p.on_path]
    shots: list[Shot] = []
    k = 0
    while k < len(points):
        b = points[k]
        a = points[k - 1] if k > 0 else None
        linked = a is not None and b.frame - a.frame <= rules.max_gap
        start = None
        if in_arrival_zone(b, rules) and (not linked or b.v > a.v) \
                and _came_from_above(points, k, rules):
            start = k
        elif (linked and a.v < 0.0 <= b.v and _came_from_above(points, k - 1, rules)
              and -rules.near <= crossing_u(a, b, rules) <= 1.0 + rules.near):
            start = k - 1  # from above the zone straight to below the rim
        if start is None:
            k += 1
            continue
        shot, k = _follow(points, start, rules, scene)
        release, apex = find_release(path, shot.arrival, rules)
        shot.release, shot.apex = release, apex
        first = release.frame if release is not None else (
            apex.frame if apex is not None else shot.arrival)
        shot.points = [p for p in points if first <= p.frame <= shot.decided]
        shot.number = len(shots) + 1
        shots.append(shot)
    return shots


def _follow(points: Sequence[Observation], start: int, rules: ShotRules, scene: int,
            ) -> tuple[Shot, int]:
    """Follow the ball from its arrival (``points[start]``) to the decision; returns the shot
    and the index to continue scanning from."""
    arrival = points[start]
    lowest = arrival.v
    bounced = False
    k = start + 1
    last = arrival
    while k < len(points):
        a, b = points[k - 1], points[k]
        if b.frame - arrival.frame > rules.decide or b.frame - a.frame > rules.max_gap:
            break
        if a.v < 0.0 <= b.v:
            u = crossing_u(a, b, rules)
            result = judge(u, rules.band)
            reason = {MADE: "through the rim", MISSED: "crossed rim height outside the rim",
                      UNCLEAR: "crossed rim height at the rim's edge"}[result]
            if bounced:
                reason += ", after a bounce"
            t = -a.v / (b.v - a.v) if b.v != a.v else 1.0
            frame = round(a.frame + (b.frame - a.frame) * t)
            return Shot(0, scene, arrival.frame, b.frame, result, reason, cross_u=u,
                        cross_frame=frame), k + 1
        lowest = max(lowest, b.v)
        if b.v < lowest - rules.bounce:
            bounced = True
        last = b
        k += 1
    if bounced and not (0.0 <= last.u <= 1.0 and last.v >= -rules.approach):
        return Shot(0, scene, arrival.frame, last.frame, MISSED,
                    "bounced off, not seen coming down through the rim"), k
    reason = "bounced, then lost near the rim" if bounced else "lost above the rim"
    return Shot(0, scene, arrival.frame, last.frame, UNCLEAR, reason), k


# -- 8: score ----------------------------------------------------------------------------------

def score_at(shots: Sequence[Shot], frame: int) -> dict[str, int]:
    """Shots decided up to ``frame``: ``{"shots", "made", "missed", "unclear"}``."""
    done = [s for s in shots if s.decided <= frame]
    counts = {result: sum(s.result == result for s in done) for result in RESULTS}
    return {"shots": len(done), **counts}


def percentage(made: int, missed: int) -> float | None:
    """Made as a share of the decided shots (made + missed), in percent; None without any."""
    return None if made + missed == 0 else round(100.0 * made / (made + missed), 1)
