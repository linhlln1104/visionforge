"""Basketball shots logic: which detection is the ball, when it is a shot, made or missed.

No model and no video here - plain numbers in, plain numbers out - so every rule is
unit-tested on made-up detections (``tests/test_basketball_shots.py``).

The ball path (steps 1 to 4) is built as in ``projects/ball-trajectory`` - the functions are
copied from its ``logic.py`` (``in_foot_zone``, ``static_candidates``, ``link_tracklets``,
``choose_ball``, ``nearest_person``) - in *reference* coordinates, the frame mapped onto the
first frame of its scene by the camera-motion homography (``motion.py``).

The shot rules (steps 5 to 9) work in **rim units**: a point is described by ``u``, its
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
   (:func:`nearest_person`). A ball first seen in the air can be followed back along its curve
   to the hands it came from (:func:`trace_back`);
8. :func:`net_change` and :func:`settle` - with a camera that stands still the net has the last
   word: it moves when the ball goes through it. :func:`join_attempts` and :func:`at_the_rim`
   then make one shot of a ball that dances on the rim, and drop what never was a ball;
9. :func:`score_at` - the running score.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
    seen: bool = True
    """False: not found by the detector, only a moving spot of the ball's size at the rim."""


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
    seen: bool = True
    size: float = 0.0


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
                      window: int | None = None) -> np.ndarray:
    """Boolean mask: candidates whose reference position is matched (within ``radius``) by
    candidates on at least ``min_frames`` different frames - a fixed thing on the court.

    Give the candidates of one scene only (reference coordinates differ between scenes), in
    time order. Only frames at most ``window`` away count: in a long recording every shot
    passes the same places at the rim, and without it the ball itself would be dropped there.
    """
    n = len(candidates)
    static = np.zeros(n, dtype=bool)
    if n == 0:
        return static
    points = np.array([(c.rx, c.ry) for c in candidates], dtype=float)
    frames = np.array([c.frame for c in candidates])
    if window is None:
        window = int(frames[-1] - frames[0])
    first = np.searchsorted(frames, frames - window, side="left")
    last = np.searchsorted(frames, frames + window, side="right")
    for k, (a, b) in enumerate(zip(first, last, strict=True)):
        near = np.hypot(points[a:b, 0] - points[k, 0], points[a:b, 1] - points[k, 1]) <= radius
        static[k] = len(np.unique(frames[a:b][near])) >= min_frames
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
                                                  number, c.seen, c.size))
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

def fits_hands(size: float, boxes: np.ndarray, share: tuple[float, float]) -> np.ndarray:
    """Which people can hold this ball: a ball of ``size`` pixels is between ``share[0]`` and
    ``share[1]`` of the height of the person who has it (about a tenth to an eighth). Somebody
    much closer to the camera, or further away, only stands there in the picture."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    heights = boxes[:, 3] - boxes[:, 1]
    if size <= 0:
        return np.ones(len(boxes), dtype=bool)
    return (share[0] * heights <= size) & (size <= share[1] * heights)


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
    seen: bool = True
    """False: a moving spot at the rim, not found by the detector (``rim_watch.py``)."""
    size: float = 0.0
    """The larger side of its box, in rim widths."""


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
    fastest: float = 2.5
    """Rim widths per frame: a larger step on the way back to the release is another ball."""
    size_step: float = 1.7
    """So is a ball that is suddenly this many times larger or smaller."""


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
    thrown: int | None = None
    """Frame in which the ball left the shooter's hands, seen or traced back."""
    points: list[Observation] = field(default_factory=list)
    """The flight from the release (or the first point seen) to the decision."""
    net: float | None = None
    """How much the net moved (:func:`net_change`); None when it was not looked at or hidden."""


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


def _same_ball(a: Observation, b: Observation, rules: ShotRules) -> bool:
    """Whether two points that follow each other can be one flight."""
    step = float(np.hypot(b.u - a.u, b.v - a.v))
    if step > rules.fastest * max(1, b.frame - a.frame):
        return False
    small, large = sorted((a.size, b.size))
    if small <= 0 or not (a.seen and b.seen) or b.frame - a.frame > rules.release_gap:
        return True  # the size of a moving spot is only a guess, and a ball may fly far unseen
    return large <= rules.size_step * small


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
    while (i > 0 and points[i - 1].v <= points[i].v + tolerance
           and _same_ball(points[i - 1], points[i], rules)):
        i -= 1
    apex = i
    first = True
    while (i > 0 and points[i - 1].v >= points[i].v - tolerance
           and _same_ball(points[i - 1], points[i], rules)
           and (first or points[i].frame - points[i - 1].frame <= rules.release_gap)):
        i -= 1
        first = False
    if i == apex or points[i].v - points[apex].v < rules.min_rise:
        return None, points[apex]
    # The ball may be dribbled or carried before the shot: the release is the last point of
    # the rising part still in a person's box (the shooter's hands), else its lowest point.
    held = [p for p in points[i:apex] if p.in_person]
    return (held[-1] if held else points[i]), points[apex]


def trace_back(flight: Sequence[Observation], people: Mapping[int, Mapping[int, Sequence[float]]],
               size: float, frames: int, share: tuple[float, float], error: float,
               ) -> tuple[int, int] | None:
    """Who threw a ball that was first seen in the air: ``(frame, person)``, or None.

    ``flight``: the ball in free flight, before it touched anything. It moves evenly sideways
    and falls evenly faster, so a line and a parabola through these points also tell where it
    was before. Going back at most ``frames`` frames, it was thrown by the first person whose
    raised hands (the upper half of the box, or just above it) it comes out of. ``size`` is the
    ball in pixels (see :func:`fits_hands` for ``share``), ``error`` the largest mean distance
    in pixels between the points and the curve, ``people``: frame -> person -> box."""
    if len(flight) < 5 or flight[-1].frame - flight[0].frame < 6:
        return None
    t = np.array([p.frame - flight[0].frame for p in flight], dtype=float)
    side = np.polyfit(t, [p.x for p in flight], 1)
    fall = np.polyfit(t, [p.y for p in flight], 2)
    off = np.hypot(np.polyval(side, t) - [p.x for p in flight],
                   np.polyval(fall, t) - [p.y for p in flight])
    if fall[0] <= 0 or off.mean() > error:
        return None
    for back in range(0, frames + 1):
        x, y = float(np.polyval(side, -back)), float(np.polyval(fall, -back))
        here = people.get(flight[0].frame - back, {})
        able = fits_hands(size, np.array(list(here.values())), share)
        near = [(abs(x - (box[0] + box[2]) / 2), person)
                for (person, box), yes in zip(here.items(), able, strict=True)
                if yes and _in_hands(x, y, box)]
        if near:
            return flight[0].frame - back, min(near)[1]
    return None


def _in_hands(x: float, y: float, box: Sequence[float]) -> bool:
    x0, y0, x1, y1 = box
    height, spare = y1 - y0, 0.08 * (y1 - y0)
    return bool(x0 - spare <= x <= x1 + spare and y0 - spare <= y <= y0 + height / 2)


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


# -- 8: the net ------------------------------------------------------------------------------

@dataclass(frozen=True)
class NetLook:
    """The net on one frame: a small grey picture, always of the same size, and the part of it
    that the ball or a player covers."""

    picture: np.ndarray
    covered: np.ndarray


@dataclass(frozen=True)
class NetRules:
    """When the net has moved; times in frames."""

    moved: float = 0.2
    """A change of at least this share of the net's own contrast: something went through it."""
    before: int = 15
    """Frames before the ball arrives that show the net at rest."""
    wait: int = 4
    """Frames after the ball passed rim height until the net is looked at: it has left by then."""
    after: int = 24
    """Frames looked at."""
    visible: float = 0.5
    """Share of the net that must be uncovered on both."""


def net_change(looks: Mapping[int, NetLook], arrival: int, passed: int, rules: NetRules,
               ) -> float | None:
    """How much the net changed between the moment before the ball arrived (frame ``arrival``)
    and the moment after it passed rim height (frame ``passed``): the largest mean difference
    in grey levels as a share of the net's contrast. None when the net was not seen."""
    first = passed + rules.wait
    curve = net_curve(looks, arrival, first, first + rules.after - 1, rules)
    changes = sorted(change for change in curve if change is not None)
    # The second largest: one bad frame is no movement.
    return changes[-2] if len(changes) >= 3 else None


def net_curve(looks: Mapping[int, NetLook], arrival: int, first: int, last: int, rules: NetRules,
              ) -> list[float | None]:
    """The change of the net on every frame from ``first`` to ``last``, against its picture in
    the moment before ``arrival``; None where it was covered."""
    rest = [looks[f] for f in range(arrival - rules.before, arrival) if f in looks]
    empty: list[float | None] = [None] * (last - first + 1)
    if len(rest) < 3:
        return empty
    pictures = np.ma.array([look.picture for look in rest], mask=[look.covered for look in rest],
                           dtype=float)
    usual = np.ma.median(pictures, axis=0)
    hidden = np.ma.getmaskarray(usual)
    contrast = 0.0 if hidden.all() else float(usual.std())
    if contrast < 1.0:
        return empty
    for k in range(len(empty)):
        look = looks.get(first + k)
        if look is not None and (free := ~(hidden | look.covered)).mean() >= rules.visible:
            empty[k] = float(np.abs(look.picture[free] - usual.data[free]).mean()) / contrast
    return empty


NET_MOVED = "the net moved"


def settle(shot: Shot, change: float | None, rules: NetRules) -> None:
    """Let the net decide. The path says where the ball was in the picture, not how far away:
    a ball that falls in front of the rim crosses it too, and one that swings the net to the
    side comes out beside it. A net that moved was hit from inside, one that did not was not."""
    shot.net = change
    if change is None:
        return
    if change >= rules.moved:
        if shot.result != MADE and (shot.cross_u is None or -1.0 <= shot.cross_u <= 2.0):
            shot.result, shot.reason = MADE, NET_MOVED + _after_bounce(shot)
    elif shot.result == MADE:
        shot.result, shot.reason = MISSED, "fell in front of or behind the net, which did not move"
    elif shot.result == UNCLEAR:
        shot.result, shot.reason = MISSED, "the net did not move" + _after_bounce(shot)


def join_attempts(shots: Sequence[Shot], gap: int) -> list[Shot]:
    """A ball that dances on the rim comes down to it more than once. Shots that begin at most
    ``gap`` frames after the one before was decided are one attempt: made if any part of it was
    made, else as its last part ended. Numbered from 1."""
    joined: list[Shot] = []
    for shot in shots:
        before = joined[-1] if joined else None
        if before is None or before.scene != shot.scene or shot.arrival - before.decided > gap:
            joined.append(shot)
            continue
        if before.result != MADE:
            before.result, before.reason = shot.result, shot.reason
            before.cross_u, before.cross_frame = shot.cross_u, shot.cross_frame
            before.net = shot.net
            if "bounce" not in before.reason:
                before.reason += ", after a bounce"
            known = {p.frame for p in before.points}
            before.points = sorted([*before.points, *(p for p in shot.points
                                                      if p.frame not in known)],
                                   key=lambda p: p.frame)
            before.decided = shot.decided
    for number, shot in enumerate(joined, start=1):
        shot.number = number
    return joined


def at_the_rim(shot: Shot, largest: float) -> bool:
    """Not a shot: moving spots that the detector never took for a ball (somebody walking behind
    the backboard), unless the net moved; and a ball that is wider than ``largest`` rim widths
    where it crosses rim height, so close to the camera that it only passes the rim in the
    picture. Call it after :func:`settle`."""
    return (shot.points[-1].size <= largest
            and (shot.reason.startswith(NET_MOVED) or any(p.seen for p in shot.points)
                 or (shot.result == MADE and shot.net is not None)))


def _after_bounce(shot: Shot) -> str:
    return ", after a bounce" if "bounce" in shot.reason else ""


# -- 9: score ----------------------------------------------------------------------------------

def score_at(shots: Sequence[Shot], frame: int) -> dict[str, int]:
    """Shots decided up to ``frame``: ``{"shots", "made", "missed", "unclear"}``."""
    done = [s for s in shots if s.decided <= frame]
    counts = {result: sum(s.result == result for s in done) for result in RESULTS}
    return {"shots": len(done), **counts}


def percentage(made: int, missed: int) -> float | None:
    """Made as a share of the decided shots (made + missed), in percent; None without any."""
    return None if made + missed == 0 else round(100.0 * made / (made + missed), 1)


def whole_percentage(made: int, missed: int) -> int | None:
    """The same as a whole number, halves up (5 of 8 is 63), as on the shot log page."""
    return None if made + missed == 0 else int(100 * made / (made + missed) + 0.5)
