"""One record per customer: when they joined the line, how long they waited, how long they stood
at the counter - the model-free part of the queue manager.

``logic.py`` counts people and follows nobody, which is all a dense line allows. Where the camera
looks down on a counter and people stand apart, each person can be followed, and this file turns
the tracks of a recording into **visits**. It works on the finished recording, so it may look
ahead: a track is repaired with what happens after it as well as before.

The steps, in order (:func:`find_visits`):

1. :func:`split_track` - a tracker that swaps two people while one hides the other goes on with
   the wrong person. The appearance vectors on both sides of the swap differ: cut there.
2. :func:`link_tracks` - someone hidden for a moment comes back with a new id. Join two pieces
   when the second starts soon after the first ends, close by, and looks the same.
3. :func:`find_staff` - whoever stands behind the counter, stays at it far longer than a customer
   would, or looks like one of those, is not a customer.
4. :func:`visits_of` - a stay in the service zone is a visit. Going back from its start, the
   customer *joined* at the first moment they stood still in the lane.
5. :func:`suggest_returns` - a later visit by someone who looks like an earlier customer. It is a
   suggestion for the operator to confirm, never a fact: people dress alike.

Points are pixels, times are seconds of the recording, appearance vectors have unit length.
Everything is unit-tested on synthetic tracks (``tests/test_queue_visits.py``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from logic import inside_polygon

LINE, COUNTER, SIDE, STAFF, OUT = "line", "counter", "side", "staff", "out"


@dataclass(frozen=True)
class VisitRules:
    """Thresholds. Distances are in body heights, so they do not depend on the picture size."""

    __pydantic_config__ = {"extra": "forbid"}  # a misspelt key in config.yaml is an error

    min_counter_seconds: float = 4.0
    """A shorter stay at the counter is somebody walking past."""
    merge_seconds: float = 10.0
    """Stepping away from the counter for less than this does not end the stay."""
    still_speed: float = 0.12
    still_seconds: float = 1.5
    """Standing: slower than this many body heights per second, for at least this long."""
    max_counter_seconds: float = 240.0
    """Nobody is served this long: a longer stay is a member of staff."""
    side_seconds: float = 5.0
    """Time at the side table that counts."""
    split_similarity: float = 0.35
    """Cut a track where the appearance before and after is less alike than this."""
    link_similarity: float = 0.6
    link_seconds: float = 8.0
    link_distance: float = 0.6
    """Join two pieces at most this far apart in looks, time and place."""
    inside_similarity: float = 0.3
    """The same for a piece that starts in the lane or at the counter where another one stopped:
    nobody appears or vanishes there, so the looks (half hidden) may differ more."""
    staff_similarity: float = 0.72
    """A track this much like a known member of staff is that person."""
    return_similarity: float = 0.88
    """A visit this much like an earlier one is shown as "came back? please check"."""


PER_LOOK = ("look_t", "look", "sample")


@dataclass
class Track:
    """One person followed for a while."""

    t: np.ndarray
    """``(n,)`` seconds, increasing."""
    box: np.ndarray
    """``(n, 4)`` x0, y0, x1, y1."""
    look_t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    look: np.ndarray = field(default_factory=lambda: np.zeros((0, 1)))
    """``(m, d)`` unit appearance vectors, taken at ``look_t``."""
    sample: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    """``(m,)`` number of the picture each of them came from, for the caller."""

    def cut(self, start: float, stop: float) -> Track:
        """The part with ``start <= t < stop``."""
        keep, seen = [(times >= start) & (times < stop) for times in (self.t, self.look_t)]
        return Track(self.t[keep], self.box[keep],
                     *(getattr(self, name)[seen] for name in PER_LOOK))

    def mean_look(self) -> np.ndarray | None:
        return mean_vector(self.look)


@dataclass
class Visit:
    """One customer, once."""

    track: Track
    joined: float
    started: float
    ended: float
    side: tuple[float, float] | None = None
    """First and last moment at the side table."""
    joined_unseen: bool = False
    """Already in the line, or at the counter, when the recording (or the track) began."""
    cut: bool = False
    """The recording stopped while this customer was at the counter."""
    returns: int | None = None
    """Index of the earlier visit that looks like the same person."""
    similarity: float | None = None

    @property
    def waited(self) -> float:
        return self.started - self.joined

    @property
    def served(self) -> float:
        return self.ended - self.started


@dataclass(frozen=True)
class Areas:
    """Floor polygons in pixels. ``side`` and ``staff`` may be left out."""

    line: np.ndarray
    counter: np.ndarray
    side: np.ndarray | None = None
    staff: np.ndarray | None = None
    height: float = float("inf")
    """Height of the picture: feet below its edge count as on the edge."""

    def where(self, points: np.ndarray) -> np.ndarray:
        """Name of the area under each point; where two overlap the counter wins, then staff."""
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        result = np.full(len(points), OUT, dtype=object)
        for name, polygon in ((LINE, self.line), (SIDE, self.side), (STAFF, self.staff),
                              (COUNTER, self.counter)):
            if polygon is not None:
                result[inside_polygon(points, polygon)] = name
        return result


# --- small helpers ---------------------------------------------------------------------------


def mean_vector(vectors: np.ndarray) -> np.ndarray | None:
    """Unit mean of unit vectors; ``None`` when there are none."""
    if len(vectors) == 0:
        return None
    mean = np.mean(vectors, axis=0)
    norm = float(np.linalg.norm(mean))
    return mean / norm if norm > 0 else None


def alike(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    """Cosine of two unit vectors, ``None`` when one is missing."""
    return None if a is None or b is None else float(np.dot(a, b))


def rolling(values: np.ndarray, times: np.ndarray, seconds: float, quantile: float) -> np.ndarray:
    """Quantile of ``values`` over the samples up to ``seconds`` before and after each one."""
    values = np.asarray(values, dtype=float)
    step = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
    reach, n = max(1, round(seconds / step)), len(values)
    result = np.empty(n)
    if n > 2 * reach:
        windows = np.lib.stride_tricks.sliding_window_view(values, 2 * reach + 1)
        result[reach:n - reach] = np.quantile(windows, quantile, axis=1)
    for k in range(n):  # near the ends the window is shorter
        if k < reach or k >= n - reach:
            result[k] = np.quantile(values[max(0, k - reach):k + reach + 1], quantile)
    return result


def heights(track: Track) -> np.ndarray:
    """Body height at each moment: the tall end of the boxes 1.5 s either side, because a box is
    shorter while somebody hides the legs."""
    return rolling(track.box[:, 3] - track.box[:, 1], track.t, 1.5, 0.7)


def feet(track: Track, picture_height: float = float("inf")) -> np.ndarray:
    """Where the person stands: middle of the box, one body height below its top, smoothed."""
    x = rolling((track.box[:, 0] + track.box[:, 2]) / 2, track.t, 0.7, 0.5)
    y = np.maximum(track.box[:, 3], track.box[:, 1] + heights(track))
    return np.column_stack([x, np.minimum(rolling(y, track.t, 0.7, 0.5), picture_height - 1)])


def speeds(track: Track, points: np.ndarray) -> np.ndarray:
    """Body heights per second, measured over the last second (infinite for the first one)."""
    before = np.searchsorted(track.t, track.t - 1.0 + 1e-6, side="right") - 1
    moved = np.linalg.norm(points - points[np.maximum(before, 0)], axis=1)
    elapsed = track.t - track.t[np.maximum(before, 0)]
    speed = moved / np.maximum(elapsed, 1e-6) / np.maximum(heights(track), 1.0)
    return np.where((before < 0) | (elapsed < 0.5), np.inf, speed)


def stays(inside: np.ndarray, times: np.ndarray, gap: float) -> list[tuple[int, int, float]]:
    """Runs of true samples, joined over breaks shorter than ``gap`` seconds.

    Returns ``(first index, last index, seconds actually inside)`` for each.
    """
    if len(times) == 0:
        return []
    step = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
    result: list[list] = []
    for index in np.flatnonzero(inside):
        if result and times[index] - times[result[-1][1]] < max(gap, step * 1.5):
            result[-1][1] = int(index)
            result[-1][2] += step
        else:
            result.append([int(index), int(index), step])
    return [(a, b, seconds) for a, b, seconds in result]


# --- repairing the tracks --------------------------------------------------------------------


def split_track(track: Track, rules: VisitRules, looks: int = 5) -> list[Track]:
    """Cut a track where it goes on with somebody else.

    At every moment the mean of the last ``looks`` appearance vectors is compared with the mean of
    the next ones; the track is cut at the lowest point of each stretch under
    ``split_similarity``. Two on each side are the least that says anything.
    """
    n = len(track.look_t)
    scores = np.ones(n)
    for k in range(2, n - 1):
        score = alike(mean_vector(track.look[max(0, k - looks):k]),
                      mean_vector(track.look[k:k + looks]))
        scores[k] = 1.0 if score is None else score
    cuts = []
    k = 0
    while k < n:
        if scores[k] >= rules.split_similarity:
            k += 1
            continue
        end = k
        while end < n and scores[end] < rules.split_similarity:
            end += 1
        lowest = k + int(np.argmin(scores[k:end]))
        cuts.append(float((track.look_t[lowest - 1] + track.look_t[lowest]) / 2))
        k = end
    edges = [-np.inf, *cuts, np.inf]
    pieces = [track.cut(a, b) for a, b in zip(edges, edges[1:], strict=False)]
    return [piece for piece in pieces if len(piece.t)]


def link_tracks(tracks: Sequence[Track], areas: Areas, rules: VisitRules,
                looks: int = 5) -> list[Track]:
    """Join pieces of the same person, best match first; each end is used once.

    The second piece may start up to a second before the first one ends (two boxes on one
    person for a moment); the overlap is dropped.
    """
    ordered = sorted(tracks, key=lambda track: track.t[0])
    places = [feet(track, areas.height) for track in ordered]
    tall = [heights(track) for track in ordered]
    starts_inside = [areas.where(place[:1])[0] in (LINE, COUNTER) for place in places]
    ends_inside = [areas.where(place[-1:])[0] in (LINE, COUNTER) for place in places]
    begins = np.array([track.t[0] for track in ordered])
    candidates = []
    for a, first in enumerate(ordered):
        for b in range(int(np.searchsorted(begins, first.t[-1] - 1.0)),
                       int(np.searchsorted(begins, first.t[-1] + rules.link_seconds))):
            second = ordered[b]
            if b == a or second.t[0] <= first.t[0] or second.t[-1] <= first.t[-1]:
                continue
            size = max(float(tall[a][-1]), float(tall[b][0]), 1.0)
            away = float(np.linalg.norm(places[b][0] - places[a][-1])) / size
            look = alike(mean_vector(first.look[-looks:]), mean_vector(second.look[:looks]))
            least = rules.inside_similarity if ends_inside[a] and starts_inside[b] \
                else rules.link_similarity
            if away <= rules.link_distance and look is not None and look >= least:
                gap = abs(float(second.t[0] - first.t[-1]))
                candidates.append((1 - look + 0.02 * gap + 0.2 * away, a, b))
    following: dict[int, int] = {}
    preceded: set[int] = set()
    for _, a, b in sorted(candidates):
        if a not in following and b not in preceded:
            following[a] = b
            preceded.add(b)
    result = []
    for start in range(len(ordered)):
        if start in preceded:
            continue
        chain = [ordered[start]]
        index = start
        while index in following:
            index = following[index]
            chain.append(ordered[index].cut(float(chain[-1].t[-1]) + 1e-6, np.inf))
        result.append(Track(*(np.concatenate([getattr(part, name) for part in chain])
                              for name in ("t", "box", *PER_LOOK))))
    return result


# --- who is who ------------------------------------------------------------------------------


def find_staff(tracks: Sequence[Track], areas: Areas, rules: VisitRules) -> list[bool]:
    """Which tracks are members of staff (see the module text, step 3)."""
    staff = []
    for track in tracks:
        place = areas.where(feet(track, areas.height))
        longest = max((track.t[b] - track.t[a] for a, b, _ in
                       stays(place == COUNTER, track.t, rules.merge_seconds)), default=0.0)
        staff.append(bool(np.mean(place == STAFF) > 0.5) or longest > rules.max_counter_seconds)
    looks = [track.mean_look() if len(track.look) >= 5 else None for track in tracks]
    for _ in range(2):  # the second round knows them from more sides
        known = [look for look, member in zip(looks, staff, strict=True) if member]
        staff = [member or any((alike(look, other) or 0.0) >= rules.staff_similarity
                               for other in known)
                 for look, member in zip(looks, staff, strict=True)]
    return staff


def visits_of(track: Track, areas: Areas, rules: VisitRules, start: float,
              stop: float) -> list[Visit]:
    """The visits in one customer's track; the recording runs from ``start`` to ``stop``."""
    points = feet(track, areas.height)
    place = areas.where(points)
    speed = speeds(track, points)
    result: list[Visit] = []
    for first, last, inside in stays(place == COUNTER, track.t, rules.merge_seconds):
        if inside < rules.min_counter_seconds:
            continue
        floor = 0 if not result else int(np.searchsorted(track.t, result[-1].ended,
                                                         side="right"))
        back = first
        while back > floor and _in_line(place, track.t, back - 1, floor):
            back -= 1
        still = (place == LINE) & (speed < rules.still_speed)
        still[:back] = still[first:] = False
        standing = [a for a, _, seconds in stays(still, track.t, 0.0)
                    if seconds >= rules.still_seconds]
        joined = float(track.t[first])
        if standing and track.t[first] - track.t[standing[0]] > 2.0:
            joined = max(float(track.t[back]), float(track.t[standing[0]]) - 1.0)
        after = [(a, b) for a, b, seconds in
                 stays((place == SIDE) & (track.t > track.t[last]), track.t, 30.0)
                 if seconds >= rules.side_seconds]
        result.append(Visit(
            track=track, joined=joined, started=float(track.t[first]),
            ended=float(track.t[last]),
            side=(float(track.t[after[0][0]]), float(track.t[after[-1][1]])) if after else None,
            joined_unseen=joined <= start + 1.0,
            cut=float(track.t[last]) >= stop - 1.0))
    return result


def _in_line(place: np.ndarray, times: np.ndarray, index: int, floor: int) -> bool:
    """In the lane at ``index``, or back in it within 1.5 s before: a step aside is no exit."""
    if place[index] in (LINE, COUNTER):
        return True
    near = (times[floor:index] >= times[index] - 1.5)
    return bool(np.any(place[floor:index][near] == LINE))


def suggest_returns(visits: Sequence[Visit], rules: VisitRules) -> None:
    """Fill in ``returns`` and ``similarity``: the most alike visit that had ended before."""
    looks = [visit.track.cut(visit.joined - 2, visit.ended + 2).mean_look() for visit in visits]
    for index, visit in enumerate(visits):
        scores = [(alike(looks[index], looks[k]) or 0.0, k) for k in range(index)
                  if visits[k].ended < visit.joined]
        if scores and max(scores)[0] >= rules.return_similarity:
            visit.similarity, visit.returns = max(scores)


def _plain_feet(track: Track, areas: Areas) -> np.ndarray:
    """Middle of the lower edge of every box, inside the picture."""
    return np.column_stack([(track.box[:, 0] + track.box[:, 2]) / 2,
                            np.minimum(track.box[:, 3], areas.height - 1)])


def find_visits(recordings: Sequence[tuple[Sequence[Track], float, float]], areas: Areas,
                rules: VisitRules) -> list[Visit]:
    """All visits, in the order the customers joined.

    ``recordings`` are the stretches between two breaks, each ``(tracks, start, stop)``. Nobody
    is followed over a break, but staff seen in one stretch are recognised in the others.
    """
    people: list[Track] = []
    spans: list[tuple[float, float]] = []
    for tracks, start, stop in recordings:
        near = [track for track in tracks if np.any(areas.where(_plain_feet(track, areas)) != OUT)]
        pieces = [piece for track in near for piece in split_track(track, rules)]
        linked = link_tracks(pieces, areas, rules)
        people += linked
        spans += [(start, stop)] * len(linked)
    staff = find_staff(people, areas, rules)
    visits = [visit for person, member, span in zip(people, staff, spans, strict=True)
              if not member for visit in visits_of(person, areas, rules, *span)]
    visits.sort(key=lambda visit: (visit.joined, visit.started))
    suggest_returns(visits, rules)
    return visits
