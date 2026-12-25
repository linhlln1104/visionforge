"""From detections to players, on a pitch that is seen whole. Numpy and one matching from scipy.

ByteTrack follows boxes in the picture: it loses a person when two of them overlap or a small one
far away is missed for a moment, and the same player comes back under a new number. When the
camera sees the whole pitch more is known. Everybody has a place in metres and a speed, nobody
leaves, and the number of people is given.

1. :class:`PitchTracker` - follows people on the ground, from :class:`Feet` and shirt colours. It
   notes when two people could as well be the other way round;
2. :func:`stretches` - one number while it followed somebody of one team, cut where the place
   jumps further than anybody can run;
3. :func:`players` - which stretch goes on in which. All ends and beginnings are matched at once,
   so that the whole match costs least: a near and quick return is cheap, a far or late one dear;
4. :func:`crossings` - the doubts of step 1 that are left, for a person to look at.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

WALK = 1.6
"""Metres per second: how fast the likely distance grows with the length of a gap."""
RUN = 9.5
"""Metres per second nobody in an amateur match exceeds for long."""
OVERLAP = 0.6
"""Seconds for which somebody may be found twice when one number takes over from another."""
KIND = 3.0
"""Price of going on as another kind of person: a grey shirt far away may look black."""
OTHER = 2.0
"""Price of going on under another number, where the tracker itself saw a new person."""
STRANGE = 30.0
"""Lab units from the usual shirt colour of a stretch: that is somebody else's shirt."""


@dataclass(frozen=True)
class Stretch:
    """One tracker number while it followed one person."""

    track: int
    kind: str
    """``A``, ``B``, ``keeper A``, ``keeper B``, ``official``, or empty for anybody else."""
    frames: np.ndarray
    """Frame numbers on which the person was found, rising."""
    boxes: np.ndarray
    """``(N, 4)`` pixels."""
    floor: np.ndarray
    """``(N, 2)`` metres."""
    colour: np.ndarray | None = None
    """Median shirt colour (Lab, lightness scaled), if there was one."""


class PitchTracker:
    """Follows people on the ground instead of in the picture.

    Every person has a place and a speed in metres (a Kalman filter). A new frame is matched with
    everybody at once: how far a detection is from where the person should be, measured against
    how exact places are in that part of the picture, plus how different the shirt colour is. So
    two players of different teams who cross keep their numbers, which overlap of boxes alone
    does not manage. Somebody who is not found is carried on for ``keep`` seconds.
    """

    PUSH = 4.5
    """Metres per square second: how sharply people start, stop and turn."""
    COLOUR = 8.0
    """Lab units by which one shirt differs from picture to picture."""
    CLOSE = 4.0
    """A match that is less than this better than its opposite is a doubt."""

    def __init__(self, fps: float, *, start: float = 0.4, keep: float = 1.0, gate: float = 16.0,
                 confirm: int = 3) -> None:
        self.fps, self.start, self.gate, self.confirm = fps, start, gate, confirm
        self.keep = keep
        self.doubts: list[tuple[int, int, int, float]] = []
        """``(frame, one, other, margin)``: moments at which these two numbers could as well have
        been the other way round. ``margin`` is how much dearer that would have been."""
        self._people: list[_Person] = []
        self._next = 0
        self._last: int | None = None

    def update(self, index: int, floor: np.ndarray, spread: np.ndarray, confidence: np.ndarray,
               colours: Sequence[np.ndarray | None]) -> list[int]:
        """The number of the person on every detection of frame ``index``; -1 for one that is not
        followed yet. ``floor`` is ``(N, 2)`` metres, ``spread`` its covariances."""
        from scipy.optimize import linear_sum_assignment

        dt = (index - self._last) / self.fps if self._last is not None else 1 / self.fps
        self._last = index
        for person in self._people:
            person.forward(dt, self.PUSH)
        ids = [-1] * len(floor)
        if len(floor) and self._people:
            cost = np.array([[person.price(z, r, c, self.COLOUR) for z, r, c in
                              zip(floor, spread, colours, strict=True)]
                             for person in self._people])
            out = cost > self.gate
            rows, cols = linear_sum_assignment(np.where(out, 1e3, cost))
            self._doubt(cost, {int(i): int(j) for i, j in zip(rows, cols, strict=True)
                               if not out[i, j]}, index)
            for i, j in zip(rows, cols, strict=True):
                if not out[i, j]:
                    self._people[i].see(floor[j], spread[j], colours[j], index)
                    ids[j] = self._people[i].number
        for j, known in enumerate(ids):
            if known == -1 and confidence[j] >= self.start:
                self._people.append(_Person(floor[j], spread[j], colours[j], index, self._next))
                ids[j] = self._next
                self._next += 1
        # A beginner must be seen on the next frames too; everybody else may be hidden a while.
        self._people = [p for p in self._people if p.seen == index
                        or (p.count >= self.confirm and index - p.seen <= self.keep * self.fps)]
        return ids

    def _doubt(self, cost: np.ndarray, taken: dict[int, int], index: int) -> None:
        """Note the pairs of people for whom the match was close. Somebody who is hidden behind
        another counts too: which of the two is still seen is the same question."""
        for i, a in taken.items():
            for j in range(len(cost)):
                b = taken.get(j)
                if j == i or self._people[j].count < self.confirm or (b is not None and j < i):
                    continue
                now = cost[i, a] + (cost[j, b] if b is not None else 0)
                turned = cost[j, a] + (cost[i, b] if b is not None else 0)
                if turned - now < self.CLOSE:
                    self.doubts.append((index, self._people[i].number, self._people[j].number,
                                        round(float(turned - now), 2)))


class _Person:
    CAP = 9.0

    def __init__(self, place: np.ndarray, spread: np.ndarray, colour: np.ndarray | None,
                 index: int, number: int) -> None:
        self.state = np.array([*place, 0.0, 0.0])
        self.wrong = np.diag([0.0, 0.0, 9.0, 9.0])
        self.wrong[:2, :2] = spread
        self.colour, self.seen, self.number, self.count = colour, index, number, 1

    def forward(self, dt: float, push: float) -> None:
        move = np.eye(4)
        move[0, 2] = move[1, 3] = dt
        kick = np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]]) * push ** 2
        self.state = move @ self.state
        self.wrong = move @ self.wrong @ move.T + np.kron(kick, np.eye(2))

    def price(self, place: np.ndarray, spread: np.ndarray, colour: np.ndarray | None,
              shade: float) -> float:
        gap = place - self.state[:2]
        total = self.wrong[:2, :2] + spread
        far = float(gap @ np.linalg.solve(total, gap))
        if colour is not None and self.colour is not None:
            far += min(self.CAP, float(np.sum((colour - self.colour) ** 2)) / shade ** 2)
        return far

    def see(self, place: np.ndarray, spread: np.ndarray, colour: np.ndarray | None,
            index: int) -> None:
        gain = self.wrong[:, :2] @ np.linalg.inv(self.wrong[:2, :2] + spread)
        self.state = self.state + gain @ (place - self.state[:2])
        self.wrong = self.wrong - gain @ self.wrong[:2]
        if colour is not None:
            self.colour = colour if self.colour is None else 0.9 * self.colour + 0.1 * colour
        self.seen, self.count = index, self.count + 1


def doubles(boxes: np.ndarray, confidence: np.ndarray,
            colours: Sequence[np.ndarray | None]) -> np.ndarray:
    """Which boxes to keep: the weaker of two on one person goes. They share the head and the
    shirt colour, and one lies in the other; a player hidden behind a team mate shows a head of
    their own."""
    keep = np.ones(len(boxes), dtype=bool)
    area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    order = np.argsort(-confidence, kind="stable")
    for n, i in enumerate(order):
        for j in order[n + 1:]:
            if not (keep[i] and keep[j]):
                continue
            low, high = np.maximum(boxes[i, :2], boxes[j, :2]), np.minimum(boxes[i, 2:],
                                                                           boxes[j, 2:])
            shared = float(np.prod(np.clip(high - low, 0, None)))
            tall = max(boxes[i, 3] - boxes[i, 1], boxes[j, 3] - boxes[j, 1])
            if shared < 0.75 * min(area[i], area[j]) \
                    or abs(boxes[i, 1] - boxes[j, 1]) > 0.12 * tall:
                continue
            a, b = colours[i], colours[j]
            keep[j] = not (a is None or b is None or np.linalg.norm(a - b) < 12)
    return keep


class Feet:
    """Where the feet of every box are, also when somebody stands in front of them.

    A player behind another is found down to the waist only, and on the pitch that looks like
    several metres further away. How tall people are in each part of the picture is learned from
    those who stand free; a box whose lower edge is covered by a nearer one is then measured from
    the head down.
    """

    ENOUGH = 60
    KEEP = 4000

    def __init__(self, width: int, height: int) -> None:
        self.size = np.array([width, height], dtype=float)
        self._seen: list[np.ndarray] = []
        self._fit: np.ndarray | None = None
        self._count, self._due = 0, self.ENOUGH

    def _terms(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x, y = x / self.size[0] - 0.5, y / self.size[1]
        return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)

    @staticmethod
    def covered(boxes: np.ndarray) -> np.ndarray:
        """Whose lower edge lies inside the box of somebody nearer to the camera."""
        x0, y0, x1, y1 = boxes.T
        across = np.minimum(x1[:, None], x1) - np.maximum(x0[:, None], x0)
        inside = (y0 < y1[:, None]) & (y1 > y1[:, None] + 1)
        return ((across > 0.35 * (x1 - x0)[:, None]) & inside).any(axis=1)

    def __call__(self, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixels of the feet ``(N, 2)`` and by how many each may be wrong, across and down."""
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        x0, y0, x1, y1 = boxes.T
        x, y, tall = (x0 + x1) / 2, y1.copy(), y1 - y0
        sigma = np.stack([1 + 0.12 * (x1 - x0), 1 + 0.05 * tall], axis=1)
        hidden = self.covered(boxes)
        free = ~hidden & (x0 > 2) & (x1 < self.size[0] - 2) & (y1 < self.size[1] - 2)
        self._seen += list(np.stack([x, y, tall], axis=1)[free])
        self._count += int(free.sum())
        if self._count >= self._due:  # at once, then ever more rarely
            self._due = self._count * 1.5
            self._learn()
        if self._fit is not None and hidden.any():
            # The height depends on where the feet are, and the feet on the height: three rounds.
            for _ in range(3):
                usual = np.clip(self._terms(x, y) @ self._fit, 4, None)
                y = np.where(hidden, np.maximum(y1, y0 + usual), y)
            sigma[hidden, 1] = 1 + 0.1 * usual[hidden]
        return np.stack([x, y], axis=1), sigma

    def _learn(self) -> None:
        """Least squares, twice: the second time without people who bend, sit or lie."""
        self._seen = self._seen[-self.KEEP:]
        x, y, tall = np.array(self._seen).T
        terms, good = self._terms(x, y), np.ones(len(x), dtype=bool)
        for _ in range(3):
            fit = np.linalg.lstsq(terms[good], tall[good], rcond=None)[0]
            off = np.abs(tall / np.clip(terms @ fit, 1, None) - 1)
            good = off < 0.25
            if good.sum() < self.ENOUGH // 2:
                return
        self._fit = fit


def jumps(frames: np.ndarray, floor: np.ndarray, fps: float, slack: np.ndarray) -> np.ndarray:
    """Positions ``k`` where the step from ``k - 1`` to ``k`` is further than a person can run.
    ``slack`` are the metres by which each place may be wrong."""
    step = np.hypot(*np.diff(floor, axis=0).T)
    allowed = RUN * np.diff(frames) / fps + slack[1:] + slack[:-1]
    return np.flatnonzero(step > allowed) + 1


def stretches(rows: Sequence[tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray | None]],
              fps: float, grain: Callable[[np.ndarray], np.ndarray], least: float,
              kind: Callable[[int, list[np.ndarray]], str]) -> list[Stretch]:
    """Rows ``(frame, track, team, box, floor, colour)`` to stretches, in the order they begin.
    ``grain`` gives the metres per pixel at the feet, ``kind`` says who somebody of this team in
    these shirt colours is. A stretch shorter than ``least`` seconds is dropped."""
    found: list[list] = []
    latest: dict[int, list] = {}
    for row in rows:
        own = latest.get(row[1])
        if own is None or own[-1][2] != row[2]:  # a new number, or it went to the other team
            own = latest[row[1]] = []
            found.append(own)
        own.append(row)
    pieces = []
    for own in found:
        track, team = own[0][1:3]
        frames = np.array([row[0] for row in own])
        boxes = np.array([row[3] for row in own], dtype=float)
        floor = np.array([row[4] for row in own], dtype=float)
        feet = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], axis=1)
        cuts = jumps(frames, floor, fps, 0.5 + 3 * grain(feet))
        for a, b in zip([0, *cuts], [*cuts, len(own)], strict=True):
            if frames[b - 1] - frames[a] < least * fps:
                continue
            a, b = _trim([row[5] for row in own[a:b]], a)
            if frames[b - 1] - frames[a] < least * fps:
                continue
            colours = [row[5] for row in own[a:b] if row[5] is not None]
            pieces.append(Stretch(track, kind(team, colours), frames[a:b], boxes[a:b], floor[a:b],
                                  np.median(colours, axis=0) if colours else None))
    return sorted(pieces, key=lambda p: (int(p.frames[0]), p.track))


def _trim(colours: list[np.ndarray | None], start: int) -> tuple[int, int]:
    """First and last position without the beginning and the end in a strange shirt: there the
    number had gone over to somebody else already."""
    known = [c for c in colours if c is not None]
    if not known:
        return start, start + len(colours)
    usual = np.median(known, axis=0)
    own = [k for k, c in enumerate(colours)
           if c is not None and np.linalg.norm(c - usual) < STRANGE]
    return (start + own[0], start + own[-1] + 1) if own else (start, start + len(colours))


def velocity(piece: Stretch, last: bool, fps: float, seconds: float = 0.6) -> np.ndarray:
    """Metres per second at the end (or the beginning) of a stretch."""
    count = max(2, round(seconds * fps))
    part = slice(-count, None) if last else slice(None, count)
    t, xy = piece.frames[part] / fps, piece.floor[part]
    if len(t) < 3 or t[-1] - t[0] < 0.2:
        return np.zeros(2)
    speed = np.polyfit(t, xy, 1)[0]
    fast = float(np.hypot(*speed))
    return speed * min(1.0, RUN / fast) if fast > 0 else speed


def step_cost(one: Stretch, two: Stretch, fps: float, wrong: float = 1.0) -> float:
    """How unlikely it is that ``one`` goes on as ``two``: 0 for a return at once to the expected
    place, growing with the distance from there (measured against how far it can be after such a
    gap), with the gap and with the difference in shirt colour. Infinite when impossible. The two
    may overlap for a moment, when somebody was found twice, if they are at the same place."""
    gap = (two.frames[0] - one.frames[-1]) / fps
    if gap <= 0:
        if gap < -OVERLAP or two.frames[-1] <= one.frames[-1] or two.frames[0] <= one.frames[0]:
            return np.inf
        k = min(np.searchsorted(one.frames, two.frames[0]), len(one.frames) - 1)
        away, spread, late = float(np.hypot(*(two.floor[0] - one.floor[k]))), wrong, 1.0
    else:
        a, b = one.floor[-1], two.floor[0]
        if np.hypot(*(b - a)) > RUN * gap + 6 * wrong:
            return np.inf
        # Both are carried to the middle of the gap; nobody keeps the same speed for long.
        half = min(gap, 1.0) / 2
        missed = (b - velocity(two, False, fps) * half) - (a + velocity(one, True, fps) * half)
        away = min(float(np.hypot(*missed)), float(np.hypot(*(b - a))))
        spread, late = float(np.hypot(wrong, WALK * gap)), 0.1 * gap
    cost = away ** 2 / (2 * spread ** 2) + 2 * np.log(spread / wrong) + late
    cost += KIND * (one.kind != two.kind) + OTHER * (one.track != two.track)
    if one.colour is not None and two.colour is not None:
        cost += (float(np.linalg.norm(one.colour - two.colour)) / 15) ** 2
    return float(cost)


def match(pieces: Sequence[tuple[Stretch, Stretch]], allowed: Callable[[int, int], bool],
          fps: float, limit: float, people: int | None = None, drop: Sequence[float] = (),
          span: tuple[int, int] = (0, 0)) -> tuple[list[tuple[int, int, float]], set[int]]:
    """The cheapest way to let pieces go on in each other: ``(end, begin, cost)``, every end and
    beginning used once at most and nothing dearer than ``limit``. A piece is given by its first
    and last stretch.

    With ``people`` the pieces must form that many persons at most, each followed through the
    whole ``span`` of frames as far as possible; what fits into none of them is left out, at the
    price ``drop``. Returns the joins and the pieces left out.
    """
    from scipy.optimize import linear_sum_assignment

    n = len(pieces)
    extra = n if people is None else people
    # Rows: the ends of the pieces, then the persons before they are first seen. Columns: the
    # beginnings, then the persons after they were last seen. A piece matched with itself is out.
    cost = np.full((n + extra, n + extra), 1e6)
    cost[n:, n:] = 0 if people is None else limit
    for i, (_, last) in enumerate(pieces):
        cost[i, n:] = limit if people is None else _waiting((span[1] - last.frames[-1]) / fps)
        for j, (first, _) in enumerate(pieces):
            if i != j and allowed(i, j):
                price = step_cost(last, first, fps)
                if price < limit:
                    cost[i, j] = price
    for j, (first, _) in enumerate(pieces):
        cost[n:, j] = 0 if people is None else _waiting((first.frames[0] - span[0]) / fps)
        if people is not None:
            cost[j, j] = drop[j]
    rows, cols = linear_sum_assignment(cost)
    pairs = [(int(i), int(j)) for i, j in zip(rows, cols, strict=True) if i < n and j < n]
    return ([(i, j, round(float(cost[i, j]), 2)) for i, j in pairs if i != j],
            {i for i, j in pairs if i == j})


def _waiting(seconds: float) -> float:
    """What it costs not to know where somebody is at the beginning or at the end."""
    return 4 * float(np.log1p(max(0.0, seconds)))


def players(pieces: Sequence[Stretch], fps: float, roster: dict[str, int] | None = None,
            sure: float = 8.0, limit: float = 40.0
            ) -> tuple[list[list[int]], list[tuple[int, int, float]]]:
    """Stretches to people: ``(chains, joins)``, each chain a list of positions in ``pieces``.

    First what goes on nearby and soon (``sure``), also when one of the two was taken for an
    official for a moment: a grey shirt far away looks black. After that everybody is what most
    of their pictures say, and the ends still open are matched once more within one kind up to
    ``limit``: nobody leaves the pitch, so an end far from any beginning is still best explained
    by the nearest one. ``roster`` says how many people of a kind there are at most (ten and a
    goalkeeper); what is left over is somebody found twice, or a stranger, and stays a chain of
    its own. Joins dearer than ``sure`` are guesses that a person should look at.
    """
    def fits(i: int, j: int) -> bool:
        return {pieces[i].kind, pieces[j].kind} != {"A", "B"}

    joins, _ = match([(piece, piece) for piece in pieces], fits, fps, sure)
    chains = _chains(len(pieces), joins)
    kinds = [kind_of([pieces[k] for k in chain]) for chain in chains]
    span = (min(int(p.frames[0]) for p in pieces), max(int(p.frames[-1]) for p in pieces)) \
        if pieces else (0, 0)
    for kind in dict.fromkeys(kinds):
        own = [chain for chain, k in zip(chains, kinds, strict=True) if k == kind]
        long = [3 + 2 * sum(len(pieces[k].frames) for k in chain) / fps for chain in own]
        more, _ = match([(pieces[c[0]], pieces[c[-1]]) for c in own], lambda i, j: True, fps,
                        limit, (roster or {}).get(kind), long, span)
        joins += [(own[i][-1], own[j][0], cost) for i, j, cost in more]
    return _chains(len(pieces), joins), sorted(joins, key=lambda j: int(pieces[j[1]].frames[0]))


def kind_of(pieces: Sequence[Stretch]) -> str:
    """What one person is on most of their pictures."""
    votes: dict[str, int] = {}
    for piece in pieces:
        votes[piece.kind] = votes.get(piece.kind, 0) + len(piece.frames)
    return max(votes, key=lambda kind: votes[kind])


def _chains(count: int, joins: Sequence[tuple[int, int, float]]) -> list[list[int]]:
    after = {i: j for i, j, _ in joins}
    chains = []
    for start in sorted(set(range(count)) - set(after.values())):
        chain = [start]
        while chain[-1] in after:
            chain.append(after[chain[-1]])
        chains.append(chain)
    return chains


def crossings(doubts: Sequence[tuple[int, int, int, float]], pieces: Sequence[Stretch],
              chains: Sequence[Sequence[int]], fps: float, apart: float = 2.0
              ) -> list[tuple[int, int, int, float]]:
    """``(frame, piece, piece, margin)``: where two players of one kind may have changed places.

    ``doubts`` are what :class:`PitchTracker` noted. Those of one pair less than ``apart`` seconds
    from each other are one meeting, and its closest moment stands for it. Doubts between two
    kinds are left out: the shirt colour has answered them.
    """
    owner = {k: c for c, chain in enumerate(chains) for k in chain}
    kinds = [kind_of([pieces[k] for k in chain]) for chain in chains]
    by_track: dict[int, list[int]] = {}
    for k, piece in enumerate(pieces):
        by_track.setdefault(piece.track, []).append(k)

    def nearest(track: int, frame: int) -> int | None:
        found = [(int(np.abs(pieces[k].frames - frame).min()), k) for k in by_track.get(track, [])]
        return min(found)[1] if found and min(found)[0] <= fps else None

    meetings: dict[tuple[int, int], list[list[tuple[float, int, int, int]]]] = {}
    for frame, one, other, margin in sorted(doubts):
        a, b = nearest(one, frame), nearest(other, frame)
        if a is None or b is None or owner[a] == owner[b] or kinds[owner[a]] != kinds[owner[b]]:
            continue
        a, b = sorted((a, b), key=lambda k: owner[k])
        own = meetings.setdefault((owner[a], owner[b]), [])
        if not own or frame - own[-1][-1][1] > apart * fps:
            own.append([])
        own[-1].append((margin, frame, a, b))
    closest = [min(meeting) for own in meetings.values() for meeting in own]
    return sorted((frame, a, b, margin) for margin, frame, a, b in closest)


def smooth(piece: Stretch, fps: float, seconds: float = 0.5) -> np.ndarray:
    """``(N, 2)`` metres of a stretch, each the mean of the places within ``seconds`` around it:
    at the far side one pixel is half a metre, and a box trembles by one or two."""
    frames, floor = piece.frames, piece.floor
    total = np.concatenate([np.zeros((1, 2)), np.cumsum(floor, axis=0)])
    half = int(seconds * fps / 2)
    reach = np.minimum(np.minimum(frames - frames[0], frames[-1] - frames), half)
    low = np.searchsorted(frames, frames - reach)
    high = np.searchsorted(frames, frames + reach, side="right")
    return (total[high] - total[low]) / (high - low)[:, None]
