"""The check before the video leaves the house: before and after on the same frame, and the places
where a cover was missing for a while, in the shared review table (``core/review_table.py``).

The list comes from the covers alone. A place where somebody was covered and that is bare on the
next frames is a place where a person may have been shown: they were covered again a moment later,
or the cover ended (or began) in the middle of the picture, where nobody walks in or out. What
the program never saw leaves no trace here, and the page says so.

What a person pulls on the page is applied on the next run (``fixes:`` in the config): boxes that
are covered on top of everything else, and boxes around somebody who may stay visible.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from logic import Box, Cover, box_iou, region_from_box, union_mask

from core.logbook import Curve
from core.review_table import (
    Answer,
    BoxTool,
    DrawnBox,
    Gate,
    LayerClip,
    Mask,
    Masks,
    Review,
    ReviewPage,
    Stretch,
    View,
    pack_masks,
    run_command,
    write_review,
)

COVER, KEEP = "cover", "keep"
TOOL_NAMES = {COVER: "Cover", KEEP: "Keep visible"}
FINE, SHOWS, STAYS = "Fine", "Somebody shows", "May stay visible"

GRID_WIDTH = 640
"""The covers are remembered on a coarse grid; people of 25 px still have a dozen cells."""
BARE = 0.5
"""A place counts as covered while at least this share of its middle is."""
LOOK_AHEAD_S = 1.0
"""A place that stays bare longer than this is taken as left; the first second is to check."""
STEADY_S, STEADY_ALONE_S = 0.2, 0.4
"""How long a place must have been covered before (and after) a gap, and before a cover that ends
for good: a detection of one or two frames is mostly a false alarm."""
LISTED_S = 0.3
"""Places bare for less than this in all are in the table, but do not wait in the work list."""
JOIN_S, JOIN_IOU = 1.5, 0.2
"""Gaps of one place this close in time are one place to look at."""
EDGE_PX = 12
SAME_PERSON_IOU = 0.6
"""A cover that overlaps the box of somebody who may stay visible at least this much is theirs."""


# ---- what a person decided -----------------------------------------------------------------


def apply_fixes(covers: Sequence[Cover], fixes: Sequence[DrawnBox], frame: int,
                frame_wh: tuple[int, int]) -> tuple[list[Cover], list[Cover]]:
    """The covers of ``frame`` after the boxes a person pulled: ``(the program's, by hand)``.

    A box around somebody who may stay visible takes away the covers that lie on it. Whoever
    overlaps them keeps their own cover, and boxes to cover come last: covering wins."""
    left, by_hand = list(covers), []
    for fix in fixes:
        box = fix.at(frame)
        if box is None:
            continue
        if fix.kind == KEEP:
            left = [c for c in left if box_iou(c.box, box) < SAME_PERSON_IOU]
        elif not (region := region_from_box(box, frame_wh)).is_empty():
            by_hand.append(Cover(region=region, box=box))
    return left, by_hand


def check_fixes(review: Review) -> None:
    unknown = {box.kind for box in review.boxes} - {COVER, KEEP}
    if unknown:
        raise ValueError(f"fixes: this review has boxes of another project: {sorted(unknown)}")


# ---- where somebody may have been shown -----------------------------------------------------


@dataclass
class Gap:
    """A place that is bare from ``first`` to ``last`` although it was covered before, after, or
    both (frames, both ends included)."""

    first: int
    last: int
    box: Box
    before: bool
    after: bool

    @property
    def frames(self) -> int:
        return self.last - self.first + 1


@dataclass
class CoverLog:
    """Remembers what was covered on every frame, small, and finds the gaps afterwards."""

    frame_wh: tuple[int, int]
    boxes: list[list[Box]] = field(default_factory=list)
    """Every cover of the frame, fresh ones and those from memory."""
    fresh: list[list[Box]] = field(default_factory=list)
    held: list[int] = field(default_factory=list)
    index: list[int] = field(default_factory=list)
    _masks: list[bytes] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.step = max(1, -(-self.frame_wh[0] // GRID_WIDTH))
        self.unpack = lru_cache(maxsize=128)(self._unpack)

    def add(self, index: int, covers: Sequence[Cover], mask: np.ndarray) -> None:
        small = mask[::self.step, ::self.step]
        self._grid = small.shape
        self._masks.append(zlib.compress(np.packbits(small).tobytes(), 1))
        self.boxes.append([c.box for c in covers])
        self.fresh.append([c.box for c in covers if not c.held])
        self.held.append(sum(c.held for c in covers))
        self.index.append(index)

    def _unpack(self, n: int) -> np.ndarray:
        bits = np.unpackbits(np.frombuffer(zlib.decompress(self._masks[n]), np.uint8))
        return bits[:self._grid[0] * self._grid[1]].reshape(self._grid).astype(bool)

    def covered(self, n: int, box: Box) -> bool:
        """Is the middle of ``box`` covered on the ``n``-th frame?"""
        x0, y0, x1, y1 = box
        w, h, k = x1 - x0, y1 - y0, self.step
        left, top = max(0, int(x0 + 0.25 * w) // k), max(0, int(y0 + 0.1 * h) // k)
        inner = self.unpack(n)[top:max(top + 1, int(y1 - 0.1 * h) // k),
                               left:max(left + 1, int(x1 - 0.25 * w) // k)]
        return inner.size == 0 or float(inner.mean()) >= BARE

    def _run(self, box: Box, n: int, step: int, limit: int, covered: bool) -> int:
        length = 0
        while 0 <= n < len(self.boxes) and length < limit and self.covered(n, box) == covered:
            length, n = length + 1, n + step
        return length

    def _at_the_edge(self, box: Box) -> bool:
        width, height = self.frame_wh
        return (box[0] <= EDGE_PX or box[1] <= EDGE_PX
                or box[2] >= width - EDGE_PX or box[3] >= height - EDGE_PX)

    def gaps(self, fps: float) -> list[Gap]:
        ahead = max(1, round(LOOK_AHEAD_S * fps))
        steady, alone = (max(1, round(s * fps)) for s in (STEADY_S, STEADY_ALONE_S))
        listed = max(1, round(LISTED_S * fps))
        found: list[Gap] = []
        for n in range(1, len(self.boxes)):
            for boxes, seen, start, step in ((self.boxes[n - 1], n - 1, n, 1),
                                             (self.fresh[n], n, n - 1, -1)):
                for box in boxes:
                    if self._at_the_edge(box) or self.covered(start, box) \
                            or not self.covered(seen, box):
                        continue
                    bare = self._run(box, start, step, ahead, False)
                    near = self._run(box, seen, -step, alone, True)
                    # Beyond the gap: covered again, or bare for longer than anybody waits.
                    far = self._run(box, start + step * bare, step, alone, True) \
                        if bare < ahead else 0
                    if not (min(near, far) >= steady
                            or (far == 0 and near >= alone and bare >= listed)):
                        continue
                    first, last = sorted((start, start + step * (bare - 1)))
                    ends = (near > 0, far > 0) if step == 1 else (far > 0, near > 0)
                    found.append(Gap(first, last, box, *ends))
        return sorted(found, key=lambda gap: (gap.first, gap.last))

    def places(self, fps: float) -> list[list[Gap]]:
        """The gaps, those of one place together. The end of one cover and the start of the next
        find the same gap twice: it is kept once."""
        places: list[list[Gap]] = []
        for gap in self.gaps(fps):
            for place in places:
                if gap.first <= max(old.last for old in place) + JOIN_S * fps \
                        and any(box_iou(gap.box, old.box) > JOIN_IOU for old in place):
                    same = any(old.first <= gap.last and gap.first <= old.last for old in place)
                    if not same:
                        place.append(gap)
                    break
            else:
                places.append([gap])
        return places


def reason(place: Sequence[Gap], fps: float) -> str:
    """Why somebody has to look, in one line."""
    between = [gap for gap in place if gap.before and gap.after]
    if len(between) == len(place):
        frames = sum(gap.frames for gap in place)
        if len(place) == 1:
            return f"bare for {_seconds(frames, fps)}, covered before and after"
        return f"bare {len(place)} times, {_seconds(frames, fps)} in all, covered in between"
    if any(gap.before and not gap.after for gap in place):
        return "the cover ended in the middle of the picture"
    return "a cover began in the middle of the picture"


def _seconds(frames: int, fps: float) -> str:
    return f"{frames / fps:.1f} s" if frames >= 0.1 * fps else \
        f"{frames} frame{'s' if frames != 1 else ''}"


# ---- the page ------------------------------------------------------------------------------


class PageLog:
    """Collects the page while the video runs; used by the pipeline only with a ``page:``."""

    def __init__(self, page: ReviewPage, info, fixes: Review | None) -> None:
        self.page, self.info, self.fixes = page, info, fixes
        self.covers = CoverLog(info.resolution_wh)
        self.clip = LayerClip(info, 3, page.width, page.crf)

    def add(self, index: int, frame: np.ndarray, scene: np.ndarray, covers: Sequence[Cover],
            by_hand: Sequence[Cover]) -> None:
        """``scene``: the covered picture before the numbers are drawn on it."""
        shape = frame.shape[:2]
        fresh = union_mask((c.region for c in covers if not c.held), shape)
        hand = union_mask((c.region for c in by_hand), shape)
        held = union_mask((c.region for c in covers if c.held), shape) & ~fresh
        self.covers.add(index, covers, fresh | held | hand)
        layer, = pack_masks([fresh, held & ~hand, hand], self.info.resolution_wh)
        self.clip.add(index, frame, scene, layer)

    def stretches(self) -> tuple[list[Stretch], int]:
        """The places to look at, and how many more were bare for too short a time to list."""
        fps, at = self.info.fps, self.covers.index
        said = {a.id: a for a in self.fixes.answers} if self.fixes else {}
        boxes = self._boxes()
        stretches = [self._by_hand(box, n) for kind in (COVER, KEEP) for n, box in
                     enumerate([box for box in boxes if box.kind == kind], start=1)]
        short = 0
        for place in self.covers.places(fps):
            longest = max(place, key=lambda gap: gap.frames)
            bare = sum(gap.frames for gap in place)
            listed = bare >= LISTED_S * fps
            short += not listed
            x0, y0, x1, y1 = longest.box
            first, last = at[place[0].first], at[max(gap.last for gap in place)]
            middle = at[(longest.first + longest.last) // 2]
            stretches.append(Stretch(
                id=f"g{first}-{round(x0)}-{round(y0)}", title="", first=first, last=last,
                at=middle, doubt=reason(place, fps) if listed else "",
                facts={"Bare": _seconds(bare, fps), "Gaps": str(len(place)),
                       "Height": f"{round(y1 - y0)} px"},
                picture=self.clip.small(middle, longest.box, layer=1),
                where=[(at[n], *gap.box) for gap in place
                       for n in sorted({gap.first, gap.last})],
                moments=[(at[gap.first], "") for gap in place] if len(place) > 1 else (),
                parts=[(at[gap.first], at[gap.last]) for gap in place]))
        stretches.sort(key=lambda s: (s.first, s.last))
        number = 0
        for stretch in stretches:
            if not stretch.title:
                number += 1
                stretch.title = f"Place {number}"
            old = said.get(stretch.id)
            if old and (old.first, old.last) == (stretch.first, stretch.last):
                stretch.answer, stretch.note = old.answer, old.note
        return stretches, short

    def _boxes(self) -> list[DrawnBox]:
        last = self.clip.frames - 1
        return [box for box in self.fixes.boxes if box.first <= last] if self.fixes else []

    def _by_hand(self, fix: DrawnBox, number: int) -> Stretch:
        last = min(fix.last, self.clip.frames - 1)
        middle, keep = (fix.first + last) // 2, fix.kind == KEEP
        _, x0, y0, _, _ = fix.boxes[0]
        return Stretch(
            id=f"{fix.kind}{fix.first}-{last}-{round(x0)}-{round(y0)}-{len(fix.boxes)}",
            title=f"{TOOL_NAMES[fix.kind]} {number}",
            first=fix.first, last=last, at=middle,
            doubt="kept visible by hand: does anybody else show?" if keep
            else "covered by hand: does the box stay on the person?",
            picture=self.clip.small(middle, fix.at(middle), layer=1),
            where=[(frame, *box) for frame, *box in fix.boxes])

    def write(self, out: Path, source: Path, summary: dict) -> dict[str, Path]:
        stretches, short = self.stretches()
        fps, share = self.info.fps, summary["anonymised_share"]
        return write_review(
            out, self.page, self.clip, source=source.name, stretches=stretches,
            noun=("place", "places"),
            views=[View("Original"), View("Covered", layer=1),
                   View("What is covered", show="marked")],
            masks=Masks(2, [Mask("Detected", "#7a4dff"), Mask("From memory", "#f8608d"),
                            Mask("By hand", "#45a5e0")], tint=0.75),
            curves=[Curve("Covers from memory, where nobody was detected", "",
                          [(i / fps, float(n)) for i, n in
                           zip(self.covers.index, self.covers.held, strict=True)], digits=0)],
            answers=[Answer(FINE), Answer(SHOWS, settles=False, asks_box=True), Answer(STAYS)],
            tools=[BoxTool(COVER, "Cover somebody", TOOL_NAMES[COVER], effect="cover",
                           help="Pull a box around the person. Pull it again on a later frame and "
                                "it follows them."),
                   BoxTool(KEEP, "Keep somebody visible", TOOL_NAMES[KEEP],
                           help="Pull a box around the whole person. Whoever overlaps them stays "
                                "covered.")],
            boxes=[box for box in self._boxes() if box.last < self.clip.frames],
            gate=Gate("A page, not a lock: it cannot stop a copy. It holds the original picture, "
                      "so do not pass it on."),
            facts=[(f"{100 * share['mean']:.1f} %", "of the picture covered, on average"),
                   (f"{100 * summary['regions']['held_share']:.1f} %", "of the covers from memory"),
                   (short, "places bare for a shorter time")],
            side_by_side=True, plain=f"bare for less than {LISTED_S:g} s",
            again=run_command("privacy-blur", source, "--fixes {file}"),
            blind="Somebody the program never saw is not in this list: watch the whole video "
                  "once.")
