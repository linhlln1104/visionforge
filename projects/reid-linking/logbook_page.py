"""The link review: one record per track that started near a lost one, with both people side by
side, how alike they look and the clip of the break, in the shared logbook (``core/logbook.py``).

A new track gets one record: the link that was made or, without a link, the lost track that came
closest. So every accepted link joins two groups of tracker ids that were apart, and the number of
people is the number of ids minus the accepted links. Every number comes from the pipeline;
nothing is decided here.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from core.annotate import draw_tag
from core.finder import Clip
from core.logbook import Curve, Entry, LogbookPage, Result, Total, Value, photo, write_logbook

if TYPE_CHECKING:
    from pipeline import Analysis, LinkConfig

CAVEAT = ("The program compares how people look, mostly their clothes, within this one recording. "
          "It does not know who anybody is.")
CLOSE = 0.05
"""This close to the limit, or to a second candidate, a pair waits for a person. Between 0.55 and
0.65 lay one right and two wrong pairs of the 74 labelled ones (README, lenient labels)."""
SAME, OTHER, UNCLEAR = "same person", "other person", "cannot tell"
ACCENT = (246, 69, 111)      # BGR
PORTRAIT_WH = (360, 450)
CUTOUT_WH = (116, 232)
GREY = 114                   # what the encoder sees around a cut-out person
DARK = (26, 10, 14)

Row = Mapping[str, object]
"""One of ``ReidLinkingPipeline.candidate_rows``: a lost track, a new one, and their numbers."""
Clear = Mapping[tuple[int, str], tuple[int, int]]
"""``(track, "last" or "first")``: how many of its pictures at the break were clear, of how many."""


def key(row: Row) -> tuple[int, int]:
    return row["old_id"], row["new_id"]


def alike(row: Row) -> float:
    return -2.0 if row["similarity"] == "" else float(row["similarity"])


def review_rows(rows: Sequence[Row], links: Collection[tuple[int, int]]) -> list[Row]:
    """One pair per new track: its link or else its most similar lost track inside the gate."""
    chosen: dict[int, Row] = {}
    for row in sorted(rows, key=lambda row: (key(row) not in links, -alike(row), key(row))):
        if key(row) in links or row["in_appearance_gate"]:
            chosen.setdefault(row["new_id"], row)
    return sorted(chosen.values(), key=lambda row: (row["old_last_frame"], row["new_first_frame"],
                                                    row["new_id"]))


def rival_of(row: Row, rows: Sequence[Row]) -> Row | None:
    """The most similar other pair with one of the two tracks."""
    others = [other for other in rows if key(other) != key(row) and other["similarity"] != ""
              and other["in_appearance_gate"]
              and (other["old_id"] == row["old_id"] or other["new_id"] == row["new_id"])]
    return max(others, key=alike, default=None)


def doubt(row: Row, rival: Row | None, links: Collection[tuple[int, int]], threshold: float,
          clear: Clear) -> str:
    """Why a person should look at a pair, by the program's own numbers. A wrong link is worse
    than a missed one, so only a link is in doubt for want of a clear picture."""
    if row["similarity"] == "":
        return "there was no picture to compare"
    score, reasons = alike(row), []
    digits = 3 if f"{score:.2f}" == f"{threshold:.2f}" else 2   # not "0.60, the limit is 0.60"
    if key(row) in links:
        if score < threshold:
            reasons.append(f"linked by position only: {score:.2f} alike, the limit is "
                           f"{threshold:.2f}")
        elif score - threshold < CLOSE:
            reasons.append(f"only just alike enough: {score:.{digits}f}, the limit is "
                           f"{threshold:.2f}")
        if rival is not None and alike(rival) > score - CLOSE:
            reasons.append(f"{name(rival)} are about as alike: {alike(rival):.2f}")
        for track, side, when in ((row["old_id"], "last", "before"),
                                  (row["new_id"], "first", "after")):
            if clear.get((track, side), (0, 0))[0] == 0:
                reasons.append(f"no clear picture of #{track} {when} the break")
    elif score >= threshold:
        taken = next((new for old, new in links if old == row["old_id"]), None)
        reasons.append(f"alike enough for a link ({score:.2f}), but " + (
            "they were not linked" if taken is None
            else f"#{row['old_id']} was linked to #{taken}"))
    elif threshold - score < CLOSE:
        reasons.append(f"only just not alike enough: {score:.{digits}f}, the limit is "
                       f"{threshold:.2f}")
    return "; ".join(reasons)


def name(row: Row) -> str:
    return f"#{row['old_id']} and #{row['new_id']}"


def facts(row: Row, rival: Row | None, rows: Sequence[Row], fps: float, clear: Clear,
          linker: str) -> dict[str, str]:
    old, new = key(row)
    gap = row["new_first_frame"] - row["old_last_frame"]
    found = {"Break": f"{gap / fps:.2f} s ({gap} frame{'' if gap == 1 else 's'})",
             "Off its path": f"{100 * float(row['distance']):.0f} % of the picture width",
             "Next best": "none" if rival is None else f"{name(rival)}, {alike(rival):.2f}"}
    if linker != "motion":
        by_place = next((other for other in rows if other["motion_link"]
                         and other["new_id"] == new), None)
        found["By position alone"] = ("no link" if by_place is None else "the same two"
                                      if key(by_place) == (old, new) else name(by_place))
    before, after = clear.get((old, "last"), (0, 0)), clear.get((new, "first"), (0, 0))
    found["Clear pictures"] = (f"{before[0]} of {before[1]} before, "
                               f"{after[0]} of {after[1]} after")
    return found


def portrait(frame: np.ndarray, box: Sequence[float], text: str) -> np.ndarray:
    """A person in a thin frame with some of the surroundings, and the tracker's number."""
    width, height = PORTRAIT_WH
    ratio = width / height
    x0, y0, x1, y1 = (float(v) for v in box)
    h = min(1.25 * max(y1 - y0, (x1 - x0) / ratio), frame.shape[0], frame.shape[1] / ratio)
    w = h * ratio
    left = float(np.clip((x0 + x1 - w) / 2, 0, frame.shape[1] - w))
    top = float(np.clip((y0 + y1 - h) / 2, 0, frame.shape[0] - h))
    part = frame[int(top):max(int(top) + 1, round(top + h)),
                 int(left):max(int(left) + 1, round(left + w))]
    picture = cv2.resize(part, (width, height), interpolation=cv2.INTER_CUBIC)
    scale = height / h
    corners = [round((x0 - left) * scale), round((y0 - top) * scale),
               round((x1 - left) * scale), round((y1 - top) * scale)]
    cv2.rectangle(picture, corners[:2], corners[2:], ACCENT, 2, cv2.LINE_AA)
    draw_tag(picture, text, (width // 2, height - 24), color=ACCENT, scale=0.7)
    return picture


def cutouts(offers: Sequence, count: int) -> np.ndarray:
    """The crops of one side of a break as the encoder saw them, in a row of ``count``."""
    width, height = CUTOUT_WH
    row = np.full((height, count * width, 3), GREY, np.uint8)
    for place, offer in enumerate(offers[:count]):
        crop = offer.payload
        scale = min(width / crop.shape[1], height / crop.shape[0])
        size = max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))
        left, top = place * width + (width - size[0]) // 2, (height - size[1]) // 2
        row[top:top + size[1], left:left + size[0]] = cv2.resize(
            crop, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    return row


def beside(before: np.ndarray, after: np.ndarray, gap: int = 8) -> np.ndarray:
    return np.hstack([before, np.full((before.shape[0], gap, 3), DARK, np.uint8), after])


class Album:
    """The pictures of both sides of the breaks, taken from the frames while the video is drawn."""

    def __init__(self, analysis: Analysis, rows: Sequence[Row],
                 links: Collection[tuple[int, int]]) -> None:
        self.selections, self.fps = analysis.selections, analysis.info.fps
        self.portraits: dict[tuple[int, str], np.ndarray] = {}
        self.wanted: dict[int, list[tuple[tuple[int, str], np.ndarray]]] = {}
        shown = review_rows(rows, links)
        shown += [rival for rival in (rival_of(row, rows) for row in shown) if rival]
        for track, side in sorted({(row["old_id"], "last") for row in shown}
                                  | {(row["new_id"], "first") for row in shown}):
            offers = self.selections.get((track, side))
            if offers:
                seen = analysis.table.track(track)
                box = seen[seen[:, 0] == offers[0].frame][0, 1:5]
                self.wanted.setdefault(offers[0].frame, []).append(((track, side), box))

    def look(self, frame: np.ndarray, index: int) -> None:
        for (track, side), box in self.wanted.get(index, ()):
            self.portraits[track, side] = portrait(frame, box,
                                                   f"#{track}  {index / self.fps:.1f} s")

    def side_by_side(self, row: Row) -> bytes | None:
        """The best picture of the last seconds before the break and of the first ones after."""
        both = [self.portraits.get(side) for side in ((row["old_id"], "last"),
                                                      (row["new_id"], "first"))]
        return None if both[0] is None or both[1] is None else photo(beside(*both))

    def compared(self, row: Row) -> bytes | None:
        both = [self.selections.get(side) for side in ((row["old_id"], "last"),
                                                       (row["new_id"], "first"))]
        if not both[0] or not both[1]:
            return None
        count = max(map(len, both))
        return photo(beside(*(cutouts(offers, count) for offers in both), gap=16), width=960)

    def clear(self) -> Clear:
        return {side: (sum(offer.good for offer in offers), len(offers))
                for side, offers in self.selections.items()}


def dots(rows: Sequence[Row], fps: float) -> list[tuple[float, float | None]]:
    """Single points: the line is broken halfway between two of them."""
    points: list[tuple[float, float | None]] = []
    for row in rows:
        at = row["new_first_frame"] / fps
        if points:
            points.append(((points[-1][0] + at) / 2, None))
        points.append((at, alike(row)))
    return points


def write_page(out: Path, page: LogbookPage, analysis: Analysis, rows: Sequence[Row],
               link: LinkConfig, album: Album, video: Path) -> Path:
    """``rows``: every candidate pair. ``video``: the annotated one."""
    fps, length = analysis.info.fps, len(analysis.frames) / analysis.info.fps
    links = {(found.old, found.new): found for found in analysis.links[link.linker]}
    clips = [Clip("The breaks", video, length)] if video.is_file() else []
    shown, clear, entries = review_rows(rows, links), album.clear(), []
    for row in shown:
        rival = rival_of(row, rows)
        why = doubt(row, rival, links, link.threshold, clear)
        pictures = [("Before and after", album.side_by_side(row)),
                    ("What was compared", album.compared(row))]
        if why and rival is not None:
            pictures.append((f"Next best: {name(rival)}", album.side_by_side(rival)))
        entries.append(Entry(
            "p{}-{}".format(*key(row)), name(row), start=row["old_last_frame"] / fps,
            end=row["new_first_frame"] / fps, at=(row["new_first_frame"] + 0.5) / fps,
            value=None if row["similarity"] == "" else alike(row),
            result=SAME if key(row) in links else OTHER, doubt=why,
            pictures=[(caption, jpeg) for caption, jpeg in pictures if jpeg],
            facts=facts(row, rival, rows, fps, clear, link.linker), clip=0 if clips else None))
    measured = [row for row in shown if row["similarity"] != ""]
    series = [("linked", dots([row for row in measured if key(row) in links], fps)),
              ("not linked", dots([row for row in measured if key(row) not in links], fps))]
    limit = [(link.threshold, f"needed for a link: {link.threshold:.2f}")]
    curves = [Curve(label, "", points, marks=limit, chart="How alike the two look", digits=2)
              for label, points in series if points]
    if len(curves) == 2:
        curves[1].marks = ()
    page = page.model_copy(update={"note": f"{page.note} {CAVEAT}".strip()})
    return write_logbook(
        out, page, length, entries, clips=clips, curves=curves,
        results=[Result(SAME, good=True), Result(OTHER, good=False), Result(UNCLEAR)],
        result_label="Answer", value=Value("Similarity", digits=2), noun=("pair", "pairs"),
        lanes="result", addable=True, quick=True, pictures_first=True, totals=[
            Total("Same person (links)", "count", SAME), Total("Other person", "count", OTHER),
            Total("Tracker ids", fixed=str(len(analysis.table))),
            Total("People", "rest", SAME, limit=len(analysis.table)),
            Total("Least alike link", "min", SAME),
            Total("Longest break closed", "longest", SAME)])
