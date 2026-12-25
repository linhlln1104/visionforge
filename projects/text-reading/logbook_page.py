"""The text log as a page: one record per text with its best picture and the voted text, which a
person can correct, in the shared logbook (``core/logbook.py``).

Every number and every doubt comes from :class:`logic.TextLog` and the project's own limits;
nothing is decided here.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np
from logic import (
    SettleSettings,
    TextEntry,
    describe_position,
    format_clock,
    normalise,
    overlap_in_time,
)

from core.finder import Clip
from core.logbook import Curve, Entry, LogbookPage, Total, Value, closeup, photo, write_logbook

CAVEAT = ("The program reads characters. It does not know what a code or a name should look like, "
          "so compare each text with its picture.")
CLOSE = 0.1
"""Readings whose mean confidence is this close to the limit below which they are dropped wait
for a person."""
ACCENT = (246, 69, 111)      # BGR
CARD_WH = (640, 360)

Box = Sequence[float]


def card(frame: np.ndarray, box: Box) -> np.ndarray:
    """The text large, in a thin frame, with a little of what is around it. In 16:9, so that
    the whole word also fits into the small picture of the list."""
    width, height = CARD_WH
    x0, y0, x1, y1 = (float(v) for v in box)
    w = max(1.3 * (x1 - x0), 1.9 * (y1 - y0) * width / height, 16.0)
    w = min(w, frame.shape[1], frame.shape[0] * width / height)
    scale = width / w
    left = float(np.clip((x0 + x1 - w) / 2, 0, frame.shape[1] - w))
    top = float(np.clip((y0 + y1 - height / scale) / 2, 0, frame.shape[0] - height / scale))
    matrix = np.array([[scale, 0, -left * scale], [0, scale, -top * scale]])
    picture = cv2.warpAffine(frame, matrix, CARD_WH, flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REPLICATE)
    corners = [round((x0 - left) * scale) - 3, round((y0 - top) * scale) - 3,
               round((x1 - left) * scale) + 3, round((y1 - top) * scale) + 3]
    cv2.rectangle(picture, corners[:2], corners[2:], ACCENT, 2, cv2.LINE_AA)
    return picture


class Album:
    """Two pictures per text, from the frame of its best reading so far."""

    def __init__(self) -> None:
        self.pictures: dict[int, list[tuple[str, bytes]]] = {}

    def keep(self, entry_id: int, frame: np.ndarray, box: Box) -> None:
        """``frame``: without the parts that must not be shown (``ignore_regions``)."""
        marked = frame.copy()
        x0, y0, x1, y1 = (round(v) for v in box)
        cv2.rectangle(marked, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), ACCENT, 1, cv2.LINE_AA)
        self.pictures[entry_id] = [("The text", photo(card(frame, box))),
                                   ("Where it is", photo(closeup(marked, box)))]


def times(count: int) -> str:
    return "once" if count == 1 else f"{count} times"


def votes(entry: TextEntry) -> list[tuple[str, int]]:
    """The texts that were read, the most frequent first."""
    return Counter(normalise(reading.text) for reading in entry.reads).most_common()


def mean_confidence(entry: TextEntry) -> float:
    return float(np.mean([reading.confidence for reading in entry.reads]))


def doubt(entry: TextEntry, others: Sequence[TextEntry], settle: SettleSettings,
          min_confidence: float) -> str:
    """Why a person should look at a text, by the program's own signals. ``others``: all texts
    of the log."""
    reasons = []
    if entry.voted()[1] < settle.min_agreement:
        reasons.append("the readings disagree: " + ", ".join(
            f"{text} ({count})" for text, count in votes(entry)[:3]))
    if len(entry.reads) < settle.min_reads:
        reasons.append(f"read only {times(len(entry.reads))}")
    if (confidence := mean_confidence(entry)) < min_confidence + CLOSE:
        reasons.append(f"the reader was hardly sure: {confidence:.2f} on average, readings under "
                       f"{min_confidence:.2f} are dropped")
    twin = next((other for other in others if other.id < entry.id and other.key == entry.key
                 and not overlap_in_time(other, entry)), None)
    if twin is not None:
        reasons.append(f"the same text was there until {format_clock(twin.last.time_s)}: leave "
                       "this one out if it is the same sign")
    return "; ".join(reasons)


def facts(entry: TextEntry, frame_wh: tuple[int, int]) -> dict[str, str]:
    reads, text = len(entry.reads), entry.text
    others = [(other, count) for other, count in votes(entry) if other != text]
    more = len(entry.readings) - reads
    return {
        "Last seen": format_clock(entry.last.time_s),
        "In view": f"{entry.last.time_s - entry.first.time_s:.1f} s",
        "Read": times(reads) + (f", seen {times(more)} more" if more else ""),
        "Also read as": ", ".join(f"{other} ({count})" for other, count in others[:5]) or "nothing",
        "Where": describe_position(entry.best.box, *frame_wh),
        "Reader's confidence": f"{mean_confidence(entry):.2f} on average, best "
                               f"{entry.best.confidence:.2f}",
        "In the files": f"#{entry.id}",
    }


def in_view(entries: Sequence[TextEntry], frames: Sequence[int], fps: float
            ) -> list[tuple[float, float]]:
    """How many texts of the log were seen on each frame that was read."""
    seen = Counter(frame for entry in entries
                   for frame in {reading.frame for reading in entry.readings})
    return [(frame / fps, seen[frame]) for frame in frames]


def write_page(out: Path, page: LogbookPage, entries: Sequence[TextEntry], album: Album,
               video: Path, *, fps: float, frames: int, read_every: int,
               frame_wh: tuple[int, int], settle: SettleSettings, min_confidence: float,
               left_out: int, found: Mapping[str, Sequence[int]]) -> Path:
    """``entries``: the texts of the log. ``left_out``: how many texts did not make it into the
    log. ``found``: search word -> ids of the texts it is in. ``video``: the annotated one."""
    length = frames / fps
    clips = [Clip("The texts", video, length)] if video.is_file() else []
    seen = in_view(entries, range(0, frames, read_every), fps)
    records = [Entry(
        f"t{entry.id}", entry.text, start=entry.first.time_s,
        at=entry.best.time_s + 0.5 / fps, value=100 * entry.voted()[1],
        doubt=doubt(entry, entries, settle, min_confidence),
        group=", ".join(word for word, ids in found.items() if entry.id in ids),
        pictures=album.pictures.get(entry.id, ()), facts=facts(entry, frame_wh),
        clip=0 if clips else None) for entry in entries]
    totals = [Total("Texts"), Total("Lowest agreement", "min"),
              Total("Most in view at once", fixed=f"{max((n for _, n in seen), default=0):.0f}"),
              Total("Left out by the program", fixed=str(left_out))]
    if found:
        hits = sum(bool(ids) for ids in found.values())
        totals.insert(1, Total("Search words found", fixed=f"{hits} of {len(found)}"))
    # A record is a moment, without an end: more texts are in view at once than the page has rows
    # for bars, and bars would cover each other.
    page = page.model_copy(update={"note": f"{page.note} {CAVEAT}".strip()})
    return write_logbook(
        out, page, length, records, clips=clips, totals=totals, noun=("text", "texts"),
        curves=[Curve("Texts in view", "", seen, digits=0)],
        value=Value("Readings that agree", "%", digits=0), title_label="Text", addable=True,
        pictures_first=True,
        group="Search word" if found else "")
