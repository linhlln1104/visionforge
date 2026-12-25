"""The visit logbook: one record per visit with its clip and best picture, the species the model
voted for and the number at once, both to be corrected by a person (``core/logbook.py``).

The model finds animals far better than it names them, so a visit waits for a person when no
species was named or when the named one got less than half of the votes.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np
from logic import Visit, VisitLog, species_label
from report import box_animal

from core.finder import Clip
from core.logbook import Curve, Entry, LogbookPage, Result, Span, Total, Value, photo, write_logbook

CLEAR_SHARE = 0.5
"""A species with less than this share of a visit's votes is marked for a person to check."""
OTHER, NOTHING = "other species", "nothing there"

Snapshots = Mapping[int, tuple[bytes, np.ndarray]]
"""Visit uid -> its best frame as a JPEG and the box of the best animal on it."""


def percent(share: float) -> str:
    return f"{100 * share:.0f}\u00a0%"  # the sign stays with its number at the end of a line


def doubt(visit: Visit) -> str:
    """Why a person should look at this visit; empty when the vote is clear."""
    vote = visit.vote
    if vote is None or not vote.shares:
        return "no name for the animal"
    if not vote.identified:
        return f'the model only said "{vote.species}": a person has to name the species'
    if vote.share < CLEAR_SHARE:
        name, share = next(item for item in vote.shares.items() if item[0] != vote.species)
        return (f"weak vote: {vote.species} {percent(vote.share)}, "
                f"{name} {percent(share)}")
    return ""


def close_up(frame: np.ndarray, box: Sequence[float], ratio: float = 1.6) -> np.ndarray:
    """The animal with a little of its surroundings."""
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = (float(v) for v in box)
    w = 1.3 * max(x1 - x0, (y1 - y0) * ratio, 0.1 * width)
    w = min(w, width, height * ratio)
    h = w / ratio
    left = int(np.clip((x0 + x1 - w) / 2, 0, width - w))
    top = int(np.clip((y0 + y1 - h) / 2, 0, height - h))
    return frame[top:top + max(1, round(h)), left:left + max(1, round(w))]


def facts(visit: Visit, clips: int) -> dict[str, str]:
    shares = visit.vote.shares if visit.vote else {}
    frames = visit.last_index - visit.first_index + 1
    found = {
        "Votes": ", ".join(f"{name} {percent(share)}" for name, share in list(shares.items())[:3]),
        "Seen on": f"{visit.frames_with_animal} of {frames} frames",
        "Ended": visit.end_reason or "",
        "Clip": f"{visit.clip} of {clips}",
    }
    if max(visit.counts, default=0) > visit.most_at_once:
        found["On single frames"] = f"{max(visit.counts)} animals"
    return found


def result_names(log: VisitLog, names: Sequence[str]) -> list[str]:
    """What a person can choose: every species the model was asked for, the generic names with
    a question mark, and the two answers the model cannot give."""
    generic = {name.lower() for name in log.generic}
    species = [name for name in names if name.lower() not in generic]
    unnamed = [f"{name}?" for name in names if name.lower() in generic]
    return list(dict.fromkeys([*species, *unnamed, *map(species_label, log.visits), OTHER,
                               NOTHING]))


def totals(log: VisitLog) -> list[Total]:
    found = Counter(species_label(visit) for visit in log.visits)
    unnamed = [label for label in found if label.endswith("?")]
    rows = [Total("Visits")]
    rows += [Total("Not named" if len(unnamed) == 1 else f"Not named ({label[:-1]})",
                   result=label) for label in unnamed]
    rows += [Total(label.capitalize(), result=label) for label, _ in found.most_common()
             if label not in unnamed]
    rows.append(Total("Most at once", "max"))
    if log.rejected:
        rows.append(Total("Too short, left out", fixed=str(len(log.rejected))))
    return rows


def write_page(out: Path, page: LogbookPage, log: VisitLog, snapshots: Snapshots,
               names: Sequence[str], video: Path | None, title: str) -> Path:
    """``names``: the model's class names, in the order of the config."""
    clips = log.clips()
    entries = []
    for visit in log.visits:
        pictures = []
        if visit.uid in snapshots:
            jpeg, box = snapshots[visit.uid]
            frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            pictures = [("Close-up", photo(close_up(frame, box))),
                        ("Best picture", photo(box_animal(frame, box, (246, 69, 111)), 960))]
        entries.append(Entry(
            f"v{visit.number}", f"Visit {visit.number}", visit.start_s, visit.end_s,
            at=visit.snapshot_s, value=visit.most_at_once, result=species_label(visit),
            doubt=doubt(visit), pictures=pictures, facts=facts(visit, len(clips)), clip=0))
    seconds = log.footage_seconds
    return write_logbook(
        out, page, seconds, entries, clips=[Clip(title, video, seconds)],
        curves=[Curve("Animals in view", "", [(index / log.fps, count)
                                              for index, count in log.timeline], digits=0)],
        spans=[Span(start, end, f"Clip {number}") for number, start, end in clips
               if number % 2 == 0]
        + [Span(visit.start_s, visit.end_s, "Too short for a visit") for visit in log.rejected],
        value=Value("Animals at once", digits=0, fixable=True), noun=("visit", "visits"),
        results=[Result(name, counts=name != NOTHING) for name in result_names(log, names)],
        result_label="Species", addable=True, totals=totals(log))
