"""A logbook page over what a recording measured: curves over time, one record per reading or
event with its pictures or clip, the doubtful ones to check, corrections that change the totals.

A project hands over its curves (:class:`Curve`), its records (:class:`Entry`: a water level, a
throw, a repetition, an animal's visit, ...) and which totals to show (:class:`Total`), and
:func:`write_logbook` puts everything into one HTML file (``logbook.html``) that opens with a
double click and needs no server::

    write_logbook(
        out, LogbookPage(title="Water level"), length=info.duration,
        curves=[Curve("Level", "cm", points, marks=[(160, "Warning")])],
        entries=[Entry("12", "Reading 12", start=6.0, value=161.4, doubt="weak alignment",
                       pictures=[("The gauge", photo(frame))])],
        value=Value("Level", "cm", fixable=True), noun=("reading", "readings"),
        totals=[Total("Highest", "max"), Total("Readings", "count")])

A person opens a record, looks at the picture or the clip, and says that it is right, corrects its
value or its result, takes it out, or adds one that was missed. The totals follow at once.
Answers stay in the browser and can be saved as a table. ``projects/*/logbook_page.py`` are the
users.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import Field

from core.config import StrictModel
from core.finder import Clip, fill_page

TEMPLATE = Path(__file__).with_name("logbook.html")
CURVE_POINTS = 1500
"""A curve is thinned to about this many points; its peaks and dips stay."""

How = Literal["count", "share", "sum", "mean", "max", "min", "last", "streak", "longest", "time",
              "per_hour", "when_max", "when_min", "when_last", "best_group", "mean_group",
              "groups", "between", "mean_time", "mean_gap", "longest_gap", "above", "rest"]


class LogbookPage(StrictModel):
    """What the page says and how it carries the videos."""

    title: str = "Logbook"
    note: str = ""
    """Under the title: where the pictures are from, what the numbers are not. Web addresses
    become links."""
    question: str = "Is this right?"
    embed_mb: float = Field(40.0, ge=0)
    """Videos up to this much in all are put into the page. Larger ones are played from where
    they are, so the page must then stay in its folder."""


@dataclass
class Curve:
    """A measured quantity over time. Curves with the same ``chart`` are drawn in one chart (same
    unit, at most three); every other curve gets its own."""

    label: str
    unit: str
    points: Sequence[tuple[float, float | None]]
    """``(second, value)`` in time order; ``None`` breaks the line where nothing was measured."""
    marks: Sequence[tuple[float, str]] = ()
    """Horizontal lines: a limit, a target."""
    chart: str = ""
    """The heading of the chart, when several curves share it."""
    digits: int = 1


@dataclass
class Entry:
    """One record: something measured or something that happened."""

    id: str
    title: str
    start: float
    end: float | None = None
    """Leave it out for a moment without a length."""
    at: float | None = None
    """The second that shows it best (default: ``start``)."""
    value: float | None = None
    unit: str = ""
    """Of this value, where it differs from record to record (default: the unit of ``Value``)."""
    result: str = ""
    """One of the page's results (``made``, ``missed``)."""
    doubt: str = ""
    """Why a person should check it; such records wait in "To check"."""
    group: str = ""
    """What it belongs to: a person, a turn, a day. Totals are also shown per group."""
    pictures: Sequence[tuple[str, bytes]] = ()
    """``(caption, JPEG)``, up to four; see :func:`photo`. The first one is shown in the list."""
    facts: Mapping[str, str] = field(default_factory=dict)
    clip: int | None = None
    """Number of the video in ``clips`` that shows it, from ``start`` to ``end``."""


@dataclass
class Value:
    """What ``Entry.value`` is."""

    label: str
    unit: str = ""
    digits: int = 1
    fixable: bool = False


@dataclass
class Result:
    """A possible outcome of a record."""

    name: str
    good: bool | None = None
    """For ``share`` and ``streak``: ``True`` counts for it, ``False`` against it, ``None`` (cannot
    tell) not at all."""
    open: bool = False
    """Not an answer yet ("not answered"): the record waits in "To check" until a person picks
    another result; "Yes" is not enough."""
    counts: bool = True
    """``False`` ("nothing there"): the totals leave such records out."""


@dataclass
class Total:
    """A number over the records, recomputed when a person corrects one.

    ``count`` records (with ``result``: those only), ``rest`` what they leave of ``limit``;
    ``share`` of good among good and bad results, ``streak`` the longest run of good ones; ``sum``,
    ``mean``, ``max``, ``min``, ``last`` of the values, ``above`` how many are over ``limit``, and
    ``when_max``, ``when_min``, ``when_last`` the time of that record; ``longest``, ``mean_time``
    and ``time`` (in all) of the durations; ``between`` the time from the first start to the last
    end, ``mean_gap`` and ``longest_gap`` from one start to the next; ``per_hour`` records per hour
    of recording; ``best_group`` the highest and ``mean_group`` the mean sum of the groups in which
    every record has a value, ``groups`` how many groups there are.
    ``fixed`` shows a text worked out by the project instead."""

    label: str
    how: How = "count"
    result: str = ""
    fixed: str = ""
    limit: float = 0.0


@dataclass
class People:
    """Lets a person type who it was: totals are then also shown per name. The program never
    fills this in."""

    name: str
    """What they are called: "Player"."""
    each: bool = False
    """A name per record, not one for the whole group (a turn, a set)."""


@dataclass
class Sessions:
    """Lets a person keep the totals of this recording next to those of earlier ones."""

    name: str
    names: str
    """What one recording is, one and many: "climb", "climbs"."""
    steps: bool = False
    """The records are the same steps every time (the holds of a route), so two recordings can be
    compared step by step. A step is known by its title and its result."""


@dataclass
class Span:
    """A shaded stretch of the time axis: no data, night, a break."""

    start: float
    end: float
    label: str


def photo(image: np.ndarray, width: int = 720, quality: int = 80) -> bytes:
    """A JPEG of ``image`` (BGR), at most ``width`` wide."""
    if image.shape[1] > width:
        height = max(1, round(image.shape[0] * width / image.shape[1]))
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("the picture could not be encoded")
    return data.tobytes()


def closeup(frame: np.ndarray, box: Sequence[float] | None, zoom: float = 1.1) -> np.ndarray:
    """The part of ``frame`` around ``box`` (x0, y0, x1, y1) with some of the surroundings,
    16:10; the whole frame without a box."""
    if box is None:
        return frame
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = (float(v) for v in box)
    h = min(height, width / 1.6, max((y1 - y0) * zoom, (x1 - x0) * zoom / 1.6, height * 0.35))
    w = h * 1.6
    left = float(np.clip((x0 + x1 - w) / 2, 0, width - w))
    top = float(np.clip((y0 + y1 - h) / 2, 0, height - h))
    return frame[int(top):round(top + h), int(left):round(left + w)]


def thin(points: Sequence[tuple[float, float | None]], limit: int = CURVE_POINTS
         ) -> list[tuple[float, float | None]]:
    """Fewer points with the same look: per stretch the lowest and the highest one, with a break
    wherever there was one between two of them."""
    points = [(float(t), None if v is None or not math.isfinite(v) else float(v))
              for t, v in points]
    if len(points) <= limit:
        return points
    size = math.ceil(len(points) / (limit / 2))
    chosen: set[int] = set()
    for first in range(0, len(points), size):
        real = [n for n in range(first, min(first + size, len(points)))
                if points[n][1] is not None]
        if real:
            chosen |= {min(real, key=lambda n: points[n][1]), max(real, key=lambda n: points[n][1])}
    kept: list[tuple[float, float | None]] = []
    before = -1
    for number in [*sorted(chosen), len(points)]:
        gap = next((p for p in points[before + 1:number] if p[1] is None), None)
        kept += [gap] if gap is not None else []
        kept += points[number:number + 1]
        before = number
    return kept


def logbook_data(page: LogbookPage, length: float, entries: Sequence[Entry],
                 curves: Sequence[Curve] = (), totals: Sequence[Total] = (),
                 results: Sequence[Result] = (), value: Value | None = None,
                 group: str = "", noun: tuple[str, str] = ("record", "records"),
                 start: datetime | str | None = None, hours: bool = False,
                 spans: Sequence[Span] = (), clips: Sequence[Clip] = (),
                 result_label: str = "Result", lanes: Literal["", "result", "group"] = "",
                 addable: bool = False, title_label: str = "", quick: bool = False,
                 pictures_first: bool = False, people: People | None = None,
                 sessions: Sessions | None = None) -> dict:
    """Everything the page shows, without the videos. ``result_label``: what a result is called
    ("Cause", "Species"). ``lanes``: one row per result or per group under the chart, for records
    that overlap in time. ``addable``: a person can add a record the program missed.
    ``title_label`` ("Text"): the title is what the program read, and a person can correct it.
    ``quick``: the results are buttons ("Same person", "Other person"), for a question that asks
    which one it was. ``pictures_first``: a record opens on its first picture, not on its clip.
    ``people``: a person can say who it was. ``sessions``: a history page over
    several recordings."""
    if len({entry.id for entry in entries}) != len(entries):
        raise ValueError("every entry needs its own id")
    names = [result.name for result in results]
    unknown = {entry.result for entry in entries if entry.result} - set(names)
    unknown |= {total.result for total in totals if total.result} - set(names)
    if unknown:
        raise ValueError(f"not among the results: {', '.join(sorted(unknown))}")
    charts: dict[str, list[Curve]] = {}
    for number, curve in enumerate(curves):
        charts.setdefault(curve.chart or f"#{number}", []).append(curve)
    for same in charts.values():
        if len(same) > 3 or len({curve.unit for curve in same}) > 1:
            raise ValueError("one chart holds at most three curves of one unit")
    if isinstance(start, str):
        start = datetime.fromisoformat(start)
    data = {
        "title": page.title, "note": page.note, "question": page.question, "noun": list(noun),
        "length": round(float(length), 3), "hours": hours,
        "clock": None if start is None else start.replace(tzinfo=None).isoformat(),
        "group": group, "value": None if value is None else {
            "label": value.label, "unit": value.unit, "digits": value.digits,
            "fixable": value.fixable},
        "result": result_label, "lanes": lanes, "addable": addable,
        "titled": title_label, "quick": quick, "pictured": pictures_first,
        "results": [{"name": result.name, "good": result.good, "open": result.open,
                     "counts": result.counts} for result in results],
        "totals": [{"label": total.label, "how": total.how, "result": total.result,
                    "fixed": total.fixed, "limit": total.limit} for total in totals],
        "spans": [{"start": span.start, "end": span.end, "label": span.label} for span in spans],
        "charts": [[{
            "label": curve.label, "unit": curve.unit, "digits": curve.digits,
            "chart": curve.chart, "marks": [[float(level), name] for level, name in curve.marks],
            "points": [[round(t, 3), None if v is None else round(v, 4)]
                       for t, v in thin(curve.points)],
        } for curve in same] for same in charts.values()],
        "clips": [{"title": clip.title, "duration": round(clip.duration, 3)} for clip in clips],
        "entries": [{
            "id": entry.id, "title": entry.title, "start": round(entry.start, 3),
            "end": None if entry.end is None else round(entry.end, 3),
            "at": round(entry.start if entry.at is None else entry.at, 3),
            "value": None if entry.value is None else round(float(entry.value), 6),
            "unit": entry.unit, "result": entry.result, "doubt": entry.doubt, "group": entry.group,
            "facts": {key: str(fact) for key, fact in entry.facts.items()}, "clip": entry.clip,
            "pictures": [[caption, base64.b64encode(jpeg).decode()]
                         for caption, jpeg in entry.pictures],
        } for entry in entries],
    }
    data["key"] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]
    # After the key: these add to the page and change nothing about the records.
    data["people"] = None if people is None else {"name": people.name, "each": people.each}
    data["sessions"] = None if sessions is None else {
        "name": sessions.name, "names": sessions.names, "steps": sessions.steps}
    return data


def write_logbook(out: str | Path, page: LogbookPage, length: float, entries: Sequence[Entry],
                  *, clips: Sequence[Clip] = (), **parts) -> Path:
    """Write the page to ``out``; the other arguments are those of :func:`logbook_data`."""
    data = logbook_data(page, length, entries, clips=clips, **parts)
    return fill_page(TEMPLATE, Path(out), data, clips, page.embed_mb)
