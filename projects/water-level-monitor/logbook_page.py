"""The logbook of the staff: the level over the clock of the place, one record per photo with a
close-up of the waterline that was found, and the readings a person should look at first.

While the photos run, :class:`Album` draws the pictures of each one; :func:`write_page` puts them
with the readings into the shared logbook (``core/logbook.py``). Everything on the page comes from
the reader itself (``level_cm``, ``confidence``, ``reason``), nothing from the manual levels.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from statistics import median

import cv2
import numpy as np
from display import marked
from logic import Reading, Staff

from core.logbook import Curve, Entry, LogbookPage, Span, Total, Value, photo, write_logbook

DARK = 130
"""A photo is dark when 95 of 100 pixels around the staff are below this grey (of 255)."""
CLOSE_WH = (720, 540)
OUTLINE = (20, 10, 14)
WHITE = (251, 238, 241)
AGREED = (249, 142, 165)
DOUBTFUL = (141, 96, 248)

NO_READING = {
    "unclear edge": "no clear edge between the staff and the water",
    "weak match": "the staff was not recognised",
    "staff clipped": "part of the staff is outside the picture",
    "no dry pattern": "no clear markings on the staff",
    "outside band": "the edge is outside the part of the staff it can read",
    "dry to limit": "the staff looks dry down to the lowest level it can read",
    "pattern mismatch": "the markings do not look like those in the low-water photo",
}


def is_dark(image: np.ndarray) -> bool:
    return bool(np.percentile(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 95) < DARK)


def brightened(image: np.ndarray) -> np.ndarray:
    """The picture with its light stretched; for the eye only, the reader gets the photo."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    top = max(20.0, float(np.percentile(grey, 99.5)))
    light = np.clip(image.astype(np.float32) / top, 0, 1) ** 0.8
    return (235 * light).astype(np.uint8)


def words(image: np.ndarray, text: str, x: int, y: int, size: float = 0.56) -> None:
    for colour, thickness in ((OUTLINE, 4), (WHITE, 1)):
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, thickness,
                    cv2.LINE_AA)


def close_up(frame: np.ndarray, staff: Staff, reading: Reading, low: float, high: float,
             light: bool = False) -> np.ndarray:
    """The staff around the waterline, enlarged, with the scale of the calibration beside it.

    Without a waterline it shows the whole part that can be read, from ``low`` to ``high``.
    """
    height, width = frame.shape[:2]
    per_cm = (staff.end[1] - staff.start[1]) / (staff.upper_cm - staff.lower_cm)
    dx = dy = 0
    middle = (low + high) / 2
    tall = (staff.end[1] - staff.start[1]) * 0.36
    if reading.point is not None:
        middle = reading.cm
        x, y = staff.point((staff.upper_cm - middle) / (staff.upper_cm - staff.lower_cm))
        dx, dy = reading.point[0] - x, reading.point[1] - y
    else:
        tall = max(tall, (high - low) * per_cm * 1.15)
    scale = CLOSE_WH[1] / tall
    x, y = staff.point((staff.upper_cm - middle) / (staff.upper_cm - staff.lower_cm))
    x, y = x + dx, y + dy
    move = np.float32([[scale, 0, CLOSE_WH[0] / 2 - scale * x],
                       [0, scale, CLOSE_WH[1] / 2 - scale * y]])
    out = cv2.warpAffine(frame, move, CLOSE_WH, flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=OUTLINE)
    if light:
        # Enlarged night noise hides the marks, so it is smoothed a little.
        out = brightened(cv2.GaussianBlur(out, (0, 0), scale * 0.8))

    # The scale: where a level lies in this picture, by the same line the reader uses.
    def row(cm: float) -> int:
        return round(scale * (staff.start[1] + dy + (staff.upper_cm - cm) * per_cm - y)
                     + CLOSE_WH[1] / 2)

    span = tall / per_cm
    label = next((s for s in (1, 2, 5, 10, 20, 50, 100) if span / s <= 7), 200)
    tick = label / 5 if label > 2 else label / 2
    left = CLOSE_WH[0] - 104
    out[:, left:] = (out[:, left:] * 0.32).astype(np.uint8)
    for k in range(int(np.ceil((middle - span / 2) / tick)),
                   int(np.floor((middle + span / 2) / tick)) + 1):
        long = abs(k * tick / label - round(k * tick / label)) < 1e-6
        at = row(k * tick)
        cv2.line(out, (left, at), (left + (26 if long else 13), at), WHITE, 2 if long else 1,
                 cv2.LINE_AA)
        if long and 12 < at < CLOSE_WH[1] - 6:
            words(out, f"{k * tick:g}", left + 34, at + 6)
    words(out, "cm", CLOSE_WH[0] - 34, 22, 0.5)

    if reading.point is not None:
        colour = AGREED if reading.confidence == "strong" else DOUBTFUL
        centre, half = CLOSE_WH[0] // 2, round(scale * staff.width * 0.95)
        at = row(reading.cm)
        for a, b in ((centre - half - 134, centre - half), (centre + half, left - 6)):
            for shade, thickness in ((OUTLINE, 6), (colour, 3)):
                cv2.line(out, (a, at), (b, at), shade, thickness, cv2.LINE_AA)
        words(out, f"{reading.cm:.1f} cm", 14, at + 7, 0.72)
    return out


class Album:
    """The pictures of the photos, as JPEG. When there are more photos than ``most``, only every
    second (fourth, ...) keeps its pictures; the readings themselves are all on the page."""

    def __init__(self, staff: Staff, low: float, high: float, most: int = 120) -> None:
        self.staff, self.low, self.high, self.most = staff, low, high, most
        self.every = 1
        self.pictures: dict[int, list[tuple[str, bytes]]] = {}

    def add(self, index: int, frame: np.ndarray, reading: Reading) -> None:
        if index % self.every:
            return
        found = reading.point is not None
        accent = AGREED if reading.confidence == "strong" else DOUBTFUL
        near = "Close to the waterline" if found else "The part it can read"
        plain = close_up(frame, self.staff, reading, self.low, self.high)
        x, y = self.staff.point(0.7)
        reach = 3 * self.staff.width
        around = frame[max(0, y - reach):y + reach, max(0, x - reach):x + reach]
        shots = [(near, photo(plain))]
        dark = is_dark(around)
        if dark:  # at night the photo as taken is almost black
            light = close_up(frame, self.staff, reading, self.low, self.high, light=True)
            shots = [(f"{near}, brightened", photo(light)), (f"{near}, as taken", photo(plain))]
            frame = brightened(frame)
        whole = marked(frame, reading, self.staff, accent)
        shots.append((f"Whole photo{', brightened' if dark else ''}", photo(whole, 640)))
        self.pictures[index] = shots
        while len(self.pictures) > self.most:
            self.every *= 2
            self.pictures = {k: v for k, v in self.pictures.items() if k % self.every == 0}


def doubt(row: dict) -> str:
    """Why a person should look at this photo, from the reason the reader gave."""
    level, second = row["level_cm"], row["contrast_only_cm"]
    if level is None:
        return f"no reading: {NO_READING.get(row['status'], row['status'])}"
    if row["confidence"] == "strong":
        return ""
    if row["reason"] == "possible reflection":
        if second is None:
            return "may be a mirror image in the water: the second method found no waterline"
        return ("may be a mirror image in the water: the second method reads "
                f"{difference(second, level)}")
    return {
        "weak alignment": "the staff is hard to make out in this photo",
        "weak transition": "the change from the staff to the water is weak",
        "contrast only": "read by contrast only, without a low-water photo: a mirror image in the "
                         "water can fool it",
    }.get(row["reason"], row["reason"])


def difference(second: float, level: float) -> str:
    gap = round(second, 1) - round(level, 1)
    return f"{abs(gap):.1f} cm {'higher' if gap > 0 else 'lower'}" if abs(gap) >= 0.05 \
        else "the same level"


def facts(row: dict) -> dict[str, str]:
    level, second = row["level_cm"], row["contrast_only_cm"]
    out = {"Evidence": {"strong": "strong, both methods agree", "review": "weak, look at the photo"}
           .get(row["confidence"], "no reading")}
    if row["reason"] == "contrast only":
        out["Second method"] = "not used"
    elif second is None:
        out["Second method"] = "found no waterline"
    else:
        out["Second method"] = f"{second:.1f} cm, " + (
            "not used as a reading" if level is None else difference(second, level))
    if row["match"] is not None:
        out["Staff recognised, weak under 0.65"] = f"{row['match']:.2f}"
    if row["pattern_drop"] is not None:
        out["Edge at the water, weak under 0.45"] = f"{row['pattern_drop']:.2f}"
    return out


def part_of_day(moment: datetime) -> str:
    hour = moment.hour
    return ("Night, before 6:00" if hour < 6 else "Morning, 6:00 to 12:00" if hour < 12 else
            "Afternoon, 12:00 to 18:00" if hour < 18 else "Evening, after 18:00")


def usual_step(rows: Sequence[dict]) -> float:
    """The usual time between two photos, in seconds."""
    steps = [b["elapsed_s"] - a["elapsed_s"] for a, b in pairwise(rows)]
    return median(steps) if steps else 0.0


def holes(rows: Sequence[dict]) -> tuple[list[Span], int]:
    """The stretches without a level: photos that were not read, and photos that are missing from
    a time lapse whose clock is known (with their number)."""
    step, end = usual_step(rows), rows[-1]["elapsed_s"]
    spans, missing = [], 0

    def add(start: float, stop: float, label: str) -> None:
        start, stop = max(0.0, start), min(end, stop)
        if spans and spans[-1].label == label and start <= spans[-1].end + 1e-3 + step / 20:
            spans[-1].end = stop
        else:
            spans.append(Span(start, stop, label))

    for number, row in enumerate(rows):
        at = row["elapsed_s"]
        if number and row["captured_at"] and step:
            before = rows[number - 1]["elapsed_s"]
            if at - before > 1.5 * step:
                add(before + step / 2, at - step / 2, "no photo")
                missing += round((at - before) / step) - 1
        if row["level_cm"] is None:
            add(at - step / 2, at + step / 2, "no reading")
    return spans, missing


def moment(row: dict, days: bool) -> str:
    """The time of a photo, as the page writes it."""
    if row["captured_at"]:
        when = datetime.fromisoformat(row["captured_at"])
        return f"{when.day} {when:%b, %H:%M}" if days else f"{when:%H:%M}"
    seconds = int(row["elapsed_s"] + 1e-6)
    return f"{seconds // 60}:{seconds % 60:02d}"


def write_page(out: Path, page: LogbookPage, rows: Sequence[dict], album: Album) -> Path:
    """``rows``: the readings of the pipeline, one per photo."""
    clock = [datetime.fromisoformat(row["captured_at"]) for row in rows if row["captured_at"]]
    clock = clock if len(clock) == len(rows) else []
    days = bool(clock) and clock[0].date() != clock[-1].date()
    spans, missing = holes(rows)

    points: list[tuple[float, float | None]] = []
    for row in rows:
        if any(span.label == "no photo" and points and points[-1][0] < span.start < row["elapsed_s"]
               for span in spans):
            points.append(((points[-1][0] + row["elapsed_s"]) / 2, None))
        points.append((row["elapsed_s"], row["level_cm"]))
    curve = Curve("Water level", "cm", points, marks=[
        (album.high, f"Highest level it can read, {album.high:.2f}"),
        (album.low, f"Lowest level it can read, {album.low:.2f}")])

    noun = ("photo", "photos") if clock else ("reading", "readings")
    entries = []
    for number, row in enumerate(rows):
        group = ""
        if clock:
            when = clock[number]
            group = f"{when.day} {when:%b %Y}" if days else part_of_day(when)
        entries.append(Entry(
            str(row["frame"]), f"{noun[0].capitalize()} {number + 1}", start=row["elapsed_s"],
            value=row["level_cm"], doubt=doubt(row), group=group, facts=facts(row),
            pictures=album.pictures.get(row["frame"], ())))

    read = [row for row in rows if row["level_cm"] is not None]
    count = f"{noun[1].capitalize()} with a level"
    if read:
        count += f", latest at {moment(read[-1], days)}"
    if missing:
        count += f"; {missing} missing"
    totals = [Total("Highest", "max")]
    if read:
        totals += [Total("Time of the highest", "when_max"), Total("Lowest", "min"),
                   Total("Time of the lowest", "when_min"),
                   Total("Latest", "last")]
    totals.append(Total(count, fixed=f"{len(read)} of {len(rows)}"))
    return write_logbook(
        out, page, rows[-1]["elapsed_s"], entries, curves=[curve], totals=totals,
        value=Value("Level", "cm", fixable=True), noun=noun, spans=spans,
        group=("Day" if days else "Part of the day") if clock else "",
        start=clock[0] if clock else None)
