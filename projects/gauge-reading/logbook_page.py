"""The logbook of the gauges: their curves with the alarm limits, one record per alarm with the
worst moment, a regular reading of every gauge, and the stretches a person has to read
themselves, each with the dial close up, in the shared logbook (``core/logbook.py``).

While the video runs, :class:`Album` keeps the pictures of the moments that become records;
:func:`write_page` puts them with the readings on the page. Every number and every doubt comes
from the reader (``logic.py``); the page decides nothing about alarms.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from logic import AlarmEvent, Dial, Reading, clock_to_image

from core.finder import Clip
from core.logbook import (
    Curve,
    Entry,
    LogbookPage,
    Result,
    Span,
    Total,
    Value,
    photo,
    write_logbook,
)

if TYPE_CHECKING:
    from pipeline import GaugeState

NEW, REAL, FALSE, READING = "new alarm", "real alarm", "false alarm", "reading"
RESULTS = [Result(NEW, open=True), Result(REAL), Result(FALSE, counts=False),
           Result(READING, counts=False)]
"""An alarm waits until a person says which it was. The totals are about alarms, so a reading
only counts where a total asks for readings."""

FAST = 0.5
"""A needle that covers this share of its scale in a second may be blurred: the largest errors
of the sample are on its fastest sweeps (README, "Measured")."""
JUMP_SHARE, JUMP_SPEED = 0.1, 3.0
"""A jump: a tenth of the scale or more from one frame to the next, at three scales a second or
more. The fastest sweep of the sample makes 1.3."""
BEYOND = 0.01
"""How far outside its marks (as a share of the scale) a reading may be without a word."""
LOST_SECONDS, BRIDGE_SECONDS = 0.2, 1.0
"""A gauge that cannot be read for this long becomes a record; two such stretches with less than
a second between them are one."""

VIEW_WH = (720, 540)
OUTLINE, WHITE = (20, 10, 14), (251, 238, 241)
SURE, UNSURE, MARK = (249, 142, 165), (141, 96, 248), (0, 220, 255)


# -- one gauge at one moment -------------------------------------------------------------------


@dataclass(frozen=True)
class Shot:
    """One gauge on one frame."""

    t: float
    frame: np.ndarray
    dial: Dial
    """Where the dial is on this frame."""
    reading: Reading
    value: float | None
    sure: bool
    """Read with at least the gauge's ``min_confidence``."""
    speed: float = 0.0
    """How fast the needle moves, in scales a second."""


def amount(value: float, gauge: GaugeState) -> str:
    decimals = gauge.config.decimals
    return f"{round(value, decimals) + 0.0:.{decimals}f} {gauge.config.unit}".strip()


def scale_ends(gauge: GaugeState) -> tuple[float, float]:
    """The lowest and the highest value the gauge was given a mark for."""
    values = gauge.calibration.values
    return float(values.min()), float(values.max())


def doubts(shot: Shot, gauge: GaugeState) -> list[str]:
    """Why a reading could be wrong, from what the reader itself knows about it."""
    low, high = scale_ends(gauge)
    room, found = BEYOND * (high - low), []
    if not low - room <= shot.value <= high + room:
        end, word = (low, "under") if shot.value < low else (high, "over")
        found.append(f"{word} {amount(end, gauge)}, the last mark it was given, so the scale is "
                     "only continued there")
    if shot.speed > FAST:
        found.append("the needle was moving fast, so it can be blurred")
    return found


def facts(shot: Shot, gauge: GaugeState) -> dict[str, str]:
    reading, config = shot.reading, gauge.config
    own, other, how = reading.clock_deg, reading.direction_clock_deg, "by its direction"
    if config.read == "direction":
        own, other, how = other, own, "where it crosses the ticks"
    out = {"Confidence": f"{reading.confidence:.2f}"}
    if other is not None:
        out["Read the other way"] = f"{amount(gauge.calibration.value(other), gauge)} {how}"
    if own is not None:
        out["Needle angle"] = f"{own:.1f}°"
    return out


# -- pictures ----------------------------------------------------------------------------------


def dial_view(shot: Shot, gauge: GaugeState, drawn: bool = True) -> np.ndarray:
    """The dial, enlarged. ``drawn``: with the marks it is read by, a thin line along the needle,
    a ring where that line crosses the tick circle, and the value."""
    height, width = shot.frame.shape[:2]
    ratio, dial = VIEW_WH[0] / VIEW_WH[1], shot.dial
    h = min(2.6 * dial.radius, height, width / ratio)
    w = h * ratio
    left = float(np.clip(dial.cx - w / 2, 0, width - w))
    top = float(np.clip(dial.cy - h / 2, 0, height - h))
    scale = VIEW_WH[1] / h
    move = np.array([[scale, 0.0, -scale * left], [0.0, scale, -scale * top]])
    view = cv2.warpAffine(shot.frame, move, VIEW_WH,
                          flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    if not drawn:
        return view

    def spot(point: Sequence[float]) -> tuple[int, int]:
        return round(scale * (point[0] - left)), round(scale * (point[1] - top))

    def line(a: Sequence[float], b: Sequence[float], colour, thickness: int) -> None:
        for ink, thick in ((OUTLINE, thickness + 2), (colour, thickness)):
            cv2.line(view, spot(a), spot(b), ink, thick, cv2.LINE_AA)

    def words(text: str, x: float, y: float, size: float) -> None:
        for ink, thick in ((OUTLINE, 5), (WHITE, 2 if size > 0.8 else 1)):
            cv2.putText(view, text, (round(x), round(y)), cv2.FONT_HERSHEY_SIMPLEX, size, ink,
                        thick, cv2.LINE_AA)

    for mark in gauge.config.calibration:
        angle = clock_to_image(mark.angle)
        line(dial.point_at(angle, 1.03), dial.point_at(angle, 1.11), MARK, 3)
        (wide, tall), _ = cv2.getTextSize(f"{mark.value:g}", cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        x, y = spot(dial.point_at(angle, 1.14))  # and the text beyond it, away from the dial
        x += (wide / 2 + 4) * math.cos(math.radians(angle))
        y += (tall / 2 + 4) * math.sin(math.radians(angle))
        words(f"{mark.value:g}", x - wide / 2, y + tall / 2, 0.5)
    reading, colour = shot.reading, SURE if shot.sure else UNSURE
    if reading.found and reading.tip is not None and reading.inner is not None:
        cv2.line(view, spot(reading.inner), spot(reading.tip), colour, 2, cv2.LINE_AA)
        for ink, thick in ((OUTLINE, 5), (colour, 2)):
            cv2.circle(view, spot(reading.tip), 9, ink, thick, cv2.LINE_AA)
    text = "no needle found" if shot.value is None else amount(shot.value, gauge)
    if shot.value is not None and not shot.sure:
        text += " ?"
    (wide, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.rectangle(view, (0, 0), (wide + 28, 48), OUTLINE, -1)  # a neighbour's numbers end here
    words(text, 14, 34, 0.9)
    return view


def pictures(shot: Shot, gauge: GaugeState, caption: str = "As it was read"
             ) -> list[tuple[str, bytes]]:
    return [(caption, photo(dial_view(shot, gauge))),
            ("The dial alone", photo(dial_view(shot, gauge, drawn=False)))]


# -- while the video runs ----------------------------------------------------------------------


@dataclass
class Worst:
    """The moment of an alarm with the worst reading."""

    at: float
    doubts: list[str]
    facts: dict[str, str]
    pictures: list[tuple[str, bytes]]


class Album:
    """Makes the records that need a look at the frame. Call :meth:`add` once per frame, after
    the gauges were read; ``every_s``: seconds between two regular readings. With more than
    ``most`` of these only every second (fourth, ...) round is kept, and no more than ``most``
    of the other records carry pictures."""

    def __init__(self, gauges: Sequence[GaugeState], fps: float, every_s: float,
                 most: int = 120) -> None:
        self.gauges, self.frame_s, self.every_s, self.most = gauges, 1 / fps, every_s, most
        self.step = 1
        self.rounds: dict[int, list[tuple[int, Entry]]] = {}
        self.trouble: list[tuple[int, Entry]] = []
        """Jumps and stretches without a reading, with the number of the gauge."""
        self.alarms: dict[tuple[str, str, float], Worst] = {}
        """``(gauge, alarm, start)`` -> its worst moment."""
        self._due = [0] * len(gauges)
        self._before: dict[int, Shot] = {}
        self._lost: dict[int, Entry] = {}
        self._worst: dict[tuple[int, int], Shot] = {}

    def add(self, frame: np.ndarray, t: float) -> None:
        for number, gauge in enumerate(self.gauges):
            _, value, sure = gauge.history[-1]
            before, speed = self._before.get(number), 0.0
            if sure and before is not None:
                low, high = scale_ends(gauge)
                speed = abs(value - before.value) / (high - low) / (t - before.t)
            shot = Shot(t, frame, gauge.dial.shifted(*gauge.reading.shift), gauge.reading, value,
                        sure, speed)
            self._watch_alarms(number, gauge, shot)
            if sure:
                self._regular(number, gauge, shot)
                if before is not None:
                    self._jump(number, gauge, before, shot)
                self._before[number] = shot
            else:
                self._not_read(number, gauge, shot)

    def _shoot(self, shot: Shot, gauge: GaugeState, caption: str) -> list[tuple[str, bytes]]:
        carried = len(self.alarms) + sum(bool(entry.pictures) for _, entry in self.trouble)
        return pictures(shot, gauge, caption) if carried < self.most else []

    def _regular(self, number: int, gauge: GaugeState, shot: Shot) -> None:
        turn = int(shot.t / self.every_s + 1e-6)
        if turn < self._due[number]:
            return
        self._due[number] = turn + 1
        if turn % self.step:
            return
        self.rounds.setdefault(turn, []).append((number, Entry(
            "", "", start=shot.t, value=shot.value, result=READING,
            doubt="; ".join(doubts(shot, gauge)), facts=facts(shot, gauge),
            pictures=pictures(shot, gauge))))
        while sum(map(len, self.rounds.values())) > self.most and len(self.rounds) > 1:
            self.step *= 2
            self.rounds = {k: v for k, v in self.rounds.items() if k % self.step == 0}

    def _jump(self, number: int, gauge: GaugeState, before: Shot, shot: Shot) -> None:
        share = shot.speed * (shot.t - before.t)
        if share < JUMP_SHARE or shot.speed < JUMP_SPEED:
            return
        last = next((e for n, e in reversed(self.trouble) if n == number and e.title == "Jump"),
                    None)
        if last is not None and shot.t - last.end <= BRIDGE_SECONDS:
            last.end = shot.t
            return
        self.trouble.append((number, Entry(
            "", "Jump", start=before.t, end=shot.t, at=shot.t, value=shot.value, result=READING,
            doubt=f"jumped from {amount(before.value, gauge)} to {amount(shot.value, gauge)} in "
                  f"{shot.t - before.t:.2f} s, too fast for a needle",
            facts=facts(shot, gauge),
            pictures=[*self._shoot(shot, gauge, "After the jump")[:1],
                      *self._shoot(before, gauge, "Before it")[:1]])))

    def _not_read(self, number: int, gauge: GaugeState, shot: Shot) -> None:
        last = self._lost.get(number)
        if last is None or shot.t - last.end > BRIDGE_SECONDS:
            if shot.value is None:
                why = "the needle was not found"
            else:
                why = (f"the needle is unclear: perhaps {amount(shot.value, gauge)}, with a "
                       f"confidence of {shot.reading.confidence:.2f} where "
                       f"{gauge.config.min_confidence:.2f} is needed")
            last = self._lost[number] = Entry(
                "", "Not read", start=shot.t, end=shot.t, at=shot.t, result=READING, doubt=why,
                facts=facts(shot, gauge))
        last.end = shot.t + self.frame_s
        if last.end - last.start >= LOST_SECONDS - 1e-9 \
                and not any(entry is last for _, entry in self.trouble):
            last.at, last.pictures = shot.t, self._shoot(shot, gauge, "Not read here")
            self.trouble.append((number, last))

    def _watch_alarms(self, number: int, gauge: GaugeState, shot: Shot) -> None:
        for place, alarm in enumerate(gauge.alarms):
            key = (number, place)
            peak = alarm.peak
            if peak is None:  # nothing beyond the limit, or an alarm that ended on this frame
                self._keep(key)
            elif shot.sure and shot.value == peak and (
                    key not in self._worst or self._worst[key].value != peak):
                self._worst[key] = shot

    def _keep(self, key: tuple[int, int]) -> None:
        """Let go of the worst moment; keep it when it belongs to an alarm that was raised."""
        shot = self._worst.pop(key, None)
        gauge = self.gauges[key[0]]
        events = gauge.alarms[key[1]].events
        if shot is None or not events or not events[-1].start_s <= shot.t <= events[-1].end_s:
            return
        event = events[-1]
        self.alarms[event.gauge, event.alarm, event.start_s] = Worst(
            shot.t, doubts(shot, gauge), facts(shot, gauge),
            self._shoot(shot, gauge, "The worst moment"))

    def close(self) -> None:
        """At the end of the video, after the open alarms were ended."""
        for key in list(self._worst):
            self._keep(key)


# -- the page ----------------------------------------------------------------------------------


def capital(name: str) -> str:
    return name[:1].upper() + name[1:]


def alarm_entry(event: AlarmEvent, gauge: GaugeState, worst: Worst | None) -> Entry:
    config = next(a for a in gauge.config.alarms if a.name == event.alarm)
    over = config.above is not None
    limit = f"{'over' if over else 'under'} {config.above if over else config.below:g}"
    clear = config.above if over else config.below
    clear = clear if config.clear is None else config.clear
    unit = gauge.config.unit
    lasted = f"{event.end_s - event.start_s:.1f} s"
    limit = f"{limit} {unit}".strip()
    own = {"Limit": f"{limit}, off again {'under' if over else 'over'} {clear:g}",
           "Raised": f"at {event.raised_s:.2f} s of the recording"}
    if event.open:
        own["At the end"] = "still on"
    reasons = [f"{limit} for {lasted}: real or false?", *(worst.doubts if worst else [])]
    return Entry("", f"Alarm, {event.alarm}", start=event.start_s, end=event.end_s,
                 at=event.start_s if worst is None else worst.at, value=event.peak, result=NEW,
                 doubt="; ".join(reasons), facts={**(worst.facts if worst else {}), **own},
                 pictures=worst.pictures if worst else (), clip=0)


def curves(gauges: Sequence[GaugeState]) -> list[Curve]:
    """One chart per unit, with at most three gauges in each."""
    units: dict[str, list[GaugeState]] = {}
    for gauge in gauges:
        units.setdefault(gauge.config.unit, []).append(gauge)
    found = []
    for unit, same in units.items():
        for first in range(0, len(same), 3):
            together = same[first:first + 3]
            names = [capital(gauge.name) for gauge in together]
            for gauge, name in zip(together, names, strict=True):
                marks = []
                for alarm in gauge.config.alarms:
                    word, level = ("over", alarm.above) if alarm.above is not None else (
                        "under", alarm.below)
                    text = f"{alarm.name} {word} {level:g}"
                    marks.append((level, capital(text) if len(together) == 1
                                  else f"{name}: {text}"))
                found.append(Curve(
                    name, unit, [(t, value if sure else None) for t, value, sure
                                 in gauge.history], marks,
                    chart=", ".join(names) if len(together) > 1 else "",
                    digits=gauge.config.decimals))
    return found


def totals(gauges: Sequence[GaugeState], one_unit: bool) -> list[Total]:
    rows = []
    if any(gauge.alarms for gauge in gauges):
        rows += [Total("Alarms"), Total("Not confirmed yet", result=NEW),
                 Total("Time in alarm", "time"), Total("Longest alarm", "longest")]
    if one_unit:
        rows.append(Total("Latest reading", "last", READING))
    for gauge in gauges[:3]:
        low = bool(gauge.config.alarms) and all(a.below is not None for a in gauge.config.alarms)
        extreme = gauge.stats()["min" if low else "max"]
        rows.append(Total(f"{capital(gauge.name)}, {'min' if low else 'max'}",
                          fixed="none" if extreme is None else amount(extreme, gauge)))
    return rows


def write_page(out: Path, page: LogbookPage, album: Album, events: Sequence[AlarmEvent],
               seconds: float, video: Path) -> Path:
    """``events``: the alarms of all gauges, ended; ``video``: the annotated one."""
    gauges = album.gauges
    album.close()
    numbers = {gauge.name: number for number, gauge in enumerate(gauges)}
    one_unit = len({gauge.config.unit for gauge in gauges}) == 1

    records = [record for turn in album.rounds.values() for record in turn]
    for count, (_, entry) in enumerate(records, start=1):
        entry.id, entry.title = f"r{count}", f"Reading {count}"
    for count, (_, entry) in enumerate(album.trouble, start=1):
        entry.id, entry.clip, entry.end = f"t{count}", 0, min(entry.end, seconds)
    records = records + album.trouble
    for count, event in enumerate(events, start=1):
        number = numbers[event.gauge]
        entry = alarm_entry(event, gauges[number],
                            album.alarms.get((event.gauge, event.alarm, event.start_s)))
        entry.id, entry.title = f"a{count}", entry.title.replace("Alarm", f"Alarm {count}", 1)
        records.append((number, entry))
    records.sort(key=lambda record: (record[1].start, record[0]))
    for number, entry in records:
        entry.unit = gauges[number].config.unit
        entry.group = capital(gauges[number].name) if len(gauges) > 1 else ""

    clips = [Clip("The recording", video, seconds)] if video.is_file() else []
    if not clips:
        for _, entry in records:
            entry.clip = None
    return write_logbook(
        out, page, seconds, [entry for _, entry in records], clips=clips, curves=curves(gauges),
        totals=totals(gauges, one_unit), results=RESULTS, result_label="Kind",
        value=Value("Reading", gauges[0].config.unit if one_unit else "",
                    digits=max(gauge.config.decimals for gauge in gauges), fixable=True),
        group="Gauge" if len(gauges) > 1 else "", noun=("record", "records"), lanes="result",
        spans=[Span(entry.start, entry.end, f"{capital(gauges[number].name)} not read")
               for number, entry in album.trouble if entry.title == "Not read"
               and math.isfinite(entry.end)])
