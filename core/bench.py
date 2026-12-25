"""A decision bench: a page for a person who must choose between options that were measured on the
same recordings (model sizes, trackers, settings), or say how bad a picture may get.

A project hands over the options (:class:`Option`), what was measured on them (:class:`Measure`)
and the recordings (:class:`Scene`), each with what every option did there (:class:`Outcome`: the
count, its events, its boxes with their ids), and :func:`write_bench` puts everything into one
HTML file (``bench.html``) that opens with a double click and needs no server::

    write_bench(
        out, BenchPage(title="Which model size"),
        options=[Option("n", "nano"), Option("m", "medium")],
        measures=[Measure("cpu", "On a CPU", "pictures/s", better="high")],
        scenes=[Scene("street", "Street", fps=30, width=1280, height=720, frames=395,
                      clip=clip.take(), every=clip.every, scale=clip.scale, truth=(17, 20),
                      outcomes={"n": Outcome(16, values={"cpu": 17.2}, events=[...], tracks=...),
                                "m": Outcome(18, ...)})])

On the page a person

* says what they need: how far the count may be off, a limit for any measure. Options that fail
  are struck out with the reason, and the one to take is named with the reason. There is no
  score: only the measured numbers and the person's limits;
* puts two options side by side on the same picture, with a list of the moments where they
  disagree (one counted something, one changed an id, one found something, the other did not),
  worked out in the page for any two options, and says who is right. For a video that nobody has
  counted, these answers are the only accuracy there is;
* with ``conditions`` (:class:`Condition`: options in order, mild to severe) sees them as a grid
  with a picture of each, where the count leaves the allowed error, and marks which one looks
  like their own camera today: an acceptance sheet per scene;
* prints a sheet or saves a table.

A measure that was not taken is shown as not known, never as passed. Every number carries where it
was measured (``Measure.source``, ``Outcome.sources``). Answers and limits stay in the browser.
``projects/{model-comparison,tracker-comparison,stress-test}/bench_page.py`` are the users.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Self

import cv2
import numpy as np
from pydantic import Field, model_validator

from core.config import StrictModel
from core.desk import THEME, script_json
from core.recording import PLAYER, PageClip, data_key
from core.video import VideoInfo

TEMPLATE = Path(__file__).with_name("bench.html")
NO_TRACKS = np.zeros((0, 6))

Better = Literal["low", "high"]


# -- what a config can say -------------------------------------------------------------------


class SceneText(StrictModel):
    """How a recording is called on the page."""

    title: str = ""
    noun: tuple[str, str] = ("object", "objects")
    """What is counted there, one and many."""
    credit: str = ""
    """Where the recording is from, and its licence."""


class Question(StrictModel):
    """A usual question: one click fills in the limits."""

    text: str
    within: float = Field(1, ge=0)
    percent: float = Field(0, ge=0)
    """The allowed error, as in :class:`BenchPage`."""
    limits: dict[str, float] = Field(default_factory=dict)
    """``measure key: limit``, at most or at least as the measure says."""
    prefer: str = ""
    """Of the options that pass, the best in this measure is taken; empty: the smallest error."""


class Figures(StrictModel):
    """Published values of one measure."""

    values: dict[str, float]
    """``option id: value``."""
    source: str
    """Where and how they were measured. Shown with every number."""
    scenes: list[str] = Field(default_factory=list)
    """The recordings they hold for; empty: every one."""


class Published(StrictModel):
    """A measure that this run did not take, with figures published earlier."""

    key: str
    label: str
    unit: str = ""
    better: Better = "low"
    digits: int = Field(1, ge=0)
    from_ms: bool = False
    """The values are milliseconds a picture; the page shows pictures a second."""
    figures: list[Figures] = Field(min_length=1)


class BenchPage(StrictModel):
    """What the page says and how it carries the videos."""

    title: str = "Decision bench"
    note: str = ""
    """Under the title. Web addresses become links."""
    scenes: dict[str, SceneText] = Field(default_factory=dict)
    questions: list[Question] = Field(default_factory=list)
    within: float = Field(1, ge=0)
    """The count may be off by this many ..."""
    percent: float = Field(0, ge=0)
    """... or by this share of the right count, whichever is more."""
    published: list[Published] = Field(default_factory=list)
    width: int = Field(960, ge=160)
    fps: float = Field(15, gt=0)
    crf: int = Field(30, ge=0, le=51)
    embed_mb: float = Field(40, ge=0)
    """Videos up to this much in all are put into the page; larger ones are written next to it."""

    @model_validator(mode="after")
    def _keys(self) -> BenchPage:
        keys = [measure.key for measure in self.published]
        if len(set(keys)) != len(keys):
            raise ValueError("published measures need different keys")
        return self

    def other_video(self, note: str = "") -> Self:
        """The page for a recording that the config does not know: nothing about the samples."""
        return self.model_copy(update={"note": note, "scenes": {}, "published": []})

    def text(self, scene: str) -> SceneText:
        """The words for a recording; one that the config does not know goes by its name."""
        words = self.scenes.get(scene) or SceneText()
        return words if words.title else words.model_copy(update={"title": scene})

    def published_measures(self) -> list[Measure]:
        return [Measure(m.key, m.label, m.unit, m.better, m.digits) for m in self.published]

    def published_values(self, scene: str, option: str) -> tuple[dict[str, float], dict[str, str]]:
        """``(values, sources)`` of one option on one recording, by measure key."""
        values, sources = {}, {}
        for measure in self.published:
            for figures in measure.figures:
                if option not in figures.values or (figures.scenes and scene not in figures.scenes):
                    continue
                value = figures.values[option]
                values[measure.key] = 1000 / value if measure.from_ms else value
                ms = f"{value:g} ms a picture. " if measure.from_ms else ""
                sources[measure.key] = ms + figures.source
        return values, sources


# -- what a project hands over ---------------------------------------------------------------


@dataclass
class Measure:
    """Something measured on every option besides its count."""

    key: str
    label: str
    unit: str = ""
    better: Better = "low"
    """Which way is better. A limit means "at most" for ``low`` and "at least" for ``high``."""
    digits: int = 1
    total: Literal["worst", "sum"] = "worst"
    """Over several recordings: the worst one (a speed), or all together (broken ids)."""
    source: str = ""


@dataclass
class Option:
    """Something a person can choose."""

    id: str
    label: str
    short: str = ""
    """For labels in the picture; default: ``label``."""
    note: str = ""


@dataclass
class Event:
    """One thing an option counted."""

    frame: int
    id: int
    kind: str = ""
    """``in``, ``out``, ``far->left``: only events of one kind can be the same one."""
    box: Sequence[float] | None = None
    """x0, y0, x1, y1 in pixels of the recording; default: the box of ``id`` at that frame."""


@dataclass
class Outcome:
    """What one option did on one recording."""

    count: int | None = None
    parts: Mapping[str, int] = field(default_factory=dict)
    """The count by direction or movement."""
    values: Mapping[str, float] = field(default_factory=dict)
    """``measure key: value``. Leave out what was not measured."""
    sources: Mapping[str, str] = field(default_factory=dict)
    """Where a value was measured, when that differs from ``Measure.source``."""
    events: Sequence[Event] = ()
    tracks: np.ndarray = field(default_factory=lambda: NO_TRACKS)
    """``(n, 6)``: frame, id, x0, y0, x1, y1 in pixels of the recording."""
    step: int = 1
    """It only got every ``step``-th picture; its boxes stay until the next one."""
    spread: tuple[int, int] | None = None
    """Lowest and highest count over repeated runs, when there were several. A level of a
    condition is accepted only when all of them are within the allowed error."""
    facts: Mapping[str, str] = field(default_factory=dict)
    look: bytes = b""
    """JPEG: the picture this option got, when it is not the recording itself."""
    close: bytes = b""
    """JPEG: a part of that picture in full detail, for the grid of ``conditions``. The same
    moment and place for every option: in a small whole picture mild damage does not show."""
    looks: Mapping[tuple[int, int], bytes] = field(default_factory=dict)
    """JPEGs of that at moments that matter: ``(frame, id)`` of an event of this option, or of an
    event of the baseline that this option does not have."""


@dataclass
class Scene:
    """One recording on which the options were measured."""

    id: str
    title: str
    fps: float
    width: int
    height: int
    frames: int
    outcomes: Mapping[str, Outcome]
    clip: bytes = b""
    """A small copy of the video (``core.recording.PageClip``), every ``every``-th picture ..."""
    every: int = 1
    scale: float = 1.0
    """... this much smaller than the recording."""
    truth: tuple[int, int] | None = None
    """The right count, as a range. A person can type one in for a recording without it."""
    truth_source: str = ""
    noun: tuple[str, str] = ("object", "objects")
    credit: str = ""
    lines: Sequence[Sequence[Sequence[float]]] = ()
    """Counting lines, ``(start, end)`` in pixels."""
    areas: Sequence[Sequence[Sequence[float]]] = ()
    tolerance: float = 1.0
    """Two options' events of one kind this close in time (seconds) are the same event ..."""
    by_place: bool = False
    """... if they also happened at the same place (for counts that are not about a line)."""
    thumb: bytes = b""


@dataclass
class Condition:
    """Options in order, mild to severe: levels of one kind of damage."""

    name: str
    label: str
    levels: Sequence[tuple[str, str]]
    """``(option id, short name of the level)``."""
    about: str = ""


# -- pictures ----------------------------------------------------------------------------------


def jpeg(image: np.ndarray, width: int, quality: int = 74) -> bytes:
    """``image`` (BGR) as a JPEG, at most ``width`` wide."""
    if image.shape[1] > width:
        size = (width, max(1, round(image.shape[0] * width / image.shape[1])))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("the picture could not be encoded")
    return data.tobytes()


def around(box: Sequence[float], width: int, height: int, share: float = 0.3
           ) -> tuple[int, int, int, int]:
    """A 16:9 part of a ``width`` x ``height`` picture with ``box`` in the middle, at least
    ``share`` of the picture wide: left, top, right, bottom."""
    x0, y0, x1, y1 = (float(v) for v in box)
    w = max(width * share, (x1 - x0) * 2.0, (y1 - y0) * 1.5 * 16 / 9)
    w = min(w, width, height * 16 / 9)
    h = w * 9 / 16
    left = min(max((x0 + x1 - w) / 2, 0), width - w)
    top = min(max((y0 + y1 - h) / 2, 0), height - h)
    return int(left), int(top), round(left + w), round(top + h)


class Recorder:
    """Keeps a small copy of the video and one picture for the list while a project runs."""

    def __init__(self, page: BenchPage, info: VideoInfo) -> None:
        self.info = info
        self.clip = PageClip(info, page.width, page.fps, page.crf)
        self.frames = 0
        self.told = False
        """There is a telling picture for the list already."""
        self._thumb: bytes = b""

    def add(self, frame: np.ndarray, index: int, telling: bool = False) -> None:
        """``telling``: something was counted here; the first such picture goes into the list."""
        self.clip.add(frame, index)
        self.frames = index + 1
        if not self._thumb or (telling and not self.told):
            self._thumb = jpeg(frame, 260)
            self.told = telling

    def scene(self, name: str, text: SceneText, outcomes: Mapping[str, Outcome], **parts) -> Scene:
        """The recording as a :class:`Scene`, once the video is over."""
        info, clip = self.info, self.clip
        return Scene(name, text.title, info.fps, info.width, info.height, self.frames, outcomes,
                     clip=clip.take(), every=clip.every, scale=clip.scale, noun=text.noun,
                     credit=text.credit, thumb=self._thumb, **parts)


# -- the data of the page ----------------------------------------------------------------------


def _code(data: bytes) -> str:
    return base64.b64encode(data).decode()


def _pack(tracks: np.ndarray, scene: Scene, step: int) -> dict[str, str]:
    """The boxes for every picture of the small video: how many there are per picture, then id and
    corners of each, all as 16-bit numbers. With ``step`` the boxes stay until the next picture
    the option got."""
    rows = np.asarray(tracks, dtype=float).reshape(-1, 6)
    pictures = -(-scene.frames // scene.every)
    order = np.argsort(rows[:, 0], kind="stable")
    rows = rows[order]
    counts = np.zeros(pictures, dtype=np.uint16)
    parts = []
    for picture in range(pictures):
        frame = picture * scene.every // step * step
        first, last = np.searchsorted(rows[:, 0], [frame, frame + 0.5])
        counts[picture] = last - first
        parts.append(rows[first:last, 1:])
    boxes = np.concatenate(parts) if parts else np.zeros((0, 5))
    boxes[:, 1:] *= scene.scale
    if len(boxes) and boxes[:, 0].max() > 65535:
        raise ValueError("ids over 65535 do not fit into the page")
    words = np.clip(np.rint(boxes), 0, 65535).astype("<u2")
    return {"n": _code(counts.astype("<u2").tobytes()), "rows": _code(words.tobytes())}


def _event(event: Event, tracks: np.ndarray, scale: float) -> list:
    box = event.box
    if box is None and len(tracks):
        found = tracks[(tracks[:, 0] == event.frame) & (tracks[:, 1] == event.id)]
        box = found[0, 2:] if len(found) else None
    return [int(event.frame), int(event.id), event.kind,
            None if box is None else [round(float(v) * scale) for v in box]]


def _outcome(outcome: Outcome, scene: Scene, measures: Sequence[Measure]) -> dict:
    unknown = set(outcome.values) - {measure.key for measure in measures}
    if unknown:
        raise ValueError(f"no such measure: {', '.join(sorted(unknown))}")
    tracks = np.asarray(outcome.tracks, dtype=float).reshape(-1, 6)
    # The order within one frame stays as the project counted: it decides which of two events
    # of that frame has a partner in the other option.
    events = sorted(outcome.events, key=lambda event: event.frame)
    return {
        "count": outcome.count, "parts": dict(outcome.parts),
        "values": {key: round(float(value), 4) for key, value in outcome.values.items()},
        "sources": dict(outcome.sources), "step": outcome.step,
        "spread": None if outcome.spread is None else list(outcome.spread),
        "facts": {key: str(value) for key, value in outcome.facts.items()},
        "events": [_event(event, tracks, scene.scale) for event in events],
        "tracks": _pack(tracks, scene, outcome.step), "look": _code(outcome.look),
        "close": _code(outcome.close),
        "looks": {f"{frame}:{number}": _code(picture)
                  for (frame, number), picture in outcome.looks.items()},
    }


def bench_data(page: BenchPage, options: Sequence[Option], measures: Sequence[Measure],
               scenes: Sequence[Scene], conditions: Sequence[Condition] = (),
               baseline: str = "") -> dict:
    """Everything the page shows, without the videos. ``baseline``: the option the others are
    held against where a scene has no right count, and in the grid of ``conditions``."""
    ids = [option.id for option in options]
    if len(set(ids)) != len(ids) or len({scene.id for scene in scenes}) != len(scenes):
        raise ValueError("every option and every scene needs its own id")
    if not ids or not scenes:
        raise ValueError("the bench needs at least one option and one scene")
    if len({measure.key for measure in measures}) != len(measures):
        raise ValueError("every measure needs its own key")
    named = {key for scene in scenes for key in scene.outcomes} | \
        {level for condition in conditions for level, _ in condition.levels} | \
        ({baseline} if baseline else set())
    if named - set(ids):
        raise ValueError(f"not among the options: {', '.join(sorted(named - set(ids)))}")
    if conditions and not baseline:
        raise ValueError("conditions need a baseline: the option with the undamaged picture")
    taken = {key for scene in scenes for o in scene.outcomes.values() for key in o.values}
    known = taken & {measure.key for measure in measures}
    return {
        "title": page.title, "note": page.note, "off": page.within, "percent": page.percent,
        "questions": [{"text": question.text, "off": question.within, "percent": question.percent,
                       "limits": question.limits, "prefer": question.prefer}
                      for question in page.questions
                      if {*question.limits, question.prefer} - {""} <= known],
        "measures": [{
            "key": m.key, "label": m.label, "unit": m.unit, "better": m.better,
            "digits": m.digits, "total": m.total, "source": m.source}
            for m in measures if m.key in taken],
        "options": [{"id": o.id, "label": o.label, "short": o.short or o.label, "note": o.note}
                    for o in options],
        "baseline": baseline,
        "conditions": [{"name": c.name, "label": c.label, "about": c.about,
                        "levels": [list(level) for level in c.levels]} for c in conditions],
        "scenes": [{
            "id": scene.id, "title": scene.title, "fps": scene.fps, "every": scene.every,
            "frames": scene.frames, "width": round(scene.width * scene.scale),
            "height": round(scene.height * scene.scale / 2) * 2,
            "truth": None if scene.truth is None else list(scene.truth),
            "truth_source": scene.truth_source, "noun": list(scene.noun),
            "credit": scene.credit, "tolerance": max(1, round(scene.tolerance * scene.fps)),
            "by_place": scene.by_place, "thumb": _code(scene.thumb),
            "lines": [[[round(float(v) * scene.scale, 1) for v in point] for point in shape]
                      for shape in scene.lines],
            "areas": [[[round(float(v) * scene.scale, 1) for v in point] for point in shape]
                      for shape in scene.areas],
            "outcomes": {key: _outcome(outcome, scene, measures)
                         for key, outcome in scene.outcomes.items()},
        } for scene in scenes],
    }


def write_bench(out: str | Path, page: BenchPage, options: Sequence[Option],
                measures: Sequence[Measure], scenes: Sequence[Scene],
                conditions: Sequence[Condition] = (), baseline: str = "") -> dict[str, Path]:
    """Write the page to ``out``. Returns ``{"page": out}``, and the videos that did not go into
    the page as ``"video 1"`` and so on."""
    out = Path(out)
    data = bench_data(page, options, measures, scenes, conditions, baseline)
    out.parent.mkdir(parents=True, exist_ok=True)
    files = {"page": out}
    embed = sum(len(scene.clip) for scene in scenes) <= page.embed_mb * 1e6
    media = []
    for number, (entry, scene) in enumerate(zip(data["scenes"], scenes, strict=True)):
        entry["src"] = ""
        if scene.clip and embed:
            media.append(f'<script type="text/plain" id="clip-{number}">{_code(scene.clip)}'
                         "</script>")
        elif scene.clip:
            beside = out.with_name(f"{out.stem}_{number + 1}.mp4")
            beside.write_bytes(scene.clip)
            files[f"video {number + 1}"] = beside
            entry["src"] = beside.name
    data["key"] = data_key(data)
    text = TEMPLATE.read_text(encoding="utf-8")
    for mark, path in (("/*THEME*/", THEME), ("/*PLAYER.CSS*/", PLAYER.with_suffix(".css")),
                       ("/*PLAYER.JS*/", PLAYER)):
        text = text.replace(mark, path.read_text(encoding="utf-8"), 1)
    text = text.replace("/*DATA*/null", script_json(data), 1)
    text = text.replace("<!--MEDIA-->", "\n".join(media), 1)
    out.write_bytes(text.encode("utf-8"))
    return files
