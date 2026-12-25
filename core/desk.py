"""The event desk: one page on which a person works through the alarms of a run.

``core.events`` writes what a pipeline noticed: one JSON line per event, a picture and a clip.
This module turns those files into a page for whoever has to act on them:

* **To check** - every alarm with its clip, what the camera saw step by step, the project's own
  question ("Did somebody need help?") with its answers, a note, and the steps to take;
* **records** - one row per worker, motorbike, part, camera ... with its alarms and totals;
* **Report** - alarms along the recording, and the share people judged right. Their answers are
  the only accuracy figure that counts at a new site.

The words come from the project's ``desk.yaml`` (:class:`DeskConfig`); any events file works
without one. The page is a single HTML file with clips and pictures inside: it opens with a
double click, needs no server and sends nothing anywhere. Answers stay in the browser and can be
saved to a file for the next shift.

With ``events: {desk: desk.yaml}`` in a project's config every run writes
``<stem>_desk.html``. For runs that are already there, or several cameras on one desk::

    python -m core.desk --project fall-detection
    python -m core.desk outputs/gate-1 outputs/gate-2 --words projects/helmet-check/desk.yaml
"""

from __future__ import annotations

import argparse
import base64
import filecmp
import hashlib
import html
import json
import math
import os
import urllib.parse
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import cv2
import yaml
from pydantic import Field, field_validator

from core.config import StrictModel
from core.paths import ASSETS_DIR

TEMPLATE = Path(__file__).with_name("desk.html")
THEME = Path(__file__).with_name("theme.css")
EVENTS_SUFFIX = "_events.jsonl"
LEVELS = {"info": 0, "warning": 1, "alarm": 2}
THUMB_WH = (152, 104)


class Subject(StrictModel):
    """Who or what the events are about."""

    one: str = "object"
    many: str = "objects"
    id: str = "track_id"
    """Tells them apart: ``track_id``, ``camera``, or a key of the event's ``values``."""


class Decision(StrictModel):
    """One answer to the desk's question."""

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    label: str
    right: bool | None = None
    """Was the alarm right? ``null``: neither (cannot tell); not counted in the share."""


class Fact(StrictModel):
    """How to show one key of an event's ``values``."""

    label: str
    unit: str = ""


class Measure(Fact):
    """A value added up per record and for the whole run, such as seconds without a hard hat."""

    value: str


class Rank(Fact):
    """A value that puts the worst alarm on top of the list, such as the gap of a near miss."""

    value: str
    worst: Literal["smallest", "largest"] = "largest"


def _answers() -> list[Decision]:
    return [Decision(id="right", label="Yes, this is right", right=True),
            Decision(id="false_alarm", label="No, false alarm", right=False),
            Decision(id="unsure", label="Cannot tell from this")]


class DeskConfig(StrictModel):
    """The words of one project's desk (``desk.yaml``)."""

    title: str = "Event desk"
    note: str = ""
    """A line under the title. Web addresses become links."""
    sample_note: str = ""
    """Shown instead for the project's own sample: what the recording is, its licence."""
    question: str = "Is this alarm right?"
    decisions: list[Decision] = Field(default_factory=_answers, min_length=2, max_length=9)
    steps: list[str] = Field(default_factory=list, max_length=8)
    """What staff do about an alarm, as boxes to tick."""
    subject: Subject = Field(default_factory=Subject)
    types: dict[str, str] = Field(default_factory=dict)
    """Event type -> name on the page; others are shown as they are."""
    facts: dict[str, Fact] = Field(default_factory=dict)
    """Values shown next to an alarm, in this order; empty: all plain values."""
    columns: list[str] = Field(default_factory=list)
    """Facts that get a column in the records."""
    measure: Measure | None = None
    rank: Rank | None = None
    """Without it the alarms are listed as they happened."""
    test_values: list[str] = Field(default_factory=list)
    """An event with one of these values set comes from a test rule or a staged fault."""
    test_label: str = "TEST"
    opens: Literal["clip", "picture"] = "clip"
    """What an alarm shows first: the picture suits alarms raised after the subject has left."""
    embed_mb: float = Field(60.0, ge=0)
    """Clips beyond this total stay files next to the page."""

    @field_validator("decisions")
    @classmethod
    def _unique(cls, value: list[Decision]) -> list[Decision]:
        if len({decision.id for decision in value}) != len(value):
            raise ValueError("decisions: every id once")
        return value


def load_words(path: str | Path | None, sample: bool = False) -> DeskConfig:
    """Read a ``desk.yaml``; ``None`` gives the neutral words. ``sample``: the page is about the
    project's own sample (:func:`is_sample`), so its ``sample_note`` is the note."""
    if path is None:
        return DeskConfig()
    words = DeskConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    return words.model_copy(update={"note": words.sample_note or words.note}) if sample else words


def is_sample(path: str | Path, video: Any) -> bool:
    """Whether ``video`` is a sample of the project whose ``desk.yaml`` is ``path``, also as the
    copy an app makes of it."""
    samples = (ASSETS_DIR / Path(path).resolve().parent.name).glob("*.mp4")
    return isinstance(video, Path) and any(filecmp.cmp(video, own, shallow=False)
                                           for own in samples)


def event_files(folder: str | Path) -> list[Path]:
    return sorted(Path(folder).glob(f"*{EVENTS_SUFFIX}"))


def show(value: Any, unit: str = "") -> str:
    """One value as a person reads it."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        value = f"{value:.2f}".rstrip("0").rstrip(".") if abs(value) < 10 else f"{value:.1f}"
    elif isinstance(value, (list, tuple)):
        value = ", ".join(show(item) for item in value)
    text = str(value).replace("_", " ")
    return f"{text} {unit}".strip()


class Media:
    """Pictures and clips of the page: inside it as base64, or beside it when too large."""

    def __init__(self, page: Path, limit_mb: float) -> None:
        self.page = page
        self.left = limit_mb * 1e6
        self.names: dict[Any, str] = {}
        self.parts: list[str] = []

    def add(self, key: Any, data: bytes, kind: str) -> str:
        if key not in self.names:
            name = f"{len(self.names):03d}"
            self.names[key] = name
            self.parts.append(f'<script type="text/plain" id="m-{name}" data-kind="{kind}">'
                              f"{base64.b64encode(data).decode()}</script>")
        return self.names[key]

    def file(self, path: Path, kind: str) -> str:
        """The name the page uses for ``path``; empty when the file is gone."""
        if path in self.names:
            return self.names[path]
        if not path.is_file():
            return ""
        size = path.stat().st_size
        if size > self.left:
            relative = os.path.relpath(path, self.page.parent).replace(os.sep, "/")
            self.names[path] = "file:" + urllib.parse.quote(relative)
            return self.names[path]
        self.left -= size
        return self.add(path, path.read_bytes(), kind)

    def crop(self, path: Path, box: Sequence[float] | None, width: float) -> str:
        """A small picture of what the event is about, cut from the snapshot."""
        image = cv2.imread(str(path)) if path.is_file() else None
        if image is None:
            return ""
        high, wide = image.shape[:2]
        x0, y0, x1, y1 = (0, 0, wide, high) if box is None else (v * wide / width for v in box)
        half_h = max((y1 - y0) * 0.62, (x1 - x0) * 0.62 * THUMB_WH[1] / THUMB_WH[0], 30)
        half_h = min(half_h, high / 2, wide / 2 * THUMB_WH[1] / THUMB_WH[0])
        half_w = half_h * THUMB_WH[0] / THUMB_WH[1]
        cx = min(max((x0 + x1) / 2, half_w), wide - half_w)
        cy = min(max((y0 + y1) / 2, half_h), high - half_h)
        crop = image[int(cy - half_h):max(int(cy + half_h), 1),
                     int(cx - half_w):max(int(cx + half_w), 1)]
        small = cv2.resize(crop, THUMB_WH, interpolation=cv2.INTER_AREA)
        jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 82])[1]
        return self.add(("crop", path, tuple(box or ())), jpeg.tobytes(), "image/jpeg")


class _Run:
    """The events of one recording."""

    def __init__(self, path: Path, words: DeskConfig, media: Media, camera: str | None) -> None:
        self.folder = path.parent
        self.words = words
        self.media = media
        lines = path.read_text(encoding="utf-8").splitlines()
        self.events = [json.loads(line) for line in lines if line.strip()]
        summary_path = path.with_name(path.name.removesuffix(EVENTS_SUFFIX) + "_summary.json")
        summary = json.loads(summary_path.read_text(encoding="utf-8")) \
            if summary_path.is_file() else {}
        video = summary.get("video", {})
        self.live = bool(summary.get("realtime"))
        self.width = float(video.get("width") or 0)
        last = max((event["video_s"] for event in self.events), default=0.0)
        frames = summary.get("frames_processed", 0) + summary.get("frames_skipped", 0)
        self.length = max(last, frames / video["fps"] if video.get("fps") else 0.0, 0.1)
        self.camera = camera or (self.events[0]["camera"] if self.events
                                 else path.name.removesuffix(EVENTS_SUFFIX))
        self.clips: dict[str, list[float]] = {}
        for event in self.events:  # alarms close together share one clip file
            proof = event.get("evidence") or {}
            if proof.get("clip"):
                span = self.clips.setdefault(proof["clip"], [proof["clip_from_s"],
                                                             proof["clip_to_s"]])
                span[0] = min(span[0], proof["clip_from_s"])
                span[1] = max(span[1], proof["clip_to_s"])

    def subject(self, event: dict) -> str | None:
        """The record an event belongs to; ``None``: none, it is about the run."""
        key = self.words.subject.id
        if key == "camera":
            return self.camera
        value = event.get("track_id") if key == "track_id" else event["values"].get(key)
        return None if value is None else show(value)

    def who(self, event: dict) -> str:
        name = self.subject(event)
        if self.words.subject.id == "camera":
            return self.camera
        one = self.words.subject.one
        return f"{one[:1].upper()}{one[1:]}" + ("" if name is None else f" {name}")

    def day_time(self, event: dict) -> str:
        return str(event["time"])[:19].replace("T", " ") if self.live else ""

    def groups(self) -> list[list[dict]]:
        """Events of one incident together, in the order they began."""
        found: dict[str, list[dict]] = {}
        for event in self.events:
            found.setdefault(event.get("episode") or event["id"], []).append(event)
        return list(found.values())

    def values(self, events: list[dict]) -> dict:
        """The numbers of an incident: those of the alarm itself, completed by the others."""
        merged: dict = {}
        for event in events:
            merged |= event["values"]
        return merged | self.main(events)["values"]

    @staticmethod
    def main(events: list[dict]) -> dict:
        """The first of the most severe events."""
        return max(events, key=lambda event: LEVELS[event["severity"]])

    def facts(self, events: list[dict]) -> list[list[str]]:
        values = self.values(events)
        if self.words.facts:
            return [[fact.label, show(values[key], fact.unit)]
                    for key, fact in self.words.facts.items()
                    if values.get(key) not in (None, "", [])]
        return [[key.replace("_", " "), show(value)] for key, value in values.items()
                if isinstance(value, (str, int, float)) and value != ""][:10]

    def incident(self, events: list[dict]) -> dict | None:
        """What the page shows of one alarm; ``None`` when nothing in it was one."""
        main = self.main(events)
        if main["severity"] == "info":
            return None
        proof = main.get("evidence") or next(
            (event["evidence"] for event in events if event.get("evidence")), None) or {}
        snapshot = self.folder / proof["snapshot"] if proof.get("snapshot") else None
        clip = self.clips.get(proof.get("clip") or "")
        source = self.media.file(self.folder / proof["clip"], "video/mp4") if clip else ""
        box = main.get("box")
        name = self.subject(main)
        return {
            "id": f"{main['run']}/{main.get('episode') or main['id']}",
            "type": main["type"], "title": self.label(main["type"]),
            "severity": main["severity"], "message": sentence(main["message"]),
            "t0": main["video_s"], "t1": max(event["video_s"] for event in events),
            "at": self.day_time(main), "camera": self.camera, "who": self.who(main),
            "record": None if name is None else f"{self.camera}/{name}",
            "zone": main.get("zone") or "", "facts": self.facts(events),
            "rank": self.rank(events),
            "test": any(self.values(events).get(key) for key in self.words.test_values),
            "log": [{"t": event["video_s"], "text": sentence(event["message"])}
                    for event in events],
            "thumb": self.media.crop(snapshot, box, self.width or 1) if snapshot and (
                self.width or box is None) else "",
            "picture": self.media.file(snapshot, "image/jpeg") if snapshot else "",
            "extras": [{"name": show(label).capitalize(),
                        "src": self.media.file(self.folder / extra, "image/jpeg")}
                       for label, extra in (proof.get("extras") or {}).items()],
            "clip": {"src": source, "from": clip[0], "to": clip[1]} if source else None,
        }

    def rank(self, events: list[dict]) -> float | None:
        value = self.values(events).get(self.words.rank.value) if self.words.rank else None
        return value if isinstance(value, (int, float)) and math.isfinite(value) else None

    def label(self, kind: str) -> str:
        return self.words.types.get(kind) or sentence(kind.replace("_", " "))

    def records(self, incidents: dict[str, dict]) -> list[dict]:
        """One row per subject, with everything that happened to it."""
        rows: dict[str, dict] = {}
        for events in self.groups():
            name = self.subject(events[0])
            if name is None:
                continue
            values = self.values(events)
            row = rows.setdefault(name, {
                "name": self.who(events[0]), "camera": self.camera, "t0": events[0]["video_s"],
                "at": self.day_time(events[0]), "ids": [], "thumb": "", "last": "",
                "total": None, "found": {}})
            row["found"] |= values
            row["last"] = sentence(events[-1]["message"])
            incident = incidents.get(events[0].get("episode") or events[0]["id"])
            if incident:
                row["ids"].append(incident["id"])
                row["thumb"] = row["thumb"] or incident["thumb"]
            measure = self.words.measure
            if measure and isinstance(values.get(measure.value), (int, float)):
                row["total"] = round((row["total"] or 0) + values[measure.value], 2)
        for row in rows.values():
            found = row.pop("found")
            row["values"] = [found.get(key) if isinstance(found.get(key), (int, float))
                             else show(found.get(key) or "") for key in self.words.columns]
            row["cells"] = [show(found[key], self.words.facts[key].unit)
                            if found.get(key) is not None else "" for key in self.words.columns]
        return list(rows.values())


def sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def desk_data(files: Sequence[Path], words: DeskConfig, media: Media) -> dict:
    """Everything the page shows."""
    unknown = [key for key in words.columns if key not in words.facts]
    if unknown:
        raise ValueError(f"desk columns without a fact of that name: {', '.join(unknown)}")
    runs: list[_Run] = []
    for path in files:
        run = _Run(path, words, media, None)
        if run.camera in {other.camera for other in runs}:
            run.camera = f"{run.camera} ({path.parent.name})"
        if run.camera in {other.camera for other in runs}:
            run.camera = f"{run.camera} {len(runs) + 1}"
        runs.append(run)
    incidents, records, notes = [], [], []
    for run in runs:
        mine = {}
        for events in run.groups():
            incident = run.incident(events)
            if incident:
                mine[events[0].get("episode") or events[0]["id"]] = incident
            elif run.subject(events[0]) is None:
                notes += [sentence(event["message"]) for event in events]
        incidents += mine.values()
        records += run.records(mine)
    if words.rank:
        sign = 1 if words.rank.worst == "smallest" else -1
        incidents.sort(key=lambda x: (x["rank"] is None, sign * (x["rank"] or 0)))
    kinds = {incident["type"]: incident["title"] for incident in incidents}
    key = hashlib.sha256("\n".join(sorted(x["id"] for x in incidents)).encode()).hexdigest()[:16]
    return {
        "key": key, "file": files[0].name.removesuffix(EVENTS_SUFFIX) if files else "desk",
        "title": words.title, "note": words.note, "question": words.question,
        "decisions": [decision.model_dump() for decision in words.decisions],
        "steps": words.steps, "subject": words.subject.model_dump(),
        "types": {kind: kinds[kind] for kind in [*words.types, *kinds] if kind in kinds},
        "columns": [words.facts[name].label for name in words.columns],
        "measure": words.measure.model_dump() if words.measure else None,
        "rank": words.rank.model_dump() if words.rank else None,
        "test": words.test_label, "opens": words.opens, "notes": notes,
        "cameras": [{"name": run.camera, "length": round(run.length, 2)} for run in runs],
        "incidents": incidents, "records": records,
    }


def script_json(data: Any) -> str:
    """JSON that is safe inside a ``<script>`` element."""
    return json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")


def write_desk(files: Sequence[str | Path], out: str | Path,
               words: DeskConfig | None = None) -> Path:
    """Write the desk for one or more ``*_events.jsonl`` files."""
    out, words = Path(out), words or DeskConfig()
    media = Media(out, words.embed_mb)
    data = desk_data([Path(path) for path in files], words, media)
    page = TEMPLATE.read_text(encoding="utf-8")
    page = page.replace("/*THEME*/", THEME.read_text(encoding="utf-8"), 1)
    page = page.replace("<title>Event desk</title>", f"<title>{html.escape(words.title)}</title>")
    page = page.replace("/*DATA*/null", script_json(data), 1)
    page = page.replace("<!--MEDIA-->", "\n".join(media.parts), 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(page.encode("utf-8"))
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m core.desk",
                                     description=__doc__.splitlines()[0])
    parser.add_argument("folders", nargs="*", type=Path,
                        help="output folders of runs with events, one per camera")
    parser.add_argument("--project", help="use this project's words, and its output folder "
                                          "if no folder is given")
    parser.add_argument("--words", type=Path, help="desk.yaml with the page's words")
    parser.add_argument("--stem", help="only this run of the folders")
    parser.add_argument("--out", type=Path,
                        help="where to write the page (default: <first folder>/desk.html)")
    args = parser.parse_args(argv)
    if not args.folders and not args.project:
        parser.error("give output folders or --project NAME")
    folders, words = args.folders, args.words
    if args.project:
        from core.paths import REPO_ROOT
        from core.projects import list_projects
        from core.report import project_output_dir

        if args.project not in list_projects():
            parser.error(f"unknown project {args.project!r}")
        folders = folders or [project_output_dir(args.project)]
        own = REPO_ROOT / "projects" / args.project / "desk.yaml"
        words = words or (own if own.is_file() else None)
    files = [path for folder in folders for path in event_files(folder)
             if not args.stem or path.name == args.stem + EVENTS_SUFFIX]
    if not files:
        parser.exit(1, f"no *{EVENTS_SUFFIX} in {', '.join(map(str, folders))}: run the project "
                       "with an events: section first\n")
    own_runs = bool(args.project and not args.folders)
    page = write_desk(files, args.out or folders[0] / "desk.html", load_words(words, own_runs))
    print(f"desk  {page}  ({page.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
