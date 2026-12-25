"""A search page over things found in videos: filter or type a word, watch the moment, say whether
it is right.

A project hands over its clips and what it found in them (:class:`Item`: a label, a time span, a
box per moment, a small picture, some properties), and :func:`write_finder` puts everything into
one HTML file (``finder.html``) that opens with a double click and needs no server. Two ways to
search:

* by property - every facet (colour, direction, ...) becomes a row of buttons with counts;
* by word - with :class:`Words` the operator types what they look for. A word can stand for
  several labels ("bag": handbag, backpack, ...); their moments are joined in the page.

Answers (right, wrong, corrected property) stay in the browser and can be saved as a table.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
from pydantic import Field

from core.config import StrictModel
from core.desk import THEME, script_json

TEMPLATE = Path(__file__).with_name("finder.html")
THUMB_WH = (208, 117)


class FinderPage(StrictModel):
    """What the page says and how it carries the videos."""

    title: str = "Search"
    note: str = ""
    """Under the title: where the pictures are from. Web addresses become links."""
    embed_mb: float = Field(40.0, ge=0)
    """Videos up to this much in all are put into the page. Larger ones are played from where
    they are, so the page must then stay in its folder."""


@dataclass
class Clip:
    """One video that was searched."""

    title: str
    path: Path | None
    duration: float
    step: float = 0.0
    """Seconds between two looks at the video (for joining moments, see ``Words``)."""


@dataclass
class Item:
    """One thing that was found, or one moment in which a label was seen."""

    clip: int
    label: str
    start: float
    end: float
    at: float
    """The second that shows it best."""
    boxes: Sequence[Sequence[float]] = ()
    """``(second, x0, y0, x1, y1)``, the corners as fractions of the frame, in time order."""
    thumb: bytes = b""
    id: str = ""
    """Needed without ``Words``: answers are kept under it."""
    facets: Mapping[str, str] = field(default_factory=dict)
    details: Mapping[str, str] = field(default_factory=dict)
    swatch: str = ""
    """``#rrggbb``: the measured colour, shown beside the label."""
    score: float = 0.0
    """Sorting by "best match first"."""
    quality: float = 0.0
    """How well its picture shows it; of joined moments the best picture is kept."""


@dataclass
class Facet:
    """A property to filter by."""

    key: str
    title: str
    swatches: Mapping[str, str] = field(default_factory=dict)
    fixable: bool = False
    """The operator may correct it."""


@dataclass
class Words:
    """Search by typed word. The words are looked up in lower case."""

    known: Mapping[str, Sequence[str]]
    """What a word stands for: the labels to look for."""
    vocabulary: Sequence[str]
    """Every label the model can give, so the page can tell "not in these videos" from "the
    model does not know this word"."""
    refused: Mapping[str, str] = field(default_factory=dict)
    """Words that are not searched for, with the reason."""
    irregular: Mapping[str, str] = field(default_factory=dict)
    """Plurals that do not end in -s."""
    examples: Sequence[str] = ()
    gap: float = 1.0
    """Hits closer than this many seconds are one moment..."""
    min_hits: int = 2
    """...which needs this many looks with a hit."""


def crop_thumb(frame: np.ndarray, box: Sequence[float] | None = None,
               zoom: float = 2.2, quality: int = 72) -> bytes:
    """A small JPEG of the thing in ``box`` (pixels) with some of its surroundings."""
    height, width = frame.shape[:2]
    ratio = THUMB_WH[0] / THUMB_WH[1]
    if box is None:
        box = (0, 0, width, height)
    x0, y0, x1, y1 = (float(v) for v in box)
    w = max((x1 - x0) * zoom, (y1 - y0) * zoom * ratio, width * 0.12)
    w = min(w, width, height * ratio)
    h = w / ratio
    left = float(np.clip((x0 + x1 - w) / 2, 0, width - w))
    top = float(np.clip((y0 + y1 - h) / 2, 0, height - h))
    crop = frame[int(top):max(int(top) + 1, round(top + h)),
                 int(left):max(int(left) + 1, round(left + w))]
    small = cv2.resize(crop, THUMB_WH, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def _link(path: Path, folder: Path) -> str:
    """The address of a video as seen from the page."""
    try:
        return quote(Path(os.path.relpath(path, folder)).as_posix())
    except ValueError:  # another drive
        return Path(path).resolve().as_uri()


def finder_data(page: FinderPage, clips: Sequence[Clip], items: Sequence[Item],
                facets: Sequence[Facet] = (), words: Words | None = None,
                noun: tuple[str, str] = ("result", "results")) -> dict:
    """Everything the page shows, without the videos."""
    if words is None and len({item.id for item in items}) != len(items):
        raise ValueError("every item needs its own id")
    data = {
        "title": page.title, "note": page.note, "noun": list(noun),
        "clips": [{"title": clip.title, "duration": round(clip.duration, 3),
                   "step": round(clip.step, 4)} for clip in clips],
        "facets": [{"key": facet.key, "title": facet.title, "swatches": dict(facet.swatches),
                    "fixable": facet.fixable} for facet in facets],
        "items": [{
            "id": item.id, "clip": item.clip, "label": item.label,
            "start": round(item.start, 3), "end": round(item.end, 3), "at": round(item.at, 3),
            "boxes": [[round(t, 4), *(round(1000 * v) for v in box)] for t, *box in item.boxes],
            "thumb": base64.b64encode(item.thumb).decode(), "facets": dict(item.facets),
            "details": dict(item.details), "swatch": item.swatch,
            "score": round(item.score, 3), "quality": round(item.quality, 3),
        } for item in items],
        "words": None if words is None else {
            "known": {key.lower(): [label.lower() for label in labels]
                      for key, labels in words.known.items()},
            "vocabulary": list(words.vocabulary),
            "refused": {key.lower(): reason for key, reason in words.refused.items()},
            "irregular": dict(words.irregular), "examples": list(words.examples),
            "gap": words.gap, "min_hits": words.min_hits,
        },
    }
    data["key"] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]
    return data


def write_finder(out: str | Path, page: FinderPage, clips: Sequence[Clip],
                 items: Sequence[Item], facets: Sequence[Facet] = (),
                 words: Words | None = None,
                 noun: tuple[str, str] = ("result", "results")) -> Path:
    """Write the page to ``out``."""
    data = finder_data(page, clips, items, facets, words, noun)
    return fill_page(TEMPLATE, Path(out), data, clips, page.embed_mb)


def fill_page(template: Path, out: Path, data: dict, clips: Sequence[Clip],
              embed_mb: float) -> Path:
    """Put the theme, ``data`` and the videos of ``data["clips"]`` into a page template."""
    paths = [Path(clip.path) if clip.path is not None and Path(clip.path).is_file() else None
             for clip in clips]
    embed = sum(path.stat().st_size for path in paths if path) <= embed_mb * 1e6
    media = []
    for number, (entry, path) in enumerate(zip(data["clips"], paths, strict=True)):
        entry["src"] = "" if path is None or embed else _link(path, out.parent)
        if path is not None and embed:
            code = base64.b64encode(path.read_bytes()).decode()
            media.append(f'<script type="text/plain" id="clip-{number}">{code}</script>')
    text = template.read_text(encoding="utf-8")
    text = text.replace("/*THEME*/", THEME.read_text(encoding="utf-8"), 1)
    text = text.replace("/*DATA*/null", script_json(data), 1)
    text = text.replace("<!--MEDIA-->", "\n".join(media), 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(text.encode("utf-8"))
    return out
