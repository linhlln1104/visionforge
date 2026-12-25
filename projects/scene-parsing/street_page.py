"""The street sheet: the drive with its labels, cut into stretches that are ranked and compared.

Turned on by a ``page:`` section in the config. While the video is parsed, :class:`StreetRecorder`
keeps the pixel counts of every frame, a small copy of the video and a smaller copy of the label
map as runs of equal pixels. At the end it writes ``<stem>_street.html`` (``street.html``), which
opens with a double click and needs no server. The page adds the counts up itself, so its numbers
follow when a person leaves frames out or moves the ends of a stretch.
"""

from __future__ import annotations

import base64
import zlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from pydantic import Field

from core.config import StrictModel
from core.recording import PageClip, write_page
from core.video import VideoInfo

TEMPLATE = Path(__file__).with_name("street.html")
NOT_COUNTED = 254
"""Label of the pixels inside an ignore region."""
JOIN_SECONDS = 0.5
"""Jumps closer together than this are one entry."""
COLOURS = {"green": "#a8e06a", "sky": "#45a5e0", "road": "#6f45f2", "built": "#a8683a",
           "people": "#ffffff", "vehicles": "#f8608d"}
"""Colours that stay apart on the dark page, also for colour-blind readers."""


class StreetPage(StrictModel):
    """The operator's page."""

    title: str = ""
    note: str = ""
    """Shown under the title: where the video is from, its licence. Web addresses become links."""
    headline: str | None = None
    """The group the stretches are ranked by; ``null``: the first group."""
    limit_pct: float = Field(30.0, ge=0, le=100)
    """Stretches with less of the headline group are listed as below the limit."""
    margin_pct: float = Field(0.0, ge=0)
    """A stretch this close to the limit is called too close to say."""
    jump_pct: float = Field(10.0, gt=0)
    """A group that changes by more percentage points from one frame to the next is listed to be
    checked."""
    colors: dict[str, str] = Field(default_factory=dict)
    """Colours of the groups on the page (``#rrggbb``)."""
    width: int = Field(960, ge=160)
    label_width: int = Field(640, ge=80)
    """Width of the label map on the page, in pixels."""
    fps: float = Field(30.0, gt=0)
    """Most pictures a second on the page. The shares always use every analysed frame."""
    pictures: int = Field(6000, ge=1)
    """About the most pictures on the page: a longer video gets fewer a second."""
    crf: int = Field(28, ge=0, le=51)
    embed_mb: float = Field(60.0, ge=0)
    """A larger video is written next to the page instead of into it."""

    def for_other_video(self, given: Sequence[str] = ()) -> StreetPage:
        """Without the title and note that are about the sample, except the keys ``given`` on the
        command line."""
        return self.model_copy(update={key: "" for key in ("title", "note")
                                       if f"page.{key}" not in given})


def packed(array: np.ndarray) -> str:
    return base64.b64encode(zlib.compress(array.tobytes(), 9)).decode()


def runs(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(labels, lengths)`` of the runs of equal pixels, row after row. No run is longer than
    65535, so the lengths fit into two bytes."""
    flat = labels.ravel()
    starts = np.concatenate([[0], np.flatnonzero(flat[1:] != flat[:-1]) + 1])
    lengths = np.diff(np.append(starts, flat.size))
    pieces = -(-lengths // 65535)
    if pieces.max() > 1:
        split = np.repeat(65535, pieces.sum())
        ends = np.cumsum(pieces) - 1
        split[ends] = lengths - 65535 * (pieces - 1)
        return np.repeat(flat[starts], pieces).astype("u1"), split.astype("<u2")
    return flat[starts].astype("u1"), lengths.astype("<u2")


def find_jumps(shares: np.ndarray, names: Sequence[str], fps: float, limit: float) -> list[dict]:
    """Moments at which a group's share (percent, one row per frame) changes by more than
    ``limit`` points from one frame to the next. Neighbours within half a second are one entry,
    with the largest change of every group."""
    if len(shares) < 2 or not names:
        return []
    change = np.diff(shares, axis=0)
    found: list[list[int]] = []
    for index in np.flatnonzero((np.abs(change) > limit).any(axis=1)) + 1:
        if found and index - found[-1][-1] <= JOIN_SECONDS * fps:
            found[-1].append(int(index))
        else:
            found.append([int(index)])
    entries = []
    for hits in found:
        part = change[np.array(hits) - 1]
        largest = part[np.abs(part).argmax(axis=0), np.arange(part.shape[1])]
        moved = {name: round(float(value), 1) for name, value in zip(names, largest, strict=True)
                 if abs(value) > limit}
        entries.append({"start": hits[0], "end": hits[-1], "times": len(hits), "moved": moved})
    return entries


class StreetRecorder:
    """Keeps what the page needs, frame by frame."""

    def __init__(self, page: StreetPage, info: VideoInfo, class_names: dict[int, str],
                 ignore: np.ndarray | None, ignore_px: Sequence[np.ndarray] = ()) -> None:
        self.page = page
        self.info = info
        self.class_names = class_names
        self.ignore = ignore
        self.ignore_px = ignore_px
        self.total = info.width * info.height - (0 if ignore is None else int(ignore.sum()))
        fps = page.fps
        if info.total_frames:
            fps = min(fps, page.pictures * info.fps / info.total_frames)
        self.clip = PageClip(info, page.width, fps, page.crf)
        width = min(page.label_width, info.width)
        self.size = (width, max(1, round(info.height * width / info.width)))
        self.rows = ((np.arange(self.size[1]) + 0.5) * info.height / self.size[1]).astype(int)
        self.cols = ((np.arange(width) + 0.5) * info.width / width).astype(int)
        self.counts: list[np.ndarray] = []
        self.missing: list[int] = []
        self.labels: list[tuple[np.ndarray, np.ndarray]] = []

    def add(self, frame: np.ndarray, index: int, class_map: np.ndarray, shares: np.ndarray
            ) -> None:
        """One frame, its label map and its shares (fractions of the counted pixels)."""
        self.clip.add(frame, index)
        while len(self.counts) < index:  # a live source skips frames
            self.missing.append(len(self.counts))
            self.counts.append(np.zeros(len(shares), "<u4"))
        self.counts.append(np.rint(shares * self.total).astype("<u4"))
        if len(self.labels) < self.clip.frames:
            small = class_map[np.ix_(self.rows, self.cols)].astype(np.uint8)
            if self.ignore is not None:
                small[self.ignore[np.ix_(self.rows, self.cols)]] = NOT_COUNTED
            coded = runs(small)
            while len(self.labels) < self.clip.frames:
                self.labels.append(coded)

    def finish(self, output_dir: Path, stem: str, groups: dict[str, list[int]],
               fallback: dict[str, str], bin_seconds: float) -> dict[str, Path]:
        written = write_page(TEMPLATE, output_dir / f"{stem}_street.html",
                             self.page_data(groups, fallback, bin_seconds), self.clip.take(),
                             self.page.embed_mb)
        names = {"page": "street sheet", "video": "street sheet video"}
        return {names[key]: path for key, path in written.items()}

    def page_data(self, groups: dict[str, list[int]], fallback: dict[str, str],
                  bin_seconds: float) -> dict:
        """``groups``: class ids of every group; ``fallback``: colours of groups for which the
        page has none."""
        page, info, count = self.page, self.info, len(self.counts)
        if page.headline and page.headline not in groups:
            raise ValueError(f"page.headline: no group {page.headline!r}, "
                             f"there are {', '.join(groups)}")
        counts = np.array(self.counts, "<u4").reshape(count, -1)
        shares = 100 * np.stack([counts[:, ids].sum(axis=1) for ids in groups.values()], axis=1) \
            / max(1, self.total)
        # a frame a live source skipped has no shares: no jump to it and none away from it
        for index in self.missing:
            shares[index] = shares[index - 1] if index else shares[len(self.missing)]
        owner = {class_id: name for name, ids in groups.items() for class_id in ids}
        kinds = [kind for kind, _ in self.labels] or [np.zeros(0, "u1")]
        lengths = [length for _, length in self.labels] or [np.zeros(0, "<u2")]
        scale = self.clip.scale
        return {
            "title": page.title, "note": page.note,
            "fps": round(self.clip.fps, 6), "pace": 1, "every": self.clip.every,
            "width": self.clip.width, "height": self.clip.height,
            "parts": [[0, round(count / info.fps, 4), 0]], "start": 0,
            "frames": count, "rate": round(info.fps, 6), "total": self.total,
            "whole": info.width * info.height,
            "classes": [{"id": class_id, "name": name, "group": owner.get(class_id, "")}
                        for class_id, name in self.class_names.items()],
            "columns": counts.shape[1] if count else 0,
            "groups": [{"name": name, "ids": list(ids), "color":
                        page.colors.get(name) or COLOURS.get(name) or fallback[name]}
                       for name, ids in groups.items()],
            "headline": page.headline or next(iter(groups)),
            "limit": page.limit_pct, "margin": page.margin_pct, "bin": bin_seconds,
            "jump": page.jump_pct, "jumps": find_jumps(shares, list(groups), info.fps,
                                                       page.jump_pct),
            "missing": self.missing,
            "ignored": [np.round(np.asarray(region, float).reshape(-1, 2) * scale, 1).tolist()
                        for region in self.ignore_px],
            "counts": packed(counts),
            "labels": {"size": list(self.size), "ignored": NOT_COUNTED,
                       "runs": packed(np.array([len(kind) for kind in kinds], "<u4")),
                       "kinds": packed(np.concatenate(kinds)),
                       "lengths": packed(np.concatenate(lengths))},
        }
