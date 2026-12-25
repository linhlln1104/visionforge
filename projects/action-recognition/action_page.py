"""The action page: find what people do in a video, play exactly that part, correct its name.

While the video runs, :class:`ActionRecorder` keeps a reduced copy of it and the box of everybody
who is followed. At the end the segments of ``logic.py`` get a small picture each, the names that
came next and, where the model was unsure, the reason to check them; everything goes into one file,
``<stem>_actions.html`` (template ``actions.html``), which opens with a double click and needs no
server. A person renames, joins, splits or removes segments there and sorts the 400 names under
their own words; ``run.py --words`` reads that list again.
"""

from __future__ import annotations

import base64
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
import yaml
from logic import Segment, WindowResult
from pydantic import Field, field_validator

from core.config import StrictModel
from core.recording import PageClip, write_page
from core.video import VideoInfo

TEMPLATE = Path(__file__).with_name("actions.html")
GROUPS_FILE = Path(__file__).with_name("groups.yaml")
GROUPS = ("sport", "music")
"""The groups of ``groups.yaml``; a name in neither is "everyday" (number 2)."""
THUMB = 120
CLOSE_CALL = 0.2
"""A clip whose first name leads the second by less than this is a close call."""
SPEAK_AGAINST = 0.25
"""From this share of close calls and clips with another name on, a segment is to be checked."""


class ActionPage(StrictModel):
    """The ``page:`` section of the config."""

    title: str = "Action log"
    note: str = ""
    """Under the title: where the pictures are from, their licence, what the names are not."""
    words: dict[str, list[str]] = Field(default_factory=dict)
    """The customer's own list: one word for several of the model's names."""
    width: int = Field(960, ge=160)
    fps: float = Field(24.0, gt=0)
    crf: int = Field(30, ge=0, le=51)
    embed_mb: float = Field(40.0, ge=0)
    """A larger video is written next to the page instead of into it."""

    @field_validator("words")
    @classmethod
    def _once(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        names = Counter(name for listed in value.values() for name in listed)
        twice = [name for name, count in names.items() if count > 1]
        if twice:
            raise ValueError(f"words: only one word for each name: {', '.join(twice)}")
        return value


def group_numbers(labels: Sequence[str], path: Path = GROUPS_FILE) -> list[int]:
    """The number of every label's group."""
    listed = yaml.safe_load(path.read_text(encoding="utf-8"))
    number = {name: k for k, group in enumerate(GROUPS) for name in listed[group]}
    return [number.get(label, len(GROUPS)) for label in labels]


def ranking(results: Sequence[WindowResult]) -> list[tuple[str, float]]:
    """Every name the clips of a segment got, with its mean probability, best first. A clip that
    did not have a name among its top ones counts as 0 for it, as in ``Segment``."""
    total: Counter[str] = Counter()
    for result in results:
        for name, probability in result.top:
            total[name] += probability
    return [(name, value / len(results)) for name, value in total.most_common()]


def doubt(segment: Segment, results: Sequence[WindowResult]) -> str:
    """Why a person should check this segment; empty when nothing speaks for it. Only the model's
    own numbers are used."""
    if segment.unsure:
        return f"The model gives it only {segment.mean_probability:.0%}"
    against = Counter()
    for result in results:
        first, second = result.top[0], result.top[1] if len(result.top) > 1 else ("", 0.0)
        if first[0] != segment.label:
            against[first[0]] += 1
        elif first[1] - second[1] < CLOSE_CALL:
            against[second[0]] += 1
    count = sum(against.values())
    if count and count >= SPEAK_AGAINST * len(results):
        name = against.most_common(1)[0][0]
        return (f"In {count} of {len(results)} clips another name was ahead or close, "
                f"mostly {name}")
    if len(results) == 1:
        return "Named from a single clip of about one second"
    return ""


class ActionRecorder:
    """Collects what the page needs while the video runs."""

    def __init__(self, page: ActionPage, info: VideoInfo) -> None:
        self.page = page
        self.info = info
        self.clip = PageClip(info, page.width, page.fps, page.crf)
        self.boxes: dict[str, list[tuple[float, list[int]]]] = {}
        """Subject -> ``(second, box in pixels of the page's video)``."""

    def add(self, frame: np.ndarray, index: int) -> None:
        self.clip.add(frame, index)

    def see(self, seconds: float, people: sv.Detections) -> None:
        """The people followed on a sampled frame."""
        if len(people) == 0:
            return
        for number, box in zip(people.tracker_id, people.xyxy, strict=True):
            scaled = np.round(np.asarray(box, dtype=float) * self.clip.scale).astype(int)
            self.boxes.setdefault(f"#{int(number)}", []).append((seconds, scaled.tolist()))

    def finish(self, output_dir: Path, stem: str, segments: Sequence[Segment],
               results: Mapping[str, Sequence[WindowResult]], cuts: Sequence[float],
               labels: Sequence[str], unsure_below: float) -> dict[str, Path]:
        clip = self.clip.take()
        data = self.data(stem, segments, results, cuts, labels, unsure_below, clip)
        written = write_page(TEMPLATE, output_dir / f"{stem}_actions.html", data, clip,
                             self.page.embed_mb)
        names = {"page": "action page", "video": "action page video"}
        return {names[key]: path for key, path in written.items()}

    def data(self, stem: str, segments: Sequence[Segment],
             results: Mapping[str, Sequence[WindowResult]], cuts: Sequence[float],
             labels: Sequence[str], unsure_below: float, clip: bytes) -> dict:
        """Everything the page shows, in pixels of its video and seconds of the recording."""
        length = self.clip.frames / self.clip.fps
        windows = [[r for r in results[s.subject] if r.window in s.window_ids] for s in segments]
        middles = [found[len(found) // 2] for found in windows]
        thumbs = pictures(clip, self.clip.fps, [
            (middle.mid_s, None if middle.box is None
             else [v * self.clip.scale for v in middle.box]) for middle in middles])
        named = {segment.subject for segment in segments}
        return {
            "title": self.page.title, "note": self.page.note, "stem": stem,
            "fps": round(self.clip.fps, 4), "pace": 1, "width": self.clip.width,
            "height": self.clip.height, "parts": [[0, round(length, 3), 0]], "start": 0,
            "unsure": unsure_below, "cuts": [round(cut, 2) for cut in cuts],
            "names": [[label, group] for label, group in
                      zip(labels, group_numbers(labels), strict=True)],
            "words": self.page.words,
            "people": [{"id": subject, "t": [round(t, 3) for t, _ in seen],
                        "b": [box for _, box in seen]}
                       for subject, seen in self.boxes.items() if subject in named],
            "unnamed": sum(subject not in named for subject in self.boxes),
            "segments": [
                self._segment(number, segment, found, thumb) for number, (segment, found, thumb)
                in enumerate(zip(segments, windows, thumbs, strict=True), 1)],
        }

    @staticmethod
    def _segment(number: int, segment: Segment, found: Sequence[WindowResult],
                 thumb: bytes) -> dict:
        row = segment.row()
        return {
            "id": f"S{number}", "who": segment.subject, "name": segment.label,
            # not rounded: the page rounds times and their differences as the CSV file does
            "start": segment.start_s, "end": segment.end_s, "p": row["mean_prob"],
            "clips": len(found), "unsure": segment.unsure, "doubt": doubt(segment, found),
            "others": [[name, round(value, 3)] for name, value in ranking(found)
                       if name != segment.label and value >= 0.005][:5],
            "thumb": base64.b64encode(thumb).decode(),
        }


def pictures(clip: bytes, fps: float, wanted: Sequence[tuple[float, Sequence[float] | None]]
             ) -> list[bytes]:
    """A small JPEG for every ``(second, box)``, cut from the page's own video. Without a box it
    is the whole frame."""
    found: list[bytes] = [b""] * len(wanted)
    order = sorted(range(len(wanted)), key=lambda k: wanted[k][0])
    with tempfile.TemporaryDirectory(prefix="action-page-") as folder:
        path = Path(folder) / "clip.mp4"
        path.write_bytes(clip)
        capture = cv2.VideoCapture(str(path))
        try:
            position, frame = -1, None
            for k in order:
                seconds, box = wanted[k]
                while position < round(seconds * fps):
                    ok, following = capture.read()
                    if not ok:
                        break
                    position, frame = position + 1, following
                if frame is not None:
                    found[k] = crop(frame, box)
        finally:
            capture.release()
    return found


def crop(frame: np.ndarray, box: Sequence[float] | None) -> bytes:
    """A square picture, :data:`THUMB` pixels wide, moved into the frame where it sticks out."""
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = (0, 0, width, height) if box is None else box
    side = min(max(x1 - x0, y1 - y0, 8), width, height)
    left = int(np.clip((x0 + x1 - side) / 2, 0, width - side))
    top = int(np.clip((y0 + y1 - side) / 2, 0, height - side))
    small = cv2.resize(frame[top:top + int(side), left:left + int(side)], (THUMB, THUMB),
                       interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
