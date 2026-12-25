"""The review table: one page on which a person looks over a video that a program made out of
another one, before anybody passes it on.

A project hands over the layers of the video (before, after, a matte or the masks:
:class:`LayerClip`), the stretches it falls into with the program's own doubts about them
(:class:`Stretch`), the curves of its measure of doubt (``core.logbook.Curve``) and the answers a
person can give (:class:`Answer`), and :func:`write_review` puts everything into one HTML file
(``review_table.html``) that opens with a double click and needs no server::

    clip = LayerClip(info, layers=2, width=page.width)
    clip.add(index, frame, result)            # once per frame, while the video is processed
    write_review(out, page, clip, source="film.mp4",
                 views=[View("Before"), View("After", layer=1)],
                 stretches=[Stretch("s1", "Shot 1", 0, 249, doubt="the colour jumps")],
                 answers=[Answer("Fine"), Answer("Do again", settles=False)])

**Before and after cannot drift apart.** The page holds one video whose pictures carry all layers
of a moment below each other, so the browser has no way to show frame 90 of one next to frame 91
of the other. Finished files with other frame rates or lengths are lined up by
:func:`join_videos`.

A stretch with a ``doubt`` waits in the work list until it has an answer. A person can also pull
boxes on the picture (:class:`BoxTool`: "cover somebody from here to there"). Answers and boxes
stay in the browser and are saved as a table and as one small file, which the project reads again
with :func:`load_review`. ``projects/*/review_page.py`` are the users.
"""

from __future__ import annotations

import base64
import json
import math
import tempfile
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import imageio_ffmpeg
import numpy as np
from pydantic import Field, ValidationError, model_validator

from core.config import StrictModel
from core.logbook import Curve, photo, thin
from core.recording import write_page
from core.video import VideoInfo, read_frame, read_frames, video_info

TEMPLATE = Path(__file__).with_name("review_table.html")
ASSETS = Path(__file__).resolve().parent.parent / "assets"
BLOCK = 16
"""Layers start on a multiple of this many rows: H.264 works in blocks of 16, and a block that held
the lower edge of one layer and the upper edge of the next would mix them."""
KEY_SECONDS = 0.5
"""A full picture this often, so that going back one frame does not decode half the video."""
CONTEXT = 1.8
"""A small picture shows this many times the height (or width) of what it is about."""
FINGERPRINT_WH = (32, 18)
SAME_PICTURE = 6
"""Largest difference (grey levels) in a cell of the fingerprint: decoders differ by one or two."""

Box = tuple[float, float, float, float]


class ReviewPage(StrictModel):
    """What the page says and how large its copy of the video is."""

    title: str = "Review"
    note: str = ""
    """Under the title: where the pictures are from, what the page is not. Web addresses become
    links."""
    width: int = Field(960, ge=160)
    """Width of the copy in the page, never more than the video has."""
    crf: int = Field(26, ge=0, le=51)
    embed_mb: float = Field(40.0, ge=0)
    """A larger copy is written next to the page. The views that work with a matte need it
    inside."""


# ---- the video of the page -----------------------------------------------------------------


def _discard(encoder: list, folder: tempfile.TemporaryDirectory) -> None:
    """Stop the encoder and remove the temporary video; on Windows it must be closed first."""
    while encoder:
        encoder.pop().close()
    folder.cleanup()


class LayerClip:
    """The layers of every moment below each other in one video.

    ``info`` describes the video the layers belong to (its clock and size); a layer is a BGR
    picture or a grey one (a matte, see also :func:`pack_masks`), all of the same size.
    """

    def __init__(self, info: VideoInfo, layers: int, width: int = 960, crf: int = 26) -> None:
        if layers < 1:
            raise ValueError("a clip needs at least one layer")
        self.fps, self.layers = info.fps, layers
        self.source_wh = info.resolution_wh
        self.width = min(width, info.width) // 2 * 2
        self.height = round(info.height * self.width / info.width / 2) * 2
        self.stride = math.ceil(self.height / BLOCK) * BLOCK
        self.crf = crf
        self.frames = 0
        self.finished = False
        self.first_picture = ""
        folder = tempfile.TemporaryDirectory(prefix="review-clip-")
        self.path = Path(folder.name) / "clip.mp4"
        self._encoder: list = []
        self._last = b""
        # The copy can show people: it goes even when the run is interrupted.
        self._discard = weakref.finalize(self, _discard, self._encoder, folder)

    def add(self, index: int, *pictures: np.ndarray) -> None:
        """The layers of frame ``index``. A live source skips frames: the last picture stays for
        them, so that the page keeps the time."""
        if self.finished:
            raise ValueError("the clip is finished")
        if len(pictures) != self.layers:
            raise ValueError(f"expected {self.layers} layers, got {len(pictures)}")
        while self.frames < index and self._last:
            self._write(self._last)
        if not self.first_picture:
            self.first_picture = fingerprint(pictures[0])
        self._last = np.vstack([self._fit(picture) for picture in pictures]).tobytes()
        while self.frames <= index:
            self._write(self._last)

    def picture(self, index: int, layer: int = 0) -> np.ndarray:
        """A picture out of the finished copy, for the small pictures of the list. Nothing can be
        added afterwards."""
        self._finish()
        top = layer * self.stride
        return read_frame(self.path, index)[top:top + self.height]

    def small(self, index: int, box: Sequence[float] | None = None, layer: int = 0,
              width: int = 144) -> bytes:
        """A small JPEG of the surroundings of ``box`` (pixels of the video), 16:10, or of the
        whole picture."""
        picture = self.picture(index, layer)
        if box is not None:
            k = self.width / self.source_wh[0]
            x0, y0, x1, y1 = (v * k for v in box)
            h = min(self.height, self.width / 1.6,
                    max((y1 - y0) * CONTEXT, (x1 - x0) * CONTEXT / 1.6, 32.0))
            left = min(max(0.0, (x0 + x1 - h * 1.6) / 2), self.width - h * 1.6)
            top = min(max(0.0, (y0 + y1 - h) / 2), self.height - h)
            picture = picture[int(top):round(top + h), int(left):round(left + h * 1.6)]
        return photo(picture, width)

    def take(self) -> bytes:
        """The finished video. The temporary file is gone afterwards."""
        self._finish()
        data = self.path.read_bytes()
        self._discard()
        return data

    def _finish(self) -> None:
        if not self.frames:
            raise ValueError("no picture was added")
        while self._encoder:
            self._encoder.pop().close()
        self.finished = True

    def _fit(self, picture: np.ndarray) -> np.ndarray:
        if picture.ndim == 2:
            picture = cv2.cvtColor(picture.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        if picture.shape[1::-1] != (self.width, self.height):
            picture = cv2.resize(picture, (self.width, self.height),
                                 interpolation=cv2.INTER_AREA)
        return cv2.copyMakeBorder(picture, 0, self.stride - self.height, 0, 0,
                                  cv2.BORDER_REPLICATE)

    def _write(self, picture: bytes) -> None:
        if not self._encoder:
            # BT.709, and said so: a browser guesses the matrix of an unmarked video from its
            # height, which here is that of all layers together.
            tags = [part for name in ("colorspace", "color_primaries", "color_trc")
                    for part in (f"-{name}", "bt709")]
            encoder = imageio_ffmpeg.write_frames(
                str(self.path), (self.width, self.stride * self.layers), fps=self.fps,
                codec="libx264", pix_fmt_in="bgr24", pix_fmt_out="yuv420p", quality=None,
                macro_block_size=1, ffmpeg_log_level="error",
                output_params=["-vf", "scale=out_color_matrix=bt709:out_range=tv", *tags,
                               "-crf", str(self.crf), "-preset", "veryfast",
                               "-g", str(max(1, round(self.fps * KEY_SECONDS))),
                               "-movflags", "+faststart"])
            encoder.send(None)  # starts ffmpeg
            self._encoder.append(encoder)
        self._encoder[0].send(picture)
        self.frames += 1


def join_videos(paths: Sequence[str | Path], width: int = 960, crf: int = 26) -> LayerClip:
    """The layers from finished files. The first file sets the clock: at each of its frames the
    others show what they show at that moment, also when their frame rate or length differs (the
    last picture stays when one ends sooner)."""
    infos = [video_info(path) for path in paths]
    clip = LayerClip(infos[0], len(paths), width, crf)
    others = [read_frames(path) for path in paths[1:]]
    shown, places = [None] * len(others), [-1] * len(others)
    for index, first in enumerate(read_frames(paths[0])):
        for number, (stream, info) in enumerate(zip(others, infos[1:], strict=True)):
            wanted = math.floor(index / infos[0].fps * info.fps + 1e-6)
            while places[number] < wanted:
                places[number] += 1
                picture = next(stream, None)
                if picture is None:
                    places[number] = wanted
                else:
                    shown[number] = picture
        if any(picture is None for picture in shown):
            raise ValueError("a video without pictures")
        clip.add(index, first, *shown)
    return clip


def pack_masks(masks: np.ndarray | Sequence[np.ndarray], size_wh: tuple[int, int],
               count: int | None = None) -> list[np.ndarray]:
    """Any number of boolean masks as layers, three to a picture (red, green, blue), in the
    order of ``Masks.parts``. ``count``: how many there can be, so that every frame has the same
    number of layers."""
    count = len(masks) if count is None else count
    layers = [np.zeros((size_wh[1], size_wh[0], 3), np.uint8)
              for _ in range(max(1, math.ceil(count / 3)))]
    for number, mask in enumerate(masks):
        layers[number // 3][..., 2 - number % 3][np.asarray(mask, dtype=bool)] = 255
    return layers


def fingerprint(picture: np.ndarray) -> str:
    """A tiny grey copy as text, to tell whether a saved review was made for this recording."""
    grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY) if picture.ndim == 3 else picture
    small = cv2.resize(grey, FINGERPRINT_WH, interpolation=cv2.INTER_AREA)
    return base64.b64encode(small.astype(np.uint8).tobytes()).decode()


# ---- what the page is about ----------------------------------------------------------------


@dataclass
class View:
    """One way to look at a frame; the page compares any two of them."""

    name: str
    layer: int = 0
    show: Literal["picture", "marked", "cutout", "swap"] = "picture"
    """``picture``: the layer as it is. With the page's masks: ``marked`` tints them on the layer,
    ``cutout`` keeps only what is inside, ``swap`` puts it before another background, which the
    person picks in the page."""


@dataclass
class Mask:
    name: str
    colour: str = "#6f45f2"


@dataclass
class Masks:
    """Which layers hold masks: from ``layer`` on, three to a picture (:func:`pack_masks`), or one
    soft matte as a grey picture."""

    layer: int
    parts: Sequence[Mask]
    tint: float = 0.55


@dataclass
class Backdrop:
    """Start of the ``swap`` view: a JPEG, or a colour."""

    picture: bytes = b""
    colour: str = "#1f6f5c"
    colour_command: str = ""
    """How the program makes the video with the chosen colour; ``{colour}`` is filled in."""
    picture_command: str = ""
    """The same for a picture; ``{file}`` is filled in."""


@dataclass
class Stretch:
    """A piece of the video to decide on. Frames, both ends included."""

    id: str
    title: str
    first: int
    last: int
    at: int | None = None
    """The frame that shows it best (default: ``first``)."""
    doubt: str = ""
    """Why a person has to look; such stretches wait in the work list."""
    group: str = ""
    """The :class:`Group` it belongs to."""
    facts: Mapping[str, str] = field(default_factory=dict)
    picture: bytes = b""
    """A small JPEG for the list."""
    where: Sequence[tuple[int, float, float, float, float]] = ()
    """``(frame, x0, y0, x1, y1)`` in pixels of the video: where to look. In between it moves in a
    straight line."""
    moments: Sequence[tuple[int, str]] = ()
    """Frames worth a jump inside it, with a short label."""
    parts: Sequence[tuple[int, int]] = ()
    """The frames the doubt is about, where they are only parts of it (default: all)."""
    answer: str = ""
    """What a person said about it before (from a saved review)."""
    applied: str = ""
    """The answer this run has already carried out, for answers with ``redo``."""
    note: str = ""


@dataclass
class Group:
    """What several stretches belong to: an object, a person. Shown on a view of its own."""

    id: str
    name: str
    facts: Mapping[str, str] = field(default_factory=dict)
    pictures: Sequence[tuple[int, bytes]] = ()
    """``(frame, JPEG)``: a click goes there."""
    curve: int | None = None
    """Number of its curve."""
    mask: int | None = None
    """Number of its mask."""


@dataclass
class Answer:
    name: str
    settles: bool = True
    """``False``: looked at, but the video still needs work ("Do again")."""
    mix: float = 1.0
    """The page previews the decision with this share of the result over the original: 0.5 is
    half the change, 0 the original."""
    redo: bool = False
    """The program carries it out on its next run, when it reads the saved review; until then the
    stretch still needs work. Set ``Stretch.applied`` in that run."""
    asks_box: bool = False
    """The answer needs a box ("Somebody shows")."""


@dataclass
class BoxTool:
    """A person pulls a box on the picture."""

    kind: str
    """Saved with the box."""
    button: str
    """"Cover somebody"."""
    noun: str
    """Heading of a box: "Cover", "Correction"."""
    help: str = ""
    spans: bool = True
    """It lasts from one frame to another and can be pulled again on later frames, to follow a
    movement. ``False``: it belongs to one frame."""
    effect: Literal["cover", "outline"] = "outline"
    """``cover``: the page hides what is inside, as the program will."""
    target: bool = False
    """It belongs to one of the groups (which object is corrected)."""
    from_frame: int = 0
    """The first frame it can be used on."""


@dataclass
class Recipe:
    """The boxes as text a project's config or command line already takes: ``head``, then ``line``
    for every box with ``{frame}``, ``{target}`` and the corners ``{x0} {y0} {x1} {y1}``."""

    title: str
    head: str
    line: str
    units: Literal["relative", "pixel"] = "relative"


@dataclass
class Gate:
    """The video counts as cleared only when every doubtful stretch has an answer that settles it,
    no box waits for another run, and (``watch``) every frame was on the screen once."""

    about: str
    """What the page cannot do. Always shown."""
    watch: bool = True
    closed: str = "Not cleared"
    open: str = "Cleared"


# ---- what a person said, saved and read again ----------------------------------------------


class Recording(StrictModel):
    """Which video a review was made for."""

    file: str = ""
    width: int
    height: int
    fps: float
    frames: int
    first_picture: str = ""


class GivenAnswer(StrictModel):
    id: str
    title: str = ""
    first: int = Field(ge=0)
    last: int = Field(ge=0)
    answer: str = ""
    note: str = ""


class DrawnBox(StrictModel):
    """A box a person pulled, in pixels of the video, from ``first`` to ``last``."""

    kind: str
    first: int = Field(ge=0)
    last: int = Field(ge=0)
    boxes: list[tuple[int, float, float, float, float]] = Field(min_length=1)
    """``(frame, x0, y0, x1, y1)``, in order of time."""
    target: str = ""
    note: str = ""

    @model_validator(mode="after")
    def _check(self) -> DrawnBox:
        if self.last < self.first:
            raise ValueError("a box ends before it starts")
        self.boxes = sorted(self.boxes)
        if any(x1 <= x0 or y1 <= y0 for _, x0, y0, x1, y1 in self.boxes):
            raise ValueError("a box without area")
        return self

    def at(self, frame: int) -> Box | None:
        """The box on ``frame``: a straight line between the pulled ones, still before the first
        and after the last of them; ``None`` outside its time."""
        return moved(self.boxes, frame) if self.first <= frame <= self.last else None


def moved(boxes: Sequence[tuple[int, float, float, float, float]], frame: int) -> Box:
    """Between two boxes ``(frame, x0, y0, x1, y1)``, a straight line; outside them, the nearest."""
    before = [box for box in boxes if box[0] <= frame]
    after = [box for box in boxes if box[0] > frame]
    if not before or not after:
        return tuple(float(v) for v in (before[-1] if before else after[0])[1:])
    a, b = before[-1], after[0]
    share = (frame - a[0]) / (b[0] - a[0])
    return tuple(p + (q - p) * share for p, q in zip(a[1:], b[1:], strict=True))


class Review(StrictModel):
    """The file the page saves (``<name>_review.json``)."""

    made_for: Recording
    title: str = ""
    checked_by: str = ""
    saved: str = ""
    result: str = ""
    """The page's own summary at that moment: "Not cleared: 3 places left"."""
    statement: str = ""
    answers: list[GivenAnswer] = Field(default_factory=list)
    boxes: list[DrawnBox] = Field(default_factory=list)

    def check(self, info: VideoInfo, first_frame: np.ndarray | None = None) -> None:
        """Refuse a review of another recording: its frames and boxes would hit the wrong
        places."""
        made = self.made_for
        if (made.width, made.height) != info.resolution_wh or abs(made.fps - info.fps) > 0.05 \
                or (info.total_frames is not None and made.frames > info.total_frames):
            raise ValueError(
                f"this review was made for another video ({made.file or 'no name'}, {made.width} x "
                f"{made.height}, {made.frames} frames at {made.fps:g} fps)")
        if first_frame is not None and made.first_picture:
            old, new = (np.frombuffer(base64.b64decode(text), np.uint8).astype(int)
                        for text in (made.first_picture, fingerprint(first_frame)))
            if old.size != new.size or np.abs(old - new).max() > SAME_PICTURE:
                raise ValueError(f"this review was made for another video ({made.file or 'no name'}"
                                 "): the first picture differs")


def load_review(path: str | Path) -> Review:
    """Read a file the page saved."""
    path = Path(path)
    try:
        return Review.model_validate_json(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise FileNotFoundError(f"no such review file: {path}") from None
    except (ValidationError, UnicodeDecodeError) as error:
        raise ValueError(f"{path} is not a file saved by the review page: {error}") from error


# ---- the page ------------------------------------------------------------------------------


def run_command(project: str, source: str | Path, flags: str) -> str:
    """The command that makes the video again. ``source`` is named unless it is a sample of the
    repository, which is the default anyway."""
    path = Path(getattr(source, "name", source)) if not isinstance(source, Path) else source
    sample = isinstance(source, Path) and ASSETS in path.resolve().parents
    return f"python projects/{project}/run.py " + ("" if sample else f'--source "{path.name}" ') \
        + flags


def _code(jpeg: bytes) -> str:
    return base64.b64encode(jpeg).decode()


def review_data(page: ReviewPage, clip: LayerClip, *, views: Sequence[View],
                stretches: Sequence[Stretch], answers: Sequence[Answer], source: str = "",
                curves: Sequence[Curve] = (), masks: Masks | None = None,
                groups: Sequence[Group] = (), tools: Sequence[BoxTool] = (),
                recipes: Sequence[Recipe] = (), boxes: Sequence[DrawnBox] = (),
                backdrop: Backdrop | None = None, gate: Gate | None = None,
                facts: Sequence[tuple[str, str]] = (), statement: str = "", again: str = "",
                blind: str = "", plain: str = "no doubt", side_by_side: bool = False,
                markable: bool = False,
                noun: tuple[str, str] = ("place", "places"),
                group_noun: tuple[str, str] = ("object", "objects")) -> dict:
    """Everything the page shows, without the video.

    ``curves``: the program's measures, all of one unit; with more than three, the page shows the
    one of the chosen group.

    ``source``: file name of the original. ``boxes``: the ones this run already used. ``facts``:
    ``(value, label)`` for the list view. ``statement``: goes with every saved list ("the colours
    are invented"). ``again``: the command that uses the saved file, with ``{file}`` for its name.
    ``blind``: what the work list cannot contain, said above it. ``plain``: what the stretches
    without a doubt are called in the legend. ``side_by_side``: start with two pictures instead of
    the wipe line. ``markable``: a person can mark a moment of their own; it is saved with the
    rest and gets the first answer that does not settle."""
    last = clip.frames - 1
    if not views or not answers:
        raise ValueError("a review needs views and answers")
    if len({stretch.id for stretch in stretches}) != len(stretches):
        raise ValueError("every stretch needs its own id")
    names = {answer.name for answer in answers} | {""}
    known = {group.id for group in groups} | {""}
    for stretch in stretches:
        if not 0 <= stretch.first <= stretch.last <= last:
            raise ValueError(f"{stretch.id}: frames {stretch.first} to {stretch.last} are not "
                             f"inside 0 to {last}")
        if any(not stretch.first <= a <= b <= stretch.last for a, b in stretch.parts):
            raise ValueError(f"{stretch.id}: a part lies outside of it")
        if stretch.group not in known:
            raise ValueError(f"{stretch.id}: no group {stretch.group!r}")
    if masks is None and any(view.show != "picture" for view in views):
        raise ValueError("a view with a mask needs masks")
    layers = [view.layer for view in views]
    if masks is not None:
        layers.append(masks.layer + math.ceil(len(masks.parts) / 3) - 1)
    if max(layers) >= clip.layers:
        raise ValueError(f"the video has {clip.layers} layers")
    if len({curve.unit for curve in curves}) > 1:
        raise ValueError("the curves share one axis: all need the same unit")
    width, height = clip.source_wh
    return {
        "title": page.title, "note": page.note, "noun": list(noun), "group_noun": list(group_noun),
        "statement": statement, "again": again, "blind": blind,
        "plain": plain, "side_by_side": side_by_side, "markable": markable,
        "width": width, "height": height, "fps": clip.fps, "frames": clip.frames,
        "recording": {"file": source, "width": width, "height": height, "fps": clip.fps,
                      "frames": clip.frames, "first_picture": clip.first_picture},
        "layer": {"width": clip.width, "height": clip.height, "stride": clip.stride,
                  "count": clip.layers},
        "views": [asdict(view) for view in views],
        "masks": None if masks is None else {
            "layer": masks.layer, "tint": masks.tint,
            "parts": [asdict(part) for part in masks.parts]},
        "backdrop": None if backdrop is None else {
            "picture": _code(backdrop.picture), "colour": backdrop.colour,
            "colour_command": backdrop.colour_command,
            "picture_command": backdrop.picture_command},
        "curves": [{
            "label": curve.label, "unit": curve.unit, "digits": curve.digits,
            "marks": [[float(level), name] for level, name in curve.marks],
            "points": [[round(t, 3), None if v is None else round(v, 4)]
                       for t, v in thin(curve.points)]} for curve in curves],
        "stretches": [{
            "id": stretch.id, "title": stretch.title, "first": stretch.first, "last": stretch.last,
            "at": min(last, max(0, stretch.first if stretch.at is None else stretch.at)),
            "doubt": stretch.doubt, "group": stretch.group,
            "facts": {key: str(value) for key, value in stretch.facts.items()},
            "picture": _code(stretch.picture),
            "where": [[int(frame), *(round(float(v), 1) for v in box)]
                      for frame, *box in sorted(stretch.where)],
            "moments": [[int(frame), label] for frame, label in stretch.moments],
            "parts": [[int(a), int(b)] for a, b in stretch.parts],
            "answer": stretch.answer if stretch.answer in names else "", "note": stretch.note,
            "applied": stretch.applied,
        } for stretch in sorted(stretches, key=lambda stretch: (stretch.first, stretch.last))],
        "groups": [{
            "id": group.id, "name": group.name, "curve": group.curve, "mask": group.mask,
            "facts": {key: str(value) for key, value in group.facts.items()},
            "pictures": [[int(frame), _code(jpeg)] for frame, jpeg in group.pictures],
        } for group in groups],
        "answers": [asdict(answer) for answer in answers],
        "tools": [asdict(tool) for tool in tools],
        "recipes": [asdict(recipe) for recipe in recipes],
        "boxes": [json.loads(box.model_dump_json()) for box in boxes],
        "gate": None if gate is None else asdict(gate),
        "facts": [[str(value), label] for value, label in facts],
    }


def write_review(out: str | Path, page: ReviewPage, clip: LayerClip, **parts) -> dict[str, Path]:
    """Write the page to ``out``; the other arguments are those of :func:`review_data`. Returns
    ``{"page": out}``, with ``"video"`` when the copy was too large to go inside."""
    data = review_data(page, clip, **parts)
    return write_page(TEMPLATE, Path(out), data, clip.take(), page.embed_mb)
