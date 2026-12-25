"""Search many videos at once: index every clip of a folder, then type a word in one page.

Each clip gets the same index file as in ``run.py`` (``<name>_index.json``); a clip whose index is
newer than the clip and was made with the same settings is not looked at again. The page
(``core/finder.py``) holds every moment at the search confidence, with a picture, and joins the
names that a typed word stands for, by the rules of ``logic.find_moments``. No model is needed to
search.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from logic import (
    DENIED,
    IRREGULAR_PLURALS,
    SYNONYMS,
    MomentSettings,
    VideoIndex,
    Vocabulary,
    expand,
    find_moments,
    frame_score,
)
from pydantic import Field
from results import iter_frames_at

from core.config import StrictModel
from core.finder import Clip, FinderPage, Item, Words, crop_thumb, write_finder

if TYPE_CHECKING:
    from pipeline import VideoSearchPipeline

READERS = 4
"""Videos whose pictures are cut out at the same time."""


class LibraryConfig(StrictModel):
    """Which videos to search together."""

    videos: list[str] = Field(min_length=1)
    """File names or patterns (``../../assets/*/sample*.mp4``), relative to the config file."""
    page: FinderPage = Field(default_factory=lambda: FinderPage(title="Video search"))
    examples: list[str] = Field(default_factory=lambda: ["person", "car", "bus", "bag"])
    """Words offered as buttons."""


def find_videos(patterns: Sequence[str], folder: Path) -> list[Path]:
    """The files the patterns name, each once, sorted."""
    found: set[Path] = set()
    for pattern in patterns:
        path = Path(pattern)
        root, parts = (Path(path.anchor), path.parts[1:]) if path.is_absolute() \
            else (folder, path.parts)
        while parts and not any(sign in parts[0] for sign in "*?["):
            root, parts = root / parts[0], parts[1:]
        found |= {match.resolve() for match in (root.glob("/".join(parts)) if parts else [root])
                  if match.is_file()}
    return sorted(found)


def clip_names(videos: Sequence[Path]) -> list[str]:
    """A short name per video: its file name, with the folder's where that is not enough."""
    stems = [video.stem for video in videos]
    if len(set(stems)) == len(stems):
        return stems
    return [f"{video.parent.name}-{video.stem}" for video in videos]


def up_to_date(path: Path, video: Path, settings: dict) -> bool:
    """Is there an index of this video, made with the same settings?"""
    if not path.is_file() or path.stat().st_mtime < video.stat().st_mtime:
        return False
    try:
        made = VideoIndex.load(path).model
    except (ValueError, KeyError, OSError):
        return False
    return all(made.get(key) == value for key, value in settings.items() if key != "device")


def index_videos(pipeline: VideoSearchPipeline, videos: Sequence[Path], names: Sequence[str],
                 folder: Path, progress: Callable[[str], None] = print) -> list[Path]:
    """Look at every video that has no current index; returns the index files."""
    from core.video import read_frames, video_info

    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"{name}_index.json" for name in names]
    for number, (video, name, path) in enumerate(zip(videos, names, paths, strict=True), 1):
        if up_to_date(path, video, pipeline.model_info()):
            continue
        pipeline.start(video_info(video))
        pipeline.index.source = video.name
        last = -1
        for index, frame in enumerate(read_frames(video)):
            last = index
            if index >= pipeline.next_frame:
                pipeline.sample(frame, index)
                pipeline.next_frame = index + pipeline.every_frames
        pipeline.index.frames = last + 1
        pipeline.index.save(path)
        progress(f"{number} of {len(videos)}  {name}: {len(pipeline.index.sampled)} frames "
                 f"looked at")
    return paths


def library_items(index: VideoIndex, clip: int, settings: MomentSettings,
                  pictures: Callable[[Sequence[int]], Iterable[tuple[int, np.ndarray]]]
                  ) -> list[Item]:
    """One item per name and stretch of time, also those too short to be a moment alone: with
    the other names of a word they may be long enough. ``pictures(frames)`` gives the frames of
    those numbers one after the other."""
    loose = MomentSettings(settings.confidence, settings.gap_s, 1, None)
    by_name: dict[str, list] = {}
    for detection in index.detections:
        if detection.conf >= settings.confidence:
            by_name.setdefault(detection.name, []).append(detection)
    moments = [moment for name in sorted(by_name)
               for moment in find_moments(replace(index, detections=by_name[name]), [name], name,
                                          loose)]
    shown: dict[int, list[int]] = {}
    for number, moment in enumerate(moments):
        shown.setdefault(moment.best_frame, []).append(number)
    thumbs = {number: crop_thumb(picture, moments[number].best_box, quality=62)
              for frame, picture in pictures(list(shown)) for number in shown[frame]}
    width, height = index.width, index.height
    items = []
    for number, moment in enumerate(moments):
        items.append(Item(
            clip=clip, label=moment.query, start=moment.start_s, end=moment.end_s,
            at=moment.best_s, score=moment.peak_conf,
            quality=frame_score(moment.best_conf, moment.best_box, width, height),
            thumb=thumbs.get(number, b""),
            boxes=[(index.time(at), hit.box[0] / width, hit.box[1] / height,
                    hit.box[2] / width, hit.box[3] / height)
                   for at, hits in moment.frame_hits.items() for hit in hits]))
    return items


def words(vocabulary: Vocabulary, settings: MomentSettings, examples: Sequence[str]) -> Words:
    """Everything the page needs to understand a typed word like ``logic.map_query`` does."""
    known = {term: expand(term, vocabulary) for term in SYNONYMS}
    return Words(
        known={term: names for term, names in known.items() if names},
        vocabulary=vocabulary.allowed(), refused=DENIED, irregular=IRREGULAR_PLURALS,
        examples=examples, gap=settings.gap_s, min_hits=settings.min_hits)


def write_library(out: Path, config: LibraryConfig, videos: Sequence[Path],
                  names: Sequence[str], indexes: Sequence[Path], settings: MomentSettings,
                  vocabulary: Vocabulary | None = None) -> tuple[Path, dict]:
    """Write the page; returns it and a few numbers about it."""
    def one(number: int) -> tuple[Clip, list[Item], int]:
        index, video = VideoIndex.load(indexes[number]), videos[number]
        words = names[number].replace("-sample", "").replace("ppe", "PPE").replace("-", " ")
        title = words[:1].upper() + words[1:]
        return (Clip(title, video, index.duration_s, index.step_s),
                library_items(index, number, settings,
                              lambda frames: iter_frames_at(video, frames)), len(index.sampled))

    with ThreadPoolExecutor(READERS) as pool:
        parts = list(pool.map(one, range(len(videos))))
    clips = [clip for clip, _, _ in parts]
    items = [item for _, found, _ in parts for item in found]
    write_finder(out, config.page, clips, items,
                 words=words(vocabulary or Vocabulary.from_file(), settings, config.examples),
                 noun=("moment", "moments"))
    seconds = math.fsum(clip.duration for clip in clips)
    return out, {"videos": len(clips), "seconds": round(seconds, 1),
                 "frames_looked_at": sum(looks for _, _, looks in parts),
                 "names": len({item.label for item in items}), "stretches": len(items)}
