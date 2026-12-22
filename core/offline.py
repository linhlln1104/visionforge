"""File pipelines that analyse the whole input before yielding an edited video."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from core.video import VideoInfo, VideoWriter, open_frames


def replay_frames(source: Path, count: int) -> Iterator[np.ndarray]:
    """Reopen exactly the measured prefix, in decode order, without seeking.

    Use the observation count, since a time limit or a bad container duration
    can make the reported frame count differ from the frames actually analysed.
    """
    if count < 0:
        raise ValueError("Frame count cannot be negative")
    if not count:
        return
    _, stream = open_frames(source, max_frames=count)
    with closing(stream):
        for index in range(count):
            frame = next(stream, None)
            if frame is None:
                raise ValueError(
                    f"The recording changed while rendering. Decoded {index} of {count} frames."
                )
            yield frame


def write_window(source: Path, path: Path, start: int, stop: int, *, fps: float) -> Path:
    """Export unannotated frames [start, stop) at constant fps for review.

    Stage in the destination directory so a truncated input cannot replace an
    earlier complete clip. Indices refer to the original file, starting at zero.
    """
    if not 0 <= start < stop or not 0 < fps < float("inf"):
        raise ValueError("Expected 0 <= start < stop and a finite positive fps")
    if source.resolve() == path.resolve():
        raise ValueError("A review clip cannot overwrite its source")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "clip.mp4"
        with closing(replay_frames(source, stop)) as frames, VideoWriter(staged, fps) as writer:
            for index, frame in enumerate(frames):
                if index >= start:
                    writer.write(frame)
        staged.replace(path)
    return path


class OfflinePipeline(ABC):
    """Opt into the analysis/render path of core.runner.run_pipeline.

    Output frames may differ in number, resolution and cadence from the input.
    Keep only the measurements needed to render, or reopen the source in render.
    When rereading, respect the number of observations made before max_frames.
    """

    @abstractmethod
    def start(self, info: VideoInfo) -> None:
        """Reset state before the first observation."""

    @abstractmethod
    def observe(self, frame: np.ndarray, index: int, time_s: float) -> None:
        """Analyse one BGR frame and its presentation time from the first frame."""

    def render_fps(self, info: VideoInfo) -> float:
        """Output cadence, requested once after the last observation."""
        return info.fps

    @abstractmethod
    def render(self, source: Path) -> Iterator[np.ndarray]:
        """Yield the finished video in display order."""

    @abstractmethod
    def summary(self) -> dict:
        """JSON results after rendering."""

    @abstractmethod
    def table(self) -> list[dict]:
        """Standard CSV export after rendering."""
