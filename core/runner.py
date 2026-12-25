"""Run a frame or offline pipeline over a video and write the standard outputs.

A project implements :class:`FramePipeline`; :func:`run_pipeline` does the rest:

* ``<stem>_annotated.mp4``  - the frames returned by ``process``;
* ``<stem>_summary.json``   - run metadata plus the project's ``summary()``;
* ``<stem>_summary.csv``    - the project's ``table()`` rows;
* anything else the project writes in an optional ``finish(output_dir, stem)`` method
  (a heatmap image, a per-object table, snapshots ...), reported as ``RunResult.extras``;
* with an ``events:`` section in the config and a pipeline that emits events
  (``core.events.EventSource``): ``<stem>_events.jsonl`` and ``<stem>_evidence/``.

The source is a video file or a live one (webcam, stream): see :func:`run_pipeline`.
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import numpy as np

from core.config import EventsConfig
from core.events import NULL_HUB, open_hub
from core.offline import OfflinePipeline
from core.video import FrameStream, LiveSource, Source, VideoInfo, VideoWriter, open_frames

ProgressCallback = Callable[[int, int | None], None]
"""Called as ``progress(frames_done, frames_total)`` after every frame."""


class FramePipeline(Protocol):
    """What a project provides to be runnable from the CLI and the Gradio app."""

    def start(self, info: VideoInfo) -> None:
        """Reset all state for a new video (trackers, counters, pixel geometry)."""

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        """Analyse one BGR frame and return the annotated frame (same size).

        ``index`` is the frame's position on the video's clock: ``index / info.fps`` is its
        time in seconds. It always increases, by exactly 1 for a file; on a real-time source
        it jumps over the frames that were skipped while the previous one was processed.
        """

    def summary(self) -> dict:
        """JSON-serialisable results accumulated so far."""

    def table(self) -> list[dict]:
        """Flat rows for the CSV export and for on-screen tables."""

    # Optional, looked up with getattr so existing pipelines need not define it:
    #
    #     def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
    #         """Write extra result files once the video is done; return {label: path}."""


@dataclass(frozen=True)
class RunResult:
    video_path: Path
    summary_path: Path
    table_path: Path
    summary: dict
    table: list[dict]
    info: VideoInfo
    frames: int
    seconds: float
    extras: dict[str, Path] = field(default_factory=dict)
    """Extra files written by the pipeline's ``finish`` hook, by label (and the events log,
    as ``"event log"``, when the run had events)."""
    events_path: Path | None = None
    """``<stem>_events.jsonl`` when the run had events."""
    evidence_dir: Path | None = None
    """``<stem>_evidence/`` (snapshots and clips) when the run kept evidence."""

    @property
    def fps(self) -> float:
        """End-to-end processing speed (inference, drawing and encoding)."""
        return self.frames / self.seconds if self.seconds > 0 else 0.0


def write_table(path: str | Path, rows: list[dict]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


WINDOW_TITLE = "visionforge - press q to stop"


def _open_window() -> None:
    import cv2  # local: only needed with show=True

    try:
        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    except cv2.error as error:
        raise RuntimeError("Cannot open a preview window here (no display, or a headless "
                           "OpenCV build). Run without --show.") from error


def _show(frame: np.ndarray) -> bool:
    """Display one frame; return False once the user asks to stop (q, Esc or closing)."""
    import cv2

    cv2.imshow(WINDOW_TITLE, frame)
    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
        return False
    return cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) >= 1


def _close_window() -> None:
    import cv2

    try:
        cv2.destroyAllWindows()
    except cv2.error:  # nothing to close: no window system
        pass


def run_pipeline(
    pipeline: FramePipeline | OfflinePipeline,
    source: Source,
    output_dir: str | Path,
    *,
    max_frames: int | None = None,
    stem: str | None = None,
    progress: ProgressCallback | None = None,
    show: bool = False,
    events: EventsConfig | None = None,
    reconnect_s: float | None = None,
    max_seconds: float | None = None,
) -> RunResult:
    """Process ``source`` and write the video, JSON and CSV outputs.

    An OfflinePipeline needs a recording. It observes the input with timestamps and
    renders a new timeline after analysis. Its optional max_seconds is measured from the
    first presentation timestamp. Pressing q closes this preview but leaves the edit intact.

    ``source`` is a video file or a :class:`~core.video.LiveSource` (webcam, stream). A live
    source has no end: it is processed until ``max_frames``, until the stream stops, or
    until the user stops it - with ``q`` in the preview window (``show=True``) or Ctrl+C.
    However it stops, the outputs are finalised and written.

    On a real-time source the model may be slower than the camera. Frames that arrive
    meanwhile are skipped, ``index`` follows the wall clock (so ``index / fps`` stays the true
    time) and the result video repeats the last annotated frame over the gap, so it plays at
    real speed. A network stream that drops is opened again for up to ``reconnect_s`` seconds
    (default 60 for a URL, 0 - end the run - for a webcam); outages are listed in the summary.

    ``events`` (default: ``pipeline.config.events``, if any) turns on ``core.events`` for a
    pipeline that emits them: the runner owns the run's hub, gives it each annotated frame
    and closes it at the end; ``RunResult.events_path`` / ``evidence_dir`` point at the files.
    With ``events.desk`` the run also writes ``<stem>_desk.html`` (``core.desk``).
    """
    offline = isinstance(pipeline, OfflinePipeline)
    if offline and isinstance(source, LiveSource):
        raise ValueError("This project needs a recorded video file for offline analysis")
    if max_seconds is not None and (not offline or not 0 < max_seconds < math.inf):
        raise ValueError("max_seconds requires an offline pipeline and a positive duration")
    if not isinstance(source, LiveSource):
        source = Path(source)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = stem or source.stem

    if reconnect_s is None:
        reconnect_s = 60.0 if isinstance(source, LiveSource) and isinstance(source.target, str) \
            else 0.0
    if events is None:
        events = getattr(getattr(pipeline, "config", None), "events", None)
    if offline and events and events.enabled:
        raise ValueError("Event clips require a frame pipeline with the original timeline")
    started_at = datetime.now(UTC)
    info, stream = open_frames(source, max_frames, reconnect_seconds=reconnect_s)
    total = info.total_frames
    if total is not None and max_frames is not None:
        total = min(total, max_frames)
    elif total is None:
        total = max_frames

    if isinstance(pipeline, OfflinePipeline):
        assert isinstance(source, Path)
        return _offline(pipeline, source, output_dir, stem, info, stream, total, progress,
                        show, started_at, max_seconds)
    hub = open_hub(events, pipeline, output_dir, stem, fps=info.fps,
                   frame_size=info.resolution_wh, camera=source.stem, live=info.realtime,
                   started=started_at)
    if hub.enabled:
        pipeline.events = hub
    try:
        result = _run(pipeline, source, output_dir, stem, info, stream, hub, total, progress,
                      show, started_at)
    finally:
        if hub.enabled:
            hub.close()  # idempotent: _run closed it already unless something failed
            pipeline.events = NULL_HUB
    if hub.enabled and events is not None and events.desk and result.events_path:
        from core.desk import is_sample, load_words, write_desk  # local: few runs need it

        result.extras["event desk"] = write_desk(
            [result.events_path], output_dir / f"{stem}_desk.html",
            load_words(events.desk, is_sample(events.desk, source)))
    return result


def _run(pipeline: FramePipeline, source: Source, output_dir: Path, stem: str, info: VideoInfo,
         stream, hub, total: int | None, progress: ProgressCallback | None, show: bool,
         started_at: datetime) -> RunResult:
    pipeline.start(info)
    if show:
        _open_window()
    video_path = output_dir / f"{stem}_annotated.mp4"
    started = time.perf_counter()
    frames = 0
    index = -1
    try:
        with VideoWriter(video_path, fps=info.fps) as writer:
            for frame in stream:
                previous = index
                index += 1
                if info.realtime:  # skipped frames still take time: follow the wall clock
                    index = max(index, int((time.perf_counter() - started) * info.fps))
                annotated = pipeline.process(frame, index)
                for _ in range(index - previous):
                    writer.write(annotated)
                hub.frame(index, annotated)
                frames += 1
                if progress is not None:
                    progress(frames, total)
                if show and not _show(annotated):
                    break
    except KeyboardInterrupt:
        if frames == 0:
            raise
        print("\nstopped - writing the results for the frames processed so far")
    finally:
        stream.close()
        if show:
            _close_window()
    seconds = time.perf_counter() - started
    if frames == 0:
        raise RuntimeError(f"No frames could be read from {source}")

    return _save(pipeline, source, output_dir, stem, info, stream, hub, started_at, frames,
                 seconds, video_path, index)


def _offline(pipeline: OfflinePipeline, source: Path, output_dir: Path, stem: str,
             info: VideoInfo, stream: FrameStream, total: int | None,
             progress: ProgressCallback | None, show: bool, started_at: datetime,
             max_seconds: float | None) -> RunResult:
    """Measure on input time and encode the new timeline only after analysis."""
    started = time.perf_counter()
    frames = repaired = 0
    previous = 0.0
    origin = None
    try:
        pipeline.start(info)
        for frame in stream:
            pts = stream.presentation_s
            valid = pts is not None and math.isfinite(pts)
            if origin is None and valid:
                # Missing leading timestamps have already consumed nominal intervals.
                origin = pts - frames / info.fps
            timestamp = pts - origin if valid else None
            repair = timestamp is None or (frames > 0 and timestamp <= previous)
            t = (previous + 1 / info.fps if frames else 0.0) if repair else timestamp
            if max_seconds is not None and t >= max_seconds:
                break
            repaired += int(repair)
            pipeline.observe(frame, frames, t)
            frames += 1
            previous = t
            if progress:
                progress(frames, total)
    finally:
        stream.close()
    if not frames:
        raise RuntimeError(f"No frames could be read from {source}")
    fps = pipeline.render_fps(info)
    if not 0 < fps < math.inf:
        raise ValueError("The output frame rate must be finite and positive")
    video_path = output_dir / f"{stem}_annotated.mp4"
    if show:
        _open_window()
    try:
        with VideoWriter(video_path, fps=fps) as writer:
            for edited in pipeline.render(source):
                writer.write(edited)
                if show and not _show(edited):
                    # A shortened render would invalidate the source-frame index.
                    _close_window()
                    show = False
    finally:
        if show:
            _close_window()
    if not writer.frames_written:
        raise RuntimeError("The offline pipeline produced no output frames")
    render = {"frames": writer.frames_written, "fps": fps,
              "duration_s": round(writer.frames_written / fps, 6),
              "last_input_s": round(previous, 6), "timestamps_repaired": repaired}
    return _save(pipeline, source, output_dir, stem, info, stream, NULL_HUB, started_at,
                 frames, time.perf_counter() - started, video_path, frames - 1, render)


def _save(pipeline: FramePipeline | OfflinePipeline, source: Source, output_dir: Path,
          stem: str, info: VideoInfo, stream, hub, started_at: datetime, frames: int,
          seconds: float, video_path: Path, index: int, render: dict | None = None) -> RunResult:
    table = pipeline.table()
    outages = getattr(stream, "outages", [])
    summary = {
        "source": source.name,
        "started_at": started_at.isoformat(timespec="seconds").replace("+00:00", "Z"),
        "video": {"width": info.width, "height": info.height, "fps": round(info.fps, 3)},
        **({"realtime": True, "frames_skipped": index + 1 - frames} if info.realtime else {}),
        **({"outages": outages} if outages else {}),
        "frames_processed": frames,
        "processing_fps": round(frames / seconds, 2),
        **({"render": render} if render else {}),
        **pipeline.summary(),
    }
    summary_path = output_dir / f"{stem}_summary.json"
    table_path = write_table(output_dir / f"{stem}_summary.csv", table)

    finish = getattr(pipeline, "finish", None)
    extras = {str(label): Path(path) for label, path in (finish(output_dir, stem) or {}).items()} \
        if callable(finish) else {}
    events_path = evidence_dir = None
    if hub.enabled:  # after finish: events emitted while closing the results get in too
        summary["event_log"] = hub.close()
        events_path = hub.path
        extras["event log"] = events_path
        if hub.recorder is not None:
            evidence_dir = hub.recorder.folder
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return RunResult(
        video_path=video_path,
        summary_path=summary_path,
        table_path=table_path,
        summary=summary,
        table=table,
        info=info,
        frames=frames,
        seconds=seconds,
        extras=extras,
        events_path=events_path,
        evidence_dir=evidence_dir,
    )
