"""Helpers shared by the projects' Gradio apps (``projects/<name>/app.py``).

Each app builds its own ``gr.Blocks`` layout - the controls differ per project - and uses
these functions for the parts that are always the same: previewing a frame of the upload,
running a pipeline with a progress bar, and launching with sensible defaults.
"""

from __future__ import annotations

import html
import json
import shutil
import tempfile
import time
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

from core.config import ModelConfig
from core.offline import OfflinePipeline
from core.paths import ASSETS_DIR
from core.runner import FramePipeline, RunResult, run_pipeline
from core.video import read_frame, video_info


def preview_frame(video: str | Path, index: int = 0) -> np.ndarray:
    """Return frame ``index`` of ``video`` as BGR, ready to be drawn on."""
    return read_frame(video, index)


def to_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR frame to the RGB order ``gr.Image`` expects."""
    return np.ascontiguousarray(frame_bgr[..., ::-1])


def run_upload(
    pipeline: FramePipeline | OfflinePipeline,
    video: str | Path,
    *,
    max_seconds: float | None = None,
    progress: gr.Progress | None = None,
) -> RunResult:
    """Run ``pipeline`` on an uploaded video, writing results to a fresh temp folder.

    ``max_seconds`` (falsy = whole video) caps the processed length so a long upload cannot
    keep a CPU-only demo busy for minutes.
    """
    _report_model_in_use(pipeline)
    _remove_old_runs()
    output_dir = Path(tempfile.mkdtemp(prefix=RUN_PREFIX))

    def report(done: int, total: int | None) -> None:
        if progress is not None and (done % 5 == 0 or done == total):
            progress((done, total), desc="Processing frames")

    if isinstance(pipeline, OfflinePipeline):
        return run_pipeline(pipeline, video, output_dir, max_seconds=max_seconds or None,
                            progress=report)
    max_frames = max(1, round(max_seconds * video_info(video).fps)) if max_seconds else None
    return run_pipeline(pipeline, video, output_dir, max_frames=max_frames, progress=report)


RUN_PREFIX = "visionforge-"
KEEP_RUNS_HOURS = 24


def _remove_old_runs(hours: float = KEEP_RUNS_HOURS) -> None:
    """Delete app run folders older than ``hours`` from the temp folder (best effort): each
    run writes a video there, and nothing else ever removes them."""
    cutoff = time.time() - hours * 3600
    for folder in Path(tempfile.gettempdir()).glob(f"{RUN_PREFIX}*"):
        try:
            if folder.is_dir() and folder.stat().st_mtime < cutoff:
                shutil.rmtree(folder, ignore_errors=True)
        except OSError:
            pass


def _report_model_in_use(pipeline: FramePipeline | OfflinePipeline) -> None:
    """Make the pipeline's ``config.model`` the settings of the model it actually runs.

    Apps build the model from their own controls (weights, confidence, backend) and pass it
    in as ``segmenter=``, while the pipeline's config keeps the file's model settings; the
    summary JSON reports ``config.model``, so without this it would name the wrong model.
    """
    config = getattr(pipeline, "config", None)
    used = getattr(getattr(pipeline, "segmenter", None), "config", None)
    if isinstance(used, ModelConfig) and isinstance(getattr(config, "model", None), ModelConfig):
        pipeline.config = config.model_copy(update={"model": used})


def result_outputs(result: RunResult) -> tuple[str, pd.DataFrame, list[str]]:
    """The standard output triple: annotated video, table, downloadable files.

    The files are the JSON and CSV summaries plus anything the pipeline's ``finish`` hook wrote.
    """
    files = [result.summary_path, result.table_path, *result.extras.values()]
    return str(result.video_path), pd.DataFrame(result.table), [str(path) for path in files]


def page_frame(path: Path, title: str, height: int = 860) -> str:
    """One of the operator pages (event desk, manager, search) as an element for ``gr.HTML``.

    It runs in a sandbox: what is typed or answered there is not kept, unlike in the file."""
    text = html.escape(Path(path).read_text(encoding="utf-8"), quote=True)
    return (f'<iframe title="{html.escape(title, quote=True)}" '
            'sandbox="allow-scripts allow-downloads allow-popups" '
            f'style="width:100%;height:{height}px;border:0" srcdoc="{text}"></iframe>')


def desk_place() -> gr.HTML:
    """Where an app shows the event desk of a run; fill it with :func:`desk_frame`."""
    gr.Markdown("## The event desk\nThe page for working through the alarms of this run. The same "
                "page is in the result files as `..._desk.html`: there it also keeps the answers.")
    return gr.HTML()


def desk_frame(result: RunResult) -> str:
    """The event desk of the run for :func:`desk_place`; empty when its config asks for none."""
    page = result.extras.get("event desk")
    return page_frame(page, "Event desk") if page else ""


def event_gallery(result: RunResult) -> list[tuple[str, str]]:
    """``(snapshot, caption)`` for each event of the run that has a snapshot, for a
    ``gr.Gallery``; empty when the run had no events (``core.events``)."""
    if result.events_path is None or not result.events_path.is_file():
        return []
    items = []
    for line in result.events_path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        snapshot = (record.get("evidence") or {}).get("snapshot")
        if snapshot and (result.events_path.parent / snapshot).is_file():
            items.append((str(result.events_path.parent / snapshot),
                          f"{record['video_s']:.1f} s  {record['type']} ({record['severity']})"
                          f"  {record['message']}"))
    return items


def launch(demo: gr.Blocks, **kwargs) -> None:
    """Launch with the sample assets readable by the server.

    The port comes from Gradio's ``GRADIO_SERVER_PORT`` environment variable (default 7860).
    """
    kwargs.setdefault("allowed_paths", [str(ASSETS_DIR)])
    demo.queue().launch(**kwargs)
