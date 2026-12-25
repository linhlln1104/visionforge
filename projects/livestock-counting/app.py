"""Gradio demo with two tabs. Count animals: upload farm footage, pick the animals, optionally place
a counting line, get the annotated video, the per-class numbers, the files and the count sheet.
Herd check: every animal of a grazing herd, filmed from above by a drone, on one page.

    python projects/livestock-counting/app.py
"""

from __future__ import annotations

import filecmp
from functools import lru_cache
from pathlib import Path

import gradio as gr
import herd_page
from herd_pipeline import HerdConfig, HerdPipeline
from pipeline import LivestockCountingConfig, LivestockCountingPipeline

from core.annotate import draw_line
from core.app import launch, page_frame, preview_frame, result_outputs, run_upload, to_rgb
from core.config import LineConfig, load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", LivestockCountingConfig)
HERD = load_config(HERE / "config-herd.yaml", HerdConfig)
ANIMALS = ["cow", "sheep", "horse"]
MODELS = ["yolo26n-seg.pt", "yolo26s-seg.pt", "yolo26m-seg.pt"]
HERD_MODELS = ["yolo26m-seg.pt", "yolo26l-seg.pt", "yolo26x-seg.pt"]
# Fallback line for a config without one: a vertical line across the middle of the frame.
DEFAULT_LINE = DEFAULTS.line or LineConfig(start=(0.5, 0.95), end=(0.5, 0.05))


@lru_cache(maxsize=2)
def get_segmenter(weights: str, confidence: float, classes: tuple[str, ...],
                  tiled: bool) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(DEFAULTS.model.model_copy(update={
        "weights": weights, "confidence": confidence, "classes": list(classes),
        "backend": "yolo-seg-tiled" if tiled else "yolo-seg",
    }))


def make_line(use_line: bool, x1: float, y1: float, x2: float, y2: float) -> LineConfig | None:
    if not use_line:
        return None
    if (x1, y1) == (x2, y2):
        raise gr.Error("The two ends of the counting line must be different points.")
    return DEFAULT_LINE.model_copy(update={"start": (x1, y1), "end": (x2, y2),
                                           "units": "relative"})


def preview(video: str | None, use_line: bool, x1: float, y1: float, x2: float, y2: float):
    """First frame of the upload, with the counting line drawn on it when enabled."""
    if not video:
        return None
    frame = preview_frame(video)
    line = make_line(use_line, x1, y1, x2, y2)
    if line is not None:
        height, width = frame.shape[:2]
        draw_line(frame, *line.to_pixels(width, height))
    return to_rgb(frame)


def analyse(video: str | None, classes: list[str], use_line: bool, x1: float, y1: float,
            x2: float, y2: float, confidence: float, weights: str, tiled: bool,
            max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    if not classes:
        raise gr.Error("Pick at least one kind of animal to count.")
    line = make_line(use_line, x1, y1, x2, y2)
    page = DEFAULTS.page
    if page is not None:  # its note and way names are about the sample
        own = not filecmp.cmp(video, DEFAULTS.source, shallow=False)
        page = page.elsewhere(video=own, line=line != DEFAULTS.line)
    config = DEFAULTS.model_copy(update={"line": line, "page": page})
    progress(0, desc="Loading model")
    segmenter = get_segmenter(weights, confidence, tuple(sorted(classes)), tiled)
    pipeline = LivestockCountingPipeline(config, segmenter=segmenter)
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    sheet = result.extras.get("count sheet")
    return *result_outputs(result), page_frame(sheet, "Count sheet") if sheet else ""


def check_herd(video: str | None, animal: str, expected: float | None, every_s: float,
               confidence: float, weights: str, max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    page = HERD.page
    if not filecmp.cmp(video, HERD.source, shallow=False):  # the note is about the sample
        page = herd_page.for_own_video(page)
    if page is not None and expected:
        page = page.model_copy(update={"expected": int(expected)})
    config = HERD.model_copy(update={
        "page": page,
        "herd": HERD.herd.model_copy(update={"every_s": every_s, "start_score": confidence}),
        "model": HERD.model.model_copy(update={"weights": weights, "classes": [animal]})})
    progress(0, desc="Loading model")
    result = run_upload(HerdPipeline(config), video, max_seconds=max_seconds, progress=progress)
    return *result_outputs(result), page_frame(result.extras["herd page"], "Herd check")


def build_herd_check() -> None:
    """The second tab."""
    gr.Markdown(
        "A herd on a pasture, filmed **straight from above** by a drone that hovers. Every animal "
        "gets a number, a picture, its coat and its place on the field, whatever the drone "
        "drifts. The page below says who stands apart, compares the herd with the herd book, and "
        "keeps the rounds.")
    with gr.Row():
        with gr.Column():
            video = gr.Video(label="Recording from above", sources=["upload"])
            with gr.Row():
                animal = gr.Dropdown(ANIMALS, value=HERD.model.classes[0], label="Animal")
                expected = gr.Number(value=None, precision=0, minimum=0,
                                     label="How many there should be (may stay empty)")
            with gr.Row():
                weights = gr.Dropdown(HERD_MODELS, value=HERD.model.weights, label="Model")
                confidence = gr.Slider(0.15, 0.9, value=HERD.herd.start_score, step=0.05,
                                       label="A find this sure is a new animal")
            every_s = gr.Slider(0.25, 2, value=HERD.herd.every_s, step=0.25,
                                label="Search the picture every ... seconds")
            max_seconds = gr.Slider(0, 600, value=0, step=10,
                                    label="Process at most (seconds, 0 = whole video)")
            run = gr.Button("Check the herd", variant="primary")
        with gr.Column():
            result_video = gr.Video(label="Annotated result", interactive=False)
    page = gr.HTML()
    rows = gr.Dataframe(label="Animals", interactive=False)
    files = gr.File(label="Files (the page is ..._herd.html)", interactive=False)
    gr.Examples(examples=[[str(HERD.source)]], inputs=[video], label="Sample video")
    run.click(check_herd,
              inputs=[video, animal, expected, every_s, confidence, weights, max_seconds],
              outputs=[result_video, rows, files, page])


def build_counting() -> None:
    """The first tab."""
    line = DEFAULT_LINE
    gr.Markdown(
        "Instance segmentation (YOLO-seg) + ByteTrack. Reports the live number of animals "
        "in view (median-smoothed), the peak, and the number of distinct track ids - an "
        "**estimate** that tracker id switches inflate. For animals filing through a gate "
        "or along a path, enable the **counting line**: each animal is counted once when "
        "it crosses, and the arrow on the line points in the **in** direction."
    )
    with gr.Row():
        with gr.Column():
            video = gr.Video(label="Input video", sources=["upload"])
            classes = gr.CheckboxGroup(ANIMALS, value=list(DEFAULTS.model.classes),
                                       label="Animals to count")
            use_line = gr.Checkbox(value=DEFAULTS.line is not None,
                                   label="Count crossings of a line (gate / path footage)")
            gr.Markdown("**Counting line** - positions as fractions of the frame")
            with gr.Row():
                x1 = gr.Slider(0, 1, value=line.start[0], step=0.01, label="start x")
                y1 = gr.Slider(0, 1, value=line.start[1], step=0.01, label="start y")
            with gr.Row():
                x2 = gr.Slider(0, 1, value=line.end[0], step=0.01, label="end x")
                y2 = gr.Slider(0, 1, value=line.end[1], step=0.01, label="end y")
            line_preview = gr.Image(label="Preview (first frame)", interactive=False)
            with gr.Row():
                confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                       step=0.05, label="Confidence threshold")
                weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
            tiled = gr.Checkbox(value=False, label="Tiled inference for small / distant "
                                                   "animals (about 10x slower)")
            max_seconds = gr.Slider(0, 120, value=30, step=5,
                                    label="Process at most (seconds, 0 = whole video)")
            run = gr.Button("Count animals", variant="primary")
        with gr.Column():
            result_video = gr.Video(label="Annotated result", interactive=False)
            counts = gr.Dataframe(label="Counts by class", interactive=False)
            files = gr.File(label="Files (JSON, CSV, count sheet)", interactive=False)

    gr.Markdown("## The count sheet\nEvery animal that was counted, to be checked. The same "
                "page is in the files as `..._sheet.html`: there it also keeps the "
                "corrections.")
    sheet = gr.HTML()

    gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")

    line_inputs = [video, use_line, x1, y1, x2, y2]
    for component in line_inputs:
        component.change(preview, inputs=line_inputs, outputs=line_preview,
                         show_progress="hidden")
    run.click(analyse,
              inputs=[video, classes, *line_inputs[1:], confidence, weights, tiled,
                      max_seconds],
              outputs=[result_video, counts, files, sheet])


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - livestock counting") as demo:
        gr.Markdown("# Livestock counting")
        with gr.Tab("Count animals"):
            build_counting()
        with gr.Tab("Herd check"):
            build_herd_check()
    return demo


if __name__ == "__main__":
    launch(build_demo())
