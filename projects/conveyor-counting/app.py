"""Gradio demo with two tabs. Count items: upload a fixed-camera video of a conveyor, pick the item
class, place the counting line, get the annotated video, the throughput per time bin, the files
and the belt log. Baggage register: every bag of a carousel seen from the side, on one page.

    python projects/conveyor-counting/app.py
"""

from __future__ import annotations

import filecmp
from functools import lru_cache
from pathlib import Path

import bag_page
import gradio as gr
from bag_pipeline import BagConfig, BagPipeline
from pipeline import ConveyorCountingConfig, ConveyorCountingPipeline
from ultralytics.utils import ROOT, YAML

from core.annotate import draw_line
from core.app import launch, page_frame, preview_frame, result_outputs, run_upload, to_rgb
from core.config import LineConfig, load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", ConveyorCountingConfig)
BAGS = load_config(HERE / "config-bags.yaml", BagConfig)
MODELS = ["yolo26n-seg.pt", "yolo26s-seg.pt", "yolo26m-seg.pt"]
COCO_CLASSES = list(YAML.load(ROOT / "cfg/datasets/coco.yaml")["names"].values())


@lru_cache(maxsize=2)
def get_segmenter(weights: str, classes: tuple[str, ...], confidence: float) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(DEFAULTS.model.model_copy(
        update={"weights": weights, "classes": list(classes), "confidence": confidence}))


def make_line(x1: float, y1: float, x2: float, y2: float) -> LineConfig:
    if (x1, y1) == (x2, y2):
        raise gr.Error("The two ends of the counting line must be different points.")
    return DEFAULTS.line.model_copy(update={"start": (x1, y1), "end": (x2, y2),
                                            "units": "relative"})


def preview(video: str | None, x1: float, y1: float, x2: float, y2: float):
    """First frame of the upload with the counting line drawn on it."""
    if not video:
        return None
    frame = preview_frame(video)
    height, width = frame.shape[:2]
    draw_line(frame, *make_line(x1, y1, x2, y2).to_pixels(width, height), show_direction=False)
    return to_rgb(frame)


def analyse(video: str | None, x1: float, y1: float, x2: float, y2: float,
            classes: list[str], stop_after: float, bin_seconds: float, confidence: float,
            weights: str, max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the example) first.")
    if not classes:
        raise gr.Error("Pick at least one item class.")
    throughput = DEFAULTS.throughput.model_copy(
        update={"stop_after_seconds": float(stop_after), "bin_seconds": float(bin_seconds)})
    config = DEFAULTS.model_copy(update={"line": make_line(x1, y1, x2, y2),
                                         "throughput": throughput})
    if config.page and not filecmp.cmp(video, DEFAULTS.source, shallow=False):
        config = config.model_copy(  # the note is about the sample
            update={"page": config.page.model_copy(update={"note": ""})})
    progress(0, desc="Loading model")
    segmenter = get_segmenter(weights, tuple(sorted(classes)), confidence)
    pipeline = ConveyorCountingPipeline(config, segmenter=segmenter)
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    log = page_frame(result.extras["logbook"], "Belt log") if "logbook" in result.extras else ""
    return *result_outputs(result), log


def write_register(video: str | None, line: float, confidence: float, weights: str,
                   max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the example) first.")
    config = BAGS.model_copy(update={
        "belt": BAGS.belt.model_copy(update={"line": float(line)}),
        "model": BAGS.model.model_copy(update={"weights": weights, "confidence": confidence})})
    if not filecmp.cmp(video, BAGS.source, shallow=False):
        config = config.model_copy(update={"page": bag_page.for_own_video(config.page)})
    progress(0, desc="Loading model")
    result = run_upload(BagPipeline(config), video, max_seconds=max_seconds, progress=progress)
    return *result_outputs(result), page_frame(result.extras["register"], "Baggage register")


def build_register() -> None:
    """The second tab."""
    gr.Markdown(
        "Every bag on a carousel, filmed **from the side** by a camera that stands still, so that "
        "the belt runs from one side of the picture to the other. A bag keeps its place on the "
        "belt, so it stays one bag when somebody walks in front of it. The page below replays the "
        "belt, unrolls it, finds a bag by colour and size, and keeps reports and tag numbers.")
    with gr.Row():
        with gr.Column():
            video = gr.Video(label="Recording of the carousel", sources=["upload"])
            with gr.Row():
                weights = gr.Dropdown(MODELS, value=BAGS.model.weights, label="Model")
                confidence = gr.Slider(0.05, 0.9, value=BAGS.model.confidence, step=0.05,
                                       label="Confidence threshold")
            line = gr.Slider(0.1, 0.9, value=BAGS.belt.line, step=0.05,
                             label="A bag gets its time here (share of the picture's width)")
            max_seconds = gr.Slider(0, 600, value=0, step=10,
                                    label="Process at most (seconds, 0 = whole video)")
            run = gr.Button("Write the register", variant="primary")
        with gr.Column():
            result_video = gr.Video(label="Annotated result", interactive=False)
    page = gr.HTML()
    rows = gr.Dataframe(label="Bags", interactive=False)
    files = gr.File(label="Files (the page is ..._bags.html)", interactive=False)
    gr.Examples(examples=[[str(BAGS.source)]], inputs=[video], label="Sample video")
    run.click(write_register, inputs=[video, line, confidence, weights, max_seconds],
              outputs=[result_video, rows, files, page])


def build_counting() -> None:
    """The first tab."""
    line, flow = DEFAULTS.line, DEFAULTS.throughput
    gr.Markdown(
        "Instance segmentation (YOLO-seg) + ByteTrack + a counting line across the belt. "
        "Each item is counted once when it crosses the line (amber: still to come, "
        "green: counted); the crossings give the line's throughput - items per minute, "
        "gaps between items, and a **LINE STOPPED** flag when nothing has crossed for a "
        "while."
    )
    with gr.Row():
        with gr.Column():
            video = gr.Video(label="Input video (fixed camera)", sources=["upload"])
            classes = gr.Dropdown(COCO_CLASSES, value=list(DEFAULTS.model.classes),
                                  multiselect=True, label="Item class (COCO)",
                                  info="What travels on the belt: suitcase, bottle, cup, "
                                       "bowl, apple, orange, book, backpack ...")
            gr.Markdown("**Counting line** - positions as fractions of the frame")
            with gr.Row():
                x1 = gr.Slider(0, 1, value=line.start[0], step=0.01, label="start x")
                y1 = gr.Slider(0, 1, value=line.start[1], step=0.01, label="start y")
            with gr.Row():
                x2 = gr.Slider(0, 1, value=line.end[0], step=0.01, label="end x")
                y2 = gr.Slider(0, 1, value=line.end[1], step=0.01, label="end y")
            line_preview = gr.Image(label="Line preview (first frame)", interactive=False)
            with gr.Row():
                stop_after = gr.Slider(1, 60, value=flow.stop_after_seconds, step=1,
                                       label="Line stopped after (seconds without an item)")
                bin_seconds = gr.Slider(1, 60, value=flow.bin_seconds, step=1,
                                        label="Time bin (seconds)")
            with gr.Row():
                confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                       step=0.05, label="Confidence threshold")
                weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
            max_seconds = gr.Slider(0, 120, value=30, step=5,
                                    label="Process at most (seconds, 0 = whole video)")
            run = gr.Button("Count items", variant="primary")
        with gr.Column():
            result_video = gr.Video(label="Annotated result", interactive=False)
            counts = gr.Dataframe(label="Items and rate per time bin", interactive=False)
            files = gr.File(label="Files (JSON, CSV, crossings CSV, belt log)",
                            interactive=False)

    gr.Markdown("## The belt log\nThe same page is in the files as `..._logbook.html`: "
                "there it also keeps the answers.")
    log = gr.HTML()

    gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")

    line_inputs = [video, x1, y1, x2, y2]
    for component in line_inputs:
        component.change(preview, inputs=line_inputs, outputs=line_preview,
                         show_progress="hidden")
    run.click(analyse,
              inputs=[*line_inputs, classes, stop_after, bin_seconds, confidence, weights,
                      max_seconds],
              outputs=[result_video, counts, files, log])


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - conveyor counting") as demo:
        gr.Markdown("# Conveyor counting")
        with gr.Tab("Count items"):
            build_counting()
        with gr.Tab("Baggage register"):
            build_register()
    return demo


if __name__ == "__main__":
    launch(build_demo())
