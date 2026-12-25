"""Gradio demo: upload a fixed-camera video of people walking, place the counting line, get the
annotated video, the footfall heatmap and the entries/exits per time bin. A second tab turns a
long recording into the floor report: where people pass and stay, at any time of the day.

    python projects/footfall-heatmap/app.py
"""

from __future__ import annotations

import filecmp
from functools import lru_cache
from pathlib import Path

import gradio as gr
import yaml
from floor_page import FloorConfig
from pipeline import FootfallConfig, FootfallPipeline
from pydantic import ValidationError

from core.annotate import draw_line
from core.app import launch, page_frame, preview_frame, result_outputs, run_upload, to_rgb
from core.config import LineConfig, load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", FootfallConfig)
HOUR = load_config(HERE / "config-hour.yaml", FootfallConfig)
FLOOR_VIEW = yaml.safe_dump(
    {**{key: [area.model_dump(mode="json", exclude={"units"}) for area in areas]
        for key, areas in (("areas", HOUR.floor.areas), ("unmeasured", HOUR.floor.unmeasured))},
     "clock": [point.model_dump() for point in HOUR.floor.clock],
     "title": HOUR.floor.page.title}, sort_keys=False, default_flow_style=None, width=88)
MODELS = ["yolo26n-seg.pt", "yolo26s-seg.pt", "yolo26m-seg.pt"]


@lru_cache(maxsize=2)
def get_segmenter(weights: str, confidence: float) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(
        DEFAULTS.model.model_copy(update={"weights": weights, "confidence": confidence})
    )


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
    draw_line(frame, *make_line(x1, y1, x2, y2).to_pixels(width, height))
    return to_rgb(frame)


def analyse(video: str | None, x1: float, y1: float, x2: float, y2: float, bin_seconds: float,
            confidence: float, weights: str, max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the example) first.")
    config = DEFAULTS.model_copy(update={"line": make_line(x1, y1, x2, y2),
                                         "bin_seconds": float(bin_seconds)})
    progress(0, desc="Loading model")
    pipeline = FootfallPipeline(config, segmenter=get_segmenter(weights, confidence))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    # The heatmap image is this project's extra output, written by pipeline.finish().
    video_path, table, files = result_outputs(result)
    return video_path, str(result.extras["heatmap"]), table, files


def read_floor(text: str, video: str) -> FloorConfig:
    """Parse the second tab's camera view, turning any mistake into a message for the user."""
    try:
        view = yaml.safe_load(text or "") or {}
        if not isinstance(view, dict) or set(view) - {"areas", "unmeasured", "clock", "title"}:
            raise ValueError("expected areas, unmeasured, clock and title")
        base = HOUR.floor
        same = filecmp.cmp(video, HOUR.source, shallow=False)
        return FloorConfig.model_validate({
            **base.model_dump(), "areas": view.get("areas") or [],
            "unmeasured": view.get("unmeasured") or [], "clock": view.get("clock") or [{}],
            "page": {**base.page.model_dump(), "title": str(view.get("title") or ""),
                     "note": base.page.note if same else ""}})  # the note is about the sample
    except (ValueError, ValidationError, yaml.YAMLError) as error:
        raise gr.Error(f"Camera view: {error}") from None


def report(video: str | None, view_text: str, weights: str, max_seconds: float,
           progress=gr.Progress()):
    """The floor report of a long recording, in a frame."""
    if not video:
        raise gr.Error("Upload a video (or click the example) first.")
    config = HOUR.model_copy(update={"floor": read_floor(view_text, video)})
    progress(0, desc="Loading model")
    pipeline = FootfallPipeline(config, segmenter=get_segmenter(weights, HOUR.model.confidence))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    video_path, table, files = result_outputs(result)
    return page_frame(result.extras["floor"], "Floor report"), table, files, video_path


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - footfall heatmap") as demo:
        with gr.Tab("Count a line"):
            line_tab()
        with gr.Tab("Report a long recording"):
            floor_tab()
    return demo


def floor_tab() -> None:
    gr.Markdown(
        "# Floor report\n"
        "Where people pass and where they stay, for any stretch of a long recording: pick the "
        "time on the page below, compare two periods, draw your own areas on the picture. The "
        "sample is an hour long: with a GPU it takes several minutes, so start with a part of "
        "it. Areas you draw are kept when you open the downloaded `..._floor.html` in a "
        "browser, not here."
    )
    with gr.Row():
        with gr.Column():
            video = gr.Video(value=str(HOUR.source), label="Input video (fixed camera)",
                             sources=["upload"])
            weights = gr.Dropdown(MODELS, value=HOUR.model.weights, label="Model")
            max_seconds = gr.Slider(0, 3600, value=600, step=60,
                                    label="Process at most (seconds, 0 = whole video)")
        view_text = gr.Code(
            value=FLOOR_VIEW, language="yaml", lines=12, max_lines=20,
            label="Camera view - areas as fractions of the frame, places the model cannot "
                  "measure, time of day, title")
    run = gr.Button("Write the report", variant="primary")
    page = gr.HTML()
    table = gr.Dataframe(label="Person-minutes per area and time bin", interactive=False)
    with gr.Row():
        files = gr.File(label="Result files (the page, CSV, JSON, PNG)", interactive=False)
        result_video = gr.Video(label="Annotated result", interactive=False)
    run.click(report, inputs=[video, view_text, weights, max_seconds],
              outputs=[page, table, files, result_video], api_name="report")


def line_tab() -> None:
    line = DEFAULTS.line
    gr.Markdown(
        "# Footfall heatmap\n"
        "Instance segmentation (YOLO-seg) + ByteTrack. People are counted once when their "
        "feet cross the line (the arrow points in the **in** direction), entries and exits "
        "are binned over time, and every tracked person's feet build up a heatmap of where "
        "people walk and stand."
    )
    with gr.Row():
        with gr.Column():
            video = gr.Video(label="Input video (fixed camera)", sources=["upload"])
            gr.Markdown("**Counting line** - positions as fractions of the frame")
            with gr.Row():
                x1 = gr.Slider(0, 1, value=line.start[0], step=0.01, label="start x")
                y1 = gr.Slider(0, 1, value=line.start[1], step=0.01, label="start y")
            with gr.Row():
                x2 = gr.Slider(0, 1, value=line.end[0], step=0.01, label="end x")
                y2 = gr.Slider(0, 1, value=line.end[1], step=0.01, label="end y")
            line_preview = gr.Image(label="Line preview (first frame)", interactive=False)
            with gr.Row():
                confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                       step=0.05, label="Confidence threshold")
                weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
            with gr.Row():
                bin_seconds = gr.Slider(1, 60, value=DEFAULTS.bin_seconds, step=1,
                                        label="Time bin (seconds)")
                max_seconds = gr.Slider(0, 120, value=30, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
            run = gr.Button("Analyse footfall", variant="primary")
        with gr.Column():
            result_video = gr.Video(label="Annotated result", interactive=False)
            heatmap = gr.Image(label="Footfall heatmap", type="filepath", format="png",
                               interactive=False, buttons=["download", "fullscreen"])
            counts = gr.Dataframe(label="Entries / exits per time bin", interactive=False)
            files = gr.File(label="Summary files (JSON, CSV, PNG)", interactive=False)

    gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")

    line_inputs = [video, x1, y1, x2, y2]
    for component in line_inputs:
        component.change(preview, inputs=line_inputs, outputs=line_preview,
                         show_progress="hidden")
    run.click(analyse,
              inputs=[*line_inputs, bin_seconds, confidence, weights, max_seconds],
              outputs=[result_video, heatmap, counts, files])


if __name__ == "__main__":
    launch(build_demo())
