"""Gradio demo: run the parking-occupancy pipeline on one of the two samples (or an upload), with
the slot polygons editable as YAML/JSON and previewed on the first frame. A second tab reads a whole
day of pictures and shows the parking manager page.

    python projects/parking-occupancy/app.py
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from pipeline import (
    ParkingOccupancyConfig,
    ParkingOccupancyPipeline,
    parse_slots,
    slots_to_yaml,
)
from preview_slots import render_preview

from core.app import launch, page_frame, preview_frame, result_outputs, run_upload, to_rgb
from core.config import load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
SIDE, ABOVE = "Security camera", "Drone, straight down"
VIEWS = {SIDE: load_config(HERE / "config.yaml", ParkingOccupancyConfig),
         ABOVE: load_config(HERE / "config-aerial.yaml", ParkingOccupancyConfig)}
"""Each camera view with its settings: model, thresholds, follow the camera or not."""
MODELS = {SIDE: ["yolo26n-seg.pt", "yolo26s-seg.pt", "yolo26m-seg.pt"],
          ABOVE: ["yolo26n-obb.pt", "yolo26s-obb.pt", "yolo26m-obb.pt"]}
SLOTS = {view: slots_to_yaml(config.slots) for view, config in VIEWS.items()}
DEFAULTS = VIEWS[SIDE]
DAY = load_config(HERE / "config-day.yaml", ParkingOccupancyConfig)


@lru_cache(maxsize=2)
def get_segmenter(view: str, weights: str, confidence: float) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(
        VIEWS[view].model.model_copy(update={"weights": weights, "confidence": confidence})
    )


def choose_view(view: str):
    """Load the sample of a view with its slots and settings."""
    config = VIEWS[view]
    return (str(config.source), SLOTS[view], config.model.confidence,
            gr.Dropdown(choices=MODELS[view], value=config.model.weights),
            config.occupancy.occupy_seconds, config.occupancy.release_seconds)


def read_slots(text: str):
    try:
        return parse_slots(text)
    except Exception as error:  # YAML syntax or schema errors, shown to the user as-is
        raise gr.Error(f"Could not read the slots: {error}") from None


def preview(video: str | None, slots_text: str, grid: bool):
    """First frame of the video with the slots drawn on it, plus a status line."""
    if not video:
        return None, "Upload a video (or use the sample) to preview the slots."
    frame = preview_frame(video)
    try:
        slots = parse_slots(slots_text)
    except Exception as error:
        return to_rgb(render_preview(frame, [], grid=grid)), f"**Slots not valid:** {error}"
    return to_rgb(render_preview(frame, slots, grid=grid)), f"{len(slots)} slots."


def analyse(view: str, video: str | None, slots_text: str, confidence: float, weights: str,
            occupy: float, release: float, max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or use the sample) first.")
    settings = VIEWS[view]
    occupancy = settings.occupancy.model_copy(
        update={"occupy_seconds": occupy, "release_seconds": release}
    )
    config = settings.model_copy(update={"slots": read_slots(slots_text), "occupancy": occupancy})
    progress(0, desc="Loading model")
    pipeline = ParkingOccupancyPipeline(config, segmenter=get_segmenter(view, weights, confidence))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    video_path, table, files = result_outputs(result)
    timeline = pd.DataFrame(result.summary["free_timeline"])
    return video_path, table, timeline, files


def read_day(progress=gr.Progress()):
    """Run the sample day; the result is the operator's page, in a frame."""
    progress(0, desc="Loading model")
    pipeline = ParkingOccupancyPipeline(DAY)
    result = run_upload(pipeline, str(DAY.source), max_seconds=0, progress=progress)
    frame = page_frame(result.extras["manager"], "Parking manager")
    video_path, _, files = result_outputs(result)
    return frame, pd.read_csv(result.extras["stays"], keep_default_na=False), files, video_path


def live_tab(demo: gr.Blocks) -> None:
    gr.Markdown(
        "# Parking occupancy\n"
        "Vehicle detection (YOLO26) + one polygon per parking slot. A slot is "
        "**occupied** (red) when a vehicle standing in it covers enough of its outline "
        "for long enough, otherwise **free** (green). Pick the view that is closest to your "
        "camera: seen from above, another model is used and the slots follow the drone as it "
        "drifts. The slot layout belongs to the camera: each sample comes with its slots; for "
        "another video, edit them below (fractions of the first frame, 0-1) and check the "
        "preview before running."
    )
    with gr.Row():
        with gr.Column():
            view = gr.Radio(list(VIEWS), value=SIDE, label="Camera view (loads its sample)")
            video = gr.Video(value=str(DEFAULTS.source), label="Input video",
                             sources=["upload"])
            slots = gr.Code(value=SLOTS[SIDE], language="yaml", lines=12, max_lines=24,
                            label="Slots (YAML or JSON): name + corner points, 0-1")
            with gr.Row():
                grid = gr.Checkbox(value=False, label="Show a 0.05 coordinate grid")
                reset = gr.Button("Reset to this sample's slots", size="sm")
            slot_preview = gr.Image(label="Slots on the first frame", interactive=False)
            status = gr.Markdown()
            with gr.Row():
                confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                       step=0.05, label="Confidence threshold")
                weights = gr.Dropdown(MODELS[SIDE], value=DEFAULTS.model.weights, label="Model")
            with gr.Row():
                occupy = gr.Slider(0, 10, value=DEFAULTS.occupancy.occupy_seconds,
                                   step=0.5, label="Seconds before free -> occupied")
                release = gr.Slider(0, 10, value=DEFAULTS.occupancy.release_seconds,
                                    step=0.5, label="Seconds before occupied -> free")
            max_seconds = gr.Slider(0, 120, value=30, step=5,
                                    label="Process at most (seconds, 0 = whole video)")
            run = gr.Button("Check occupancy", variant="primary")
        with gr.Column():
            result_video = gr.Video(label="Annotated result", interactive=False)
            table = gr.Dataframe(label="Per slot (share of time occupied, changes)",
                                 interactive=False)
            timeline = gr.LinePlot(x="time_s", y="free", title="Free slots over time",
                                   x_title="seconds", y_title="free slots", height=220)
            files = gr.File(label="Summary files (JSON, CSV)", interactive=False)

    preview_inputs = [video, slots, grid]
    for component in preview_inputs:
        component.change(preview, inputs=preview_inputs, outputs=[slot_preview, status],
                         show_progress="hidden")
    demo.load(preview, inputs=preview_inputs, outputs=[slot_preview, status])
    view.change(choose_view, inputs=view,
                outputs=[video, slots, confidence, weights, occupy, release])
    reset.click(SLOTS.get, inputs=view, outputs=slots)
    run.click(analyse,
              inputs=[view, video, slots, confidence, weights, occupy, release, max_seconds],
              outputs=[result_video, table, timeline, files])


def day_tab() -> None:
    gr.Markdown(
        "# Parking manager\n"
        "For a camera that takes a picture every few minutes. Every vehicle gets a record (bay, "
        "arrived, left, how long, photo, colour), and the page below shows them: click a bay, "
        "search the vehicles, look at the whole day. The sample is one real day, 149 pictures. "
        "What you type or answer in the page is kept when you open the downloaded "
        "`..._manager.html` in a browser, not here."
    )
    run = gr.Button("Read the day", variant="primary")
    page = gr.HTML()
    with gr.Accordion("The records as a table, and the files", open=False):
        table = gr.Dataframe(interactive=False)
        files = gr.File(label="Page, tables, summary", interactive=False)
        video = gr.Video(label="Every picture with the bays marked", interactive=False)
    run.click(read_day, outputs=[page, table, files, video])


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - parking occupancy") as demo:
        with gr.Tab("Free or occupied"):
            live_tab(demo)
        with gr.Tab("Who stood where"):
            day_tab()
    return demo


if __name__ == "__main__":
    launch(build_demo())
