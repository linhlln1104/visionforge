"""Gradio demo: traffic-rule checks on a video from a fixed street camera - red light (the
signal state read from the pixels of the heads), wrong way and no stopping - with the
annotated video, the violations, the evidence snapshots and the files.

    python projects/traffic-violations/app.py

The heads, lines, lanes and zones of ``config.yaml`` belong to the sample's camera; for
another camera redraw them with ``python -m core.draw --project traffic-violations`` and run
``run.py --config`` with the new file.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from logic import parse_hours
from pipeline import TrafficViolationsConfig, TrafficViolationsPipeline

from core.app import (
    desk_frame,
    desk_place,
    event_gallery,
    launch,
    result_outputs,
    run_upload,
)
from core.config import load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", TrafficViolationsConfig)
SAMPLE = str(DEFAULTS.source)
MODELS = ["yolo26n-seg.pt", "yolo26s-seg.pt"]
VIOLATION_COLUMNS = ["time_s", "kind", "rule", "test_rule", "track_id", "class", "detail"]


@lru_cache(maxsize=2)
def get_segmenter(weights: str) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(DEFAULTS.model.model_copy(update={"weights": weights}))


def configure(test_rules: bool, grace_s: float, wrong_way_s: float, stop_s: float,
              hours: str, whole_frame: bool) -> TrafficViolationsConfig:
    """The defaults of config.yaml with the app's controls applied."""
    spans = [part.strip() for part in hours.split(",") if part.strip()] or ["00:00-24:00"]
    try:
        for span in spans:
            parse_hours(span)
    except ValueError as error:
        raise gr.Error(str(error)) from error
    config = DEFAULTS if test_rules else DEFAULTS.without_test_rules()
    return config.model_copy(update={
        "red_light": [r.model_copy(update={"grace_s": grace_s}) for r in config.red_light],
        "wrong_way": [r.model_copy(update={"min_seconds": wrong_way_s})
                      for r in config.wrong_way],
        "no_stopping": [r.model_copy(update={"stop_seconds": stop_s, "hours": spans})
                        for r in config.no_stopping],
        "detect_region": None if whole_frame else config.detect_region,
    })


def analyse(video: str | None, test_rules: bool, grace_s: float, wrong_way_s: float,
            stop_s: float, hours: str, whole_frame: bool, weights: str, max_seconds: float,
            progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    config = configure(test_rules, grace_s, wrong_way_s, stop_s, hours, whole_frame)
    progress(0, desc="Loading model")
    pipeline = TrafficViolationsPipeline(config, segmenter=get_segmenter(weights))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    violations = pd.read_csv(result.extras["violations"])
    heads = pd.DataFrame([
        {"head": name, "width_px": head["width_px"], "controls": head["controls"],
         "changes": ", ".join(f"{c['state']} at {c['time_s']:.2f} s" for c in head["changes"])}
        for name, head in result.summary["heads"].items()])
    return (*result_outputs(result), violations.reindex(columns=VIOLATION_COLUMNS), heads,
            event_gallery(result), desk_frame(result))


def build_demo() -> gr.Blocks:
    stop = DEFAULTS.no_stopping[0] if DEFAULTS.no_stopping else None
    with gr.Blocks(title="visionforge - traffic violations") as demo:
        gr.Markdown(
            "# Traffic violations\n"
            "Vehicles are detected (YOLO26-seg) and tracked (ByteTrack) on the road; the "
            "state of each **signal head** is read from the pixels of a box drawn around it "
            "(which third of the head is lit). Three rules, each violation an event with a "
            "snapshot: **red light** (a stop line crossed while its head is red), **wrong "
            "way** (against a lane's direction for a second), **no stopping** (a vehicle "
            "standing in a zone, within its hours).\n\n"
            "**The sample has no real violation.** Its red-light events come from a *test "
            "rule*: a line on traffic that drives on its own green, tied to a head that is red "
            "for that time but controls other traffic. Untick *Include the test rule* to see "
            "the real rules only. The shapes are drawn for the sample camera."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(value=SAMPLE, label="Input video (fixed street camera)",
                                 sources=["upload"])
                with gr.Row():
                    test_rules = gr.Checkbox(value=True,
                                             label="Include the test rule (sample only)")
                    whole_frame = gr.Checkbox(value=False,
                                              label="Detect in the whole picture, not only "
                                                    "the road band")
                with gr.Row():
                    grace = gr.Slider(0, 3, value=DEFAULTS.red_light[0].grace_s
                                      if DEFAULTS.red_light else 0.5, step=0.1,
                                      label="Red light: grace after red starts (s)")
                    wrong_way = gr.Slider(0.3, 5, value=DEFAULTS.wrong_way[0].min_seconds
                                          if DEFAULTS.wrong_way else 1.0, step=0.1,
                                          label="Wrong way after (s against the lane)")
                with gr.Row():
                    stop_s = gr.Slider(1, 120, value=stop.stop_seconds if stop else 5, step=1,
                                       label="No stopping: stopped for (s)")
                    hours = gr.Textbox(value=", ".join(stop.hours) if stop else "00:00-24:00",
                                       label="No stopping: hours (local, e.g. 07:00-09:30, "
                                             "16:00-19:00)")
                with gr.Row():
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights,
                                          label="Vehicle model")
                    max_seconds = gr.Slider(0, 120, value=40, step=5,
                                            label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Check the rules", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                table = gr.Dataframe(label="Rules", interactive=False)
                violations = gr.Dataframe(label="Violations", interactive=False)
                heads = gr.Dataframe(label="Signal heads", interactive=False)
                gallery = gr.Gallery(label="Evidence snapshots (vehicle boxed, heads enlarged "
                                           "beside them)", columns=2, height="auto")
                files = gr.File(label="Files (JSON, CSV, events log)", interactive=False)

        desk = desk_place()

        gr.Examples(examples=[[SAMPLE]], inputs=[video],
                    label="Sample: MD-355 and MD-124, Gaithersburg MD (CC BY 4.0)")
        run.click(analyse,
                  inputs=[video, test_rules, grace, wrong_way, stop_s, hours, whole_frame,
                          weights, max_seconds],
                  outputs=[result_video, table, files, violations, heads, gallery, desk],
                  api_name="analyse")
    return demo


if __name__ == "__main__":
    launch(build_demo())
