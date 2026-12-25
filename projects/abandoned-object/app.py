"""Gradio demo: a left-luggage alarm on a video from a fixed camera - the annotated video, the
objects with their owner and states, the event log and a snapshot per alarm.

    python projects/abandoned-object/app.py

The floor area of ``config.yaml`` belongs to the sample's camera; for another camera, turn
"Only the floor area" off (or redraw it with ``python -m core.draw --project abandoned-object``).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from pipeline import EVENT_COLUMNS, AbandonedObjectConfig, AbandonedObjectPipeline

from core.app import desk_frame, desk_place, launch, result_outputs, run_upload
from core.config import load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", AbandonedObjectConfig)
SAMPLE = str(DEFAULTS.source)
SECOND = str(Path(SAMPLE).with_name("pickedup.mp4"))
MODELS = ["yolo26n-seg.pt", "yolo26s-seg.pt"]


@lru_cache(maxsize=2)
def get_segmenter(weights: str) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(DEFAULTS.model.model_copy(update={"weights": weights}))


def analyse(video: str | None, unattended: float, abandoned: float, radius: float,
            use_floor: bool, weights: str, max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click a sample) first.")
    if abandoned < unattended:
        raise gr.Error("'Abandoned after' must be at least 'Unattended after'.")
    rules = DEFAULTS.rules.model_copy(update={
        "unattended_seconds": unattended, "abandoned_seconds": abandoned, "radius": radius})
    config = DEFAULTS.model_copy(update={"rules": rules,
                                         "floor": DEFAULTS.floor if use_floor else None})
    progress(0, desc="Loading model")
    pipeline = AbandonedObjectPipeline(config, segmenter=get_segmenter(weights))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    events = pd.DataFrame(result.summary["events"], columns=EVENT_COLUMNS)
    alarms = [str(path) for label, path in result.extras.items() if label.startswith("alarm")]
    return (*result_outputs(result), events, alarms, desk_frame(result))


def build_demo() -> gr.Blocks:
    rules = DEFAULTS.rules
    with gr.Blocks(title="visionforge - abandoned object") as demo:
        gr.Markdown(
            "# Abandoned object\n"
            "A long-term and a short-term background model find what newly comes to rest on "
            "the floor; people (YOLO26-seg + ByteTrack) are masked out of it. Each object gets "
            "an **owner** - the person nearest it just before it came to rest - and becomes "
            "**unattended**, then **abandoned** (an alarm, with a snapshot), when nobody is "
            "near it for long enough; it is **picked up** when it disappears with someone at "
            "it. Objects that were there from the start, with no owner, are ignored. The "
            "sample timings are short because the acted clips are; a station would use 30-60 s."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(value=SAMPLE, label="Input video (fixed camera)",
                                 sources=["upload"])
                with gr.Row():
                    unattended = gr.Slider(0, 60, value=rules.unattended_seconds, step=0.5,
                                           label="Unattended after (s with nobody near)")
                    abandoned = gr.Slider(0, 120, value=rules.abandoned_seconds, step=0.5,
                                          label="Abandoned after (s with nobody near)")
                with gr.Row():
                    radius = gr.Slider(0.04, 0.5, value=rules.radius, step=0.01,
                                       label="'Near' = within this share of the frame width")
                    use_floor = gr.Checkbox(value=True,
                                            label="Only the floor area of config.yaml "
                                                  "(drawn for the sample camera)")
                with gr.Row():
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights,
                                          label="Person model")
                    max_seconds = gr.Slider(0, 120, value=60, step=5,
                                            label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Watch for left luggage", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                table = gr.Dataframe(label="Objects with an owner (times in s)",
                                     interactive=False)
                events = gr.Dataframe(label="Events", interactive=False)
                alarms = gr.Gallery(label="Alarm snapshots: put down (left) and alarm (right)",
                                    columns=1, height="auto")
                files = gr.File(label="Summary files (JSON, CSV, PNG)", interactive=False)

        desk = desk_place()

        gr.Examples(examples=[[SAMPLE], [SECOND]], inputs=[video],
                    label="Samples: a bag left for 13 s; a bag its owner stays 10 s away from")
        run.click(analyse,
                  inputs=[video, unattended, abandoned, radius, use_floor, weights, max_seconds],
                  outputs=[result_video, table, files, events, alarms, desk], api_name="analyse")
    return demo


if __name__ == "__main__":
    launch(build_demo())
