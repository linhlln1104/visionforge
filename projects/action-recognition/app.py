"""Gradio demo: upload a video, get each person's actions as labelled segments, the annotated
video, the top-5 labels of every window and the action page to search and correct them.

    python projects/action-recognition/app.py
"""

from __future__ import annotations

import filecmp
from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from pipeline import ActionRecognitionConfig, ActionRecognitionPipeline

from core.app import launch, page_frame, result_outputs, run_upload
from core.config import load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", ActionRecognitionConfig)
MODES = {"Per person (crop around each tracked person)": "person",
         "Whole frame (one label for the scene)": "frame"}


@lru_cache(maxsize=1)
def get_classifier():
    """Load ResNet-3D once (downloads about 124 MB into weights/qaihub/ on first use)."""
    from classifier import ActionClassifier

    return ActionClassifier()


@lru_cache(maxsize=2)
def get_segmenter(confidence: float) -> Segmenter:
    return build_segmenter(DEFAULTS.model.model_copy(update={"confidence": confidence}))


def analyse(video: str | None, mode_name: str, smoothing: int, confidence: float,
            max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the example) first.")
    mode = MODES[mode_name]
    config = DEFAULTS.model_copy(update={"action": DEFAULTS.action.model_copy(
        update={"mode": mode, "smoothing": int(smoothing)})})
    if config.page and not filecmp.cmp(video, DEFAULTS.source, shallow=False):
        config = config.model_copy(  # the note is about the sample
            update={"page": config.page.model_copy(update={"note": ""})})
    progress(0, desc="Loading models")
    segmenter = get_segmenter(confidence) if mode == "person" else None
    pipeline = ActionRecognitionPipeline(config, segmenter=segmenter,
                                         classifier=get_classifier())
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    result_video, segments, files = result_outputs(result)
    windows = pd.DataFrame(pipeline.window_table())
    page = page_frame(result.extras["action page"], "Action log") if config.page else ""
    return result_video, segments, windows, files, page


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - action recognition") as demo:
        gr.Markdown(
            "# Action recognition\n"
            "ResNet-3D trained on Kinetics-400 (400 actions from YouTube: sports, music, "
            "exercise, household chores ...) names what each tracked person is doing in "
            "1-second clips, every half second; a vote over three clips smooths the labels. "
            "It knows only those 400 labels: there is no *walking* or *standing*. The video "
            "shows each person's top 5 because neighbouring labels (*playing* / *shooting* / "
            "*dunking basketball*) are close. Labels appear about one second late: a clip has "
            "to end, and the next one is needed for the vote. A label whose segment averages "
            f"under {DEFAULTS.action.unsure_below:.0%} reads as unsure (*? long jump 43%*, "
            "muted). At a hard cut in an edited video the tracking restarts, so people in "
            "the new shot get new ids; the cuts are the dashed yellow lines on the timeline."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Input video", sources=["upload"])
                mode = gr.Radio(list(MODES), value=next(iter(MODES)), label="What to classify")
                smoothing = gr.Slider(1, 5, value=DEFAULTS.action.smoothing, step=1,
                                      label="Vote over this many windows (1 = no smoothing)")
                with gr.Row():
                    confidence = gr.Slider(0.1, 0.9, value=DEFAULTS.model.confidence, step=0.05,
                                           label="Person detection confidence")
                    max_seconds = gr.Slider(0, 120, value=40, step=5,
                                            label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Recognise actions", variant="primary")
                gr.Markdown("On a CPU this takes about 2 to 4 seconds per second of video.")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                segments = gr.Dataframe(label="Segments (smoothed labels per person)",
                                        interactive=False)
                windows = gr.Dataframe(label="Every window: top 5 labels", interactive=False)
                files = gr.File(label="Summary files (JSON, segments CSV, windows CSV)",
                                interactive=False)

        page = gr.HTML(label="Action log")
        gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")
        run.click(analyse, inputs=[video, mode, smoothing, confidence, max_seconds],
                  outputs=[result_video, segments, windows, files, page])
    return demo


if __name__ == "__main__":
    launch(build_demo())
