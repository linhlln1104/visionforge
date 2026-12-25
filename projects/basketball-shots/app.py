"""Gradio demo: upload basketball footage, mark the rim, get the shots made and missed.

    python projects/basketball-shots/app.py
"""

from __future__ import annotations

import filecmp
from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
import practice_page
from logbook_page import for_own_video
from pipeline import BasketballShotsConfig, BasketballShotsPipeline, RimConfig

from core.app import launch, page_frame, result_outputs, run_upload
from core.config import load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", BasketballShotsConfig)
WORKOUT = load_config(HERE / "config-workout.yaml", BasketballShotsConfig)
MODELS = [
    ("yoloe-26s-seg-pf.pt - prompt-free, small (default)", "yoloe-26s-seg-pf.pt"),
    ("yoloe-26n-seg-pf.pt - prompt-free, nano (faster, loses the ball in the net more)",
     "yoloe-26n-seg-pf.pt"),
]
SIZES = [1280, 960, 640]
SHOT_COLUMNS = ["shot", "scene", "time_s", "result", "reason", "shooter"]


@lru_cache(maxsize=2)
def get_segmenter(weights: str, imgsz: int) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(DEFAULTS.model.model_copy(update={"weights": weights,
                                                             "imgsz": imgsz}))


def parse_rim(text: str) -> list[RimConfig]:
    """``"x1 y1 x2 y2"`` (fractions of the frame, commas allowed) -> one rim from the start."""
    try:
        values = [float(v) for v in text.replace(",", " ").split()]
    except ValueError:
        values = []
    if len(values) != 4:
        raise ValueError("Give the rim as four numbers: x1 y1 x2 y2, fractions of the frame "
                         "(left side of the rim, then right side, at the height of its centre).")
    return [RimConfig(start=values[:2], end=values[2:], at_s=0.0)]


def analyse(video: str | None, use_sample_rims: bool, rim: str, weights: str, imgsz: int,
            confidence: float, max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    try:
        rims = DEFAULTS.rims if use_sample_rims else parse_rim(rim)
    except ValueError as error:
        raise gr.Error(str(error)) from None
    progress(0, desc="Loading model")
    segmenter = get_segmenter(weights, int(imgsz))
    sample = Path(video).name == DEFAULTS.source.name
    config = DEFAULTS.model_copy(update={
        "rims": rims,
        "page": DEFAULTS.page if sample else for_own_video(DEFAULTS.page),
        "ball": DEFAULTS.ball.model_copy(update={"confidence": confidence}),
    })
    pipeline = BasketballShotsPipeline(config, segmenter=segmenter)
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    annotated, table, files = result_outputs(result)
    shots = pd.DataFrame(result.summary["shots"], columns=SHOT_COLUMNS)
    shots["shooter"] = [f"#{s}" if s is not None else "-"
                        for s in (row["shooter"] for row in result.summary["shots"])]
    page = page_frame(result.extras["logbook"], "Shot log") if "logbook" in result.extras else ""
    return annotated, table, shots, str(result.extras["chart"]), files, page


def analyse_practice(video: str | None, rim: str, rest: float, goal: float,
                     progress=gr.Progress()):
    """A whole session at one basket (the second tab)."""
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    sample = filecmp.cmp(video, WORKOUT.source, shallow=False)
    config = WORKOUT
    if not sample:  # the rim and the floor of the config are those of the sample's camera
        try:
            config = WORKOUT.model_copy(update={
                "rims": parse_rim(rim), "court": None,
                "practice": practice_page.for_own_video(WORKOUT.practice)})
        except ValueError as error:
            raise gr.Error(str(error)) from None
    config = config.model_copy(update={"practice": config.practice.model_copy(update={
        "rest_s": rest, "goal": int(goal)})})
    progress(0, desc="Loading model")
    pipeline = BasketballShotsPipeline(
        config, segmenter=get_segmenter(config.model.weights, config.model.imgsz))
    result = run_upload(pipeline, video, max_seconds=0, progress=progress)
    _, _, files = result_outputs(result)
    return (pd.DataFrame(pipeline.shot_rows()), files,
            page_frame(result.extras["practice"], "Shooting practice"))


def build_practice() -> None:
    gr.Markdown(
        "A whole session at one basket, filmed by a camera that **stands still**. The net decides "
        "whether a shot went in: it moves when the ball goes through it. The page below shows the "
        "shots on the video, the sets, the percentage as the session goes on and a table, and "
        "keeps your corrections. Where on the court a shot was taken from needs points on the "
        "floor (`court:` in `config-workout.yaml`); here only the sample has them.")
    with gr.Row():
        with gr.Column():
            video = gr.Video(label="Recording of the practice", sources=["upload"])
            rim = gr.Textbox(value="0.47 0.30 0.53 0.30", label="Rim: x1 y1 x2 y2",
                             info="Fractions of the frame, for your own video. The sample has "
                                  "its own.")
        with gr.Column():
            rest = gr.Slider(5, 120, value=WORKOUT.practice.rest_s, step=1,
                             label="A pause longer than this starts a new set (seconds)")
            goal = gr.Slider(0, 200, value=WORKOUT.practice.goal, step=5, label="Goal (makes)")
            run = gr.Button("Go through the practice", variant="primary")
    page = gr.HTML()
    rows = gr.Dataframe(label="Shots", interactive=False)
    files = gr.File(label="Files (the page is ..._practice.html)", interactive=False)
    gr.Examples(examples=[[str(WORKOUT.source)]], inputs=[video],
                label="Sample (nine minutes of video: about a quarter of an hour on a GPU, "
                      "well over an hour on a CPU)")
    run.click(analyse_practice, inputs=[video, rim, rest, goal], outputs=[rows, files, page])


def build_games() -> None:
    """The first tab."""
    gr.Markdown(
        "Finds every shot at the rim and says whether it went in: the ball (YOLOE, "
        "prompt-free) has to come down to the rim from above; where its path crosses rim "
        "height decides - inside the rim **made**, outside **missed**, at the rim's edge "
        "**unclear**. The shooter is the player nearest the ball at the release. The rim "
        "is not detected: give it as a line across the rim, from its left side to its "
        "right side, at the height of its centre, in fractions of the frame (0 0 is the "
        "top left corner). It follows the camera when the camera moves. A hard cut in "
        "the video drops the rim: give a video of one camera shot, or use the sample's "
        "rims (one per scene) for the sample."
    )
    with gr.Row():
        with gr.Column():
            video = gr.Video(label="Input video", sources=["upload"])
            use_sample_rims = gr.Checkbox(
                value=True, label="Use the sample video's rims (config.yaml)",
                info="Untick for your own video and give its rim below.")
            rim = gr.Textbox(value="0.47 0.30 0.53 0.30", label="Rim: x1 y1 x2 y2",
                             info="Fractions of the frame, read off a still of your video.")
            with gr.Row():
                weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                imgsz = gr.Dropdown(SIZES, value=DEFAULTS.model.imgsz,
                                    label="Inference size",
                                    info="The ball is small: 1280 finds it most often.")
            confidence = gr.Slider(0.1, 0.9, value=DEFAULTS.ball.confidence, step=0.05,
                                   label="Ball confidence threshold",
                                   info="Below 0.25 the model starts to call the rim a "
                                        "ball.")
            max_seconds = gr.Slider(0, 60, value=40, step=5,
                                    label="Process at most (seconds, 0 = whole video)",
                                    info="On a CPU the default model runs at about 3 "
                                         "frames per second.")
            run = gr.Button("Count the shots", variant="primary")
        with gr.Column():
            result_video = gr.Video(label="Annotated result", interactive=False)
            scores = gr.Dataframe(label="Score per scene", interactive=False)
            shots = gr.Dataframe(label="Shots", interactive=False)
            chart = gr.Image(label="Shot chart", interactive=False)
            files = gr.File(label="Result files (JSON, CSV, PNG, HTML)", interactive=False)

    gr.Markdown("## The shot log\nThe same page is in the result files as "
                "`..._logbook.html`: there it also keeps the answers.")
    page = gr.HTML()

    gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")
    run.click(analyse,
              inputs=[video, use_sample_rims, rim, weights, imgsz, confidence, max_seconds],
              outputs=[result_video, scores, shots, chart, files, page])


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - basketball shots") as demo:
        gr.Markdown("# Basketball shots")
        with gr.Tab("Shots in a clip"):
            build_games()
        with gr.Tab("A whole practice"):
            build_practice()
    return demo


if __name__ == "__main__":
    launch(build_demo())
