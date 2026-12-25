"""Gradio demo: upload a team-sport video, get every player tracked and coloured by team, the
per-team counts, a map of where each team played and the match review. The second tab is for soccer
from a still camera that sees the whole pitch.

    python projects/team-tracking/app.py
"""

from __future__ import annotations

import filecmp
from functools import lru_cache
from pathlib import Path

import gradio as gr
import yaml
from pipeline import TeamTrackingConfig, TeamTrackingPipeline
from soccer import SoccerConfig, SoccerPipeline

from core.app import launch, page_frame, result_outputs, run_upload
from core.config import load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", TeamTrackingConfig)
SOCCER = load_config(HERE / "config-soccer.yaml", SoccerConfig)
MODELS = ["yolo26n-seg.pt", "yolo26s-seg.pt", "yolo26m-seg.pt"]
SIZES = [640, 960, 1280]


@lru_cache(maxsize=2)
def get_segmenter(weights: str, confidence: float, imgsz: int) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(DEFAULTS.model.model_copy(
        update={"weights": weights, "confidence": confidence, "imgsz": int(imgsz)}))


def analyse(video: str | None, fit_seconds: float, outlier_factor: float, drop_green: bool,
            confidence: float, weights: str, imgsz: int, max_seconds: float,
            progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the example) first.")
    teams = DEFAULTS.teams.model_copy(update={"fit_seconds": float(fit_seconds),
                                              "outlier_factor": float(outlier_factor),
                                              "drop_green": bool(drop_green)})
    config = DEFAULTS.model_copy(update={"teams": teams})
    if config.page and not filecmp.cmp(video, DEFAULTS.source, shallow=False):
        config = config.model_copy(  # the note is about the sample
            update={"page": config.page.model_copy(update={"note": ""})})
    progress(0, desc="Loading model")
    pipeline = TeamTrackingPipeline(config, segmenter=get_segmenter(weights, confidence, imgsz))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    video_path, table, files = result_outputs(result)  # files include the position map
    positions = result.extras.get("positions")
    review = page_frame(result.extras["match review"], "Match review") if config.page else ""
    return video_path, str(positions) if positions else None, table, files, review


def settings_text() -> str:
    """The parts of ``config-soccer.yaml`` that belong to one match, comments included."""
    text = (HERE / "config-soccer.yaml").read_text(encoding="utf-8")
    return text[text.index("pitch:\n"):text.index("follow:\n")].strip() + "\n"


def analyse_soccer(video: str | None, settings: str, max_seconds: float, progress=gr.Progress()):
    """The whole pitch from a still camera (the second tab)."""
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    page = SOCCER.page
    if not filecmp.cmp(video, SOCCER.source, shallow=False):  # the note is about the sample
        page = page.model_copy(update={"note": ""})
    try:
        given = yaml.safe_load(settings)
        if not isinstance(given, dict) or not {"pitch", "kits"} <= set(given):
            raise ValueError("both a pitch: and a kits: section are needed")
        config = SoccerConfig.model_validate(
            SOCCER.model_dump() | {"pitch": given["pitch"], "kits": given["kits"],
                                   "page": page.model_dump()})
    except (yaml.YAMLError, ValueError) as error:
        raise gr.Error(f"Pitch and kits: {error}") from None
    progress(0, desc="Loading model")
    model = config.model
    pipeline = SoccerPipeline(
        config, segmenter=get_segmenter(model.weights, model.confidence, model.imgsz))
    try:
        result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    except ValueError as error:  # the marks do not fit a pitch
        raise gr.Error(str(error)) from None
    video_path, table, files = result_outputs(result)
    return (page_frame(result.extras["match review"], "Match on the pitch"), video_path,
            str(result.extras["positions"]), table, files)


def build_soccer() -> None:
    gr.Markdown(
        "For a camera that **stands still** and sees the **whole pitch**. The pitch is measured "
        "from the crossings of its painted lines, so everybody has a place in metres; with that, "
        "the shirt colour and the number of players the pieces of every player are put together. "
        "The page below shows the match on a plan, asks where two players may have changed places, "
        "and measures length and width of both teams.")
    with gr.Row():
        with gr.Column():
            video = gr.Video(label="Recording of the match", sources=["upload"])
            max_seconds = gr.Slider(0, 600, value=20, step=10,
                                    label="Process at most (seconds, 0 = whole video)")
            run = gr.Button("Follow the match", variant="primary")
        with gr.Column():
            settings = gr.Code(value=settings_text(), language="yaml",
                               label="Pitch and kits of this match (these are the sample's)")
    page = gr.HTML()
    with gr.Row():
        result_video = gr.Video(label="Annotated result", interactive=False)
        positions = gr.Image(label="Where each team played", type="filepath", format="png",
                             interactive=False)
    table = gr.Dataframe(label="Per person", interactive=False)
    files = gr.File(label="Files (the page is ..._pitch.html)", interactive=False)
    gr.Examples(examples=[[str(SOCCER.source)]], inputs=[video],
                label="Sample (100 seconds of a match, 4096 pixels wide: minutes on a GPU, far "
                      "longer on a CPU)")
    run.click(analyse_soccer, inputs=[video, settings, max_seconds],
              outputs=[page, result_video, positions, table, files])


def build_clip() -> None:
    """The first tab."""
    teams = DEFAULTS.teams
    gr.Markdown(
        "Instance segmentation (YOLO-seg, people) + ByteTrack, then **two teams by kit "
        "colour, without training**: the shirt colour of every player (inside the mask) is "
        "clustered into two kits on the first seconds of the video, and each track keeps the "
        "majority of its per-frame votes. People far from both kits (referee, goalkeepers, "
        "spectators) are **other**. Team A is the lighter kit."
    )
    with gr.Row():
        with gr.Column():
            video = gr.Video(label="Input video (steady, wide camera)", sources=["upload"])
            with gr.Row():
                fit_seconds = gr.Slider(1, 10, value=teams.fit_seconds, step=0.5,
                                        label="Learn the kits on the first (seconds)")
                outlier_factor = gr.Slider(1.5, 5, value=teams.outlier_factor, step=0.1,
                                           label="'other' beyond x kit spread")
            drop_green = gr.Checkbox(value=teams.drop_green,
                                     label="Ignore grass-green pixels (untick if a team "
                                           "wears green)")
            with gr.Row():
                confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                       step=0.05, label="Confidence threshold")
                weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                imgsz = gr.Dropdown(SIZES, value=DEFAULTS.model.imgsz,
                                    label="Inference size (raise for small players)")
            max_seconds = gr.Slider(0, 120, value=30, step=5,
                                    label="Process at most (seconds, 0 = whole video)")
            run = gr.Button("Track teams", variant="primary")
        with gr.Column():
            result_video = gr.Video(label="Annotated result", interactive=False)
            positions = gr.Image(label="Where each team played", type="filepath",
                                 format="png", interactive=False,
                                 buttons=["download", "fullscreen"])
            table = gr.Dataframe(label="Per team", interactive=False)
            files = gr.File(label="Files (JSON, CSV, PNG, review)", interactive=False)

    gr.Markdown("## The match review\nThe same page is in the files as `..._match.html`: "
                "there it also keeps your work.")
    review = gr.HTML()

    gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")

    run.click(analyse,
              inputs=[video, fit_seconds, outlier_factor, drop_green, confidence, weights,
                      imgsz, max_seconds],
              outputs=[result_video, positions, table, files, review])


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - team tracking") as demo:
        gr.Markdown("# Team tracking")
        with gr.Tab("A clip with a moving camera"):
            build_clip()
        with gr.Tab("Soccer, the whole pitch"):
            build_soccer()
    return demo


if __name__ == "__main__":
    launch(build_demo())
