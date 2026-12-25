"""Gradio demo: upload a video, get the annotated video, every bend with its class, the time
in each trunk band per person, a chart of the angles and the posture log. The second tab goes
through a training session: several people, one lift after the other (``config-training.yaml``).

    python projects/lifting-posture/app.py
"""

from __future__ import annotations

import filecmp
from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from logic import BEND_COLUMNS
from pipeline import LiftingPostureConfig, LiftingPosturePipeline
from pydantic import ValidationError
from session_page import SessionPage

from core.app import launch, page_frame, result_outputs, run_upload
from core.config import load_config
from core.models import Segmenter, build_segmenter
from core.paths import ASSETS_DIR

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", LiftingPostureConfig)
TRAINING = load_config(HERE / "config-training.yaml", LiftingPostureConfig)
PART_COLUMNS = ["Starts at (s)", "Person", "Task"]
MODELS = ["yolo26n-pose.pt", "yolo26s-pose.pt", "yolo26m-pose.pt"]
# The squat sample of exercise-counter shows the bent-knee class (used in place, not copied).
SQUATS = ASSETS_DIR / "exercise-counter" / "sample.mp4"


@lru_cache(maxsize=2)
def get_segmenter(weights: str, confidence: float) -> Segmenter:
    """Build (and keep) the pose model so repeated runs do not reload the weights."""
    return build_segmenter(
        DEFAULTS.model.model_copy(update={"weights": weights, "confidence": confidence})
    )


def analyse(video: str | None, straight_knee: float, bend_trunk: float, frontal_ratio: float,
            cuts: bool, confidence: float, weights: str, max_seconds: float,
            progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click an example) first.")
    posture = DEFAULTS.posture
    if straight_knee <= posture.bent_knee_deg:
        raise gr.Error(f"'Straight knee' must be above {posture.bent_knee_deg:g} degrees.")
    try:
        posture = posture.model_validate({
            **posture.model_dump(), "straight_knee_deg": straight_knee,
            "bend_trunk_deg": bend_trunk,
            "bend_trunk_exit_deg": min(posture.bend_trunk_exit_deg, bend_trunk),
            "frontal_ratio": frontal_ratio,
            "frontal_exit_ratio": max(posture.three_quarter_ratio + 0.01, frontal_ratio - 0.06)})
    except ValueError as error:
        raise gr.Error(str(error)) from error
    config = DEFAULTS.model_copy(update={
        "posture": posture, "cut_threshold": DEFAULTS.cut_threshold if cuts else None})
    if config.page and not filecmp.cmp(video, DEFAULTS.source, shallow=False):
        config = config.model_copy(  # the note is about the sample
            update={"page": config.page.model_copy(update={"note": ""})})
    progress(0, desc="Loading model")
    pipeline = LiftingPosturePipeline(config, segmenter=get_segmenter(weights, confidence))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    result_video, people, files = result_outputs(result)
    bends = pd.DataFrame(pipeline.bend_table(), columns=list(BEND_COLUMNS))
    log = page_frame(result.extras["logbook"], "Posture log") if config.page else ""
    return result_video, bends, str(result.extras["chart"]), people, files, log


def read_parts(table: pd.DataFrame) -> list[dict]:
    """The rows of the parts table that have a start and a person, in time order."""
    parts = []
    for at, person, task in table.itertuples(index=False):
        person = "" if pd.isna(person) else str(person).strip()
        if pd.isna(at) or str(at).strip() == "" or not person:
            continue
        try:
            parts.append({"at": float(at), "person": person,
                          "task": "" if pd.isna(task) else str(task).strip()})
        except ValueError as error:
            raise gr.Error(f"'{at}' is not a time in seconds.") from error
    return sorted(parts, key=lambda part: part["at"])


def review(video: str | None, table: pd.DataFrame, target: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the example) first.")
    sample = filecmp.cmp(video, TRAINING.source, shallow=False)
    try:
        session = SessionPage.model_validate({
            **TRAINING.session.model_dump(), "parts": read_parts(table),
            "target_trunk_deg": target, "note": TRAINING.session.note if sample else ""})
    except ValidationError as error:
        raise gr.Error("Give every lift its own start time and a person.") from error
    progress(0, desc="Loading model")
    pipeline = LiftingPosturePipeline(
        TRAINING.model_copy(update={"session": session}),
        segmenter=get_segmenter(TRAINING.model.weights, TRAINING.model.confidence))
    result = run_upload(pipeline, video, max_seconds=0, progress=progress)
    _, _, files = result_outputs(result)
    return (pd.DataFrame(pipeline.lift_table()), files,
            page_frame(result.extras["session"], "Lifting session"))


def build_session() -> None:
    """The second tab."""
    gr.Markdown(
        "Several people practise the same lift, one after the other. Say when each lift starts "
        "and who does it; the page below then shows the lifts, the people next to each other and "
        "two lifts side by side. **For training together with the people in the video, not for "
        "rating them.**")
    with gr.Row():
        with gr.Column():
            video = gr.Video(label="Recording of the session, from the side", sources=["upload"])
            target = gr.Slider(20, 90, value=TRAINING.session.target_trunk_deg, step=1,
                               label="On target: trunk at most (deg)")
            run = gr.Button("Go through the session", variant="primary")
        parts = gr.Dataframe(
            value=[[part.at, part.person, part.task] for part in TRAINING.session.parts],
            headers=PART_COLUMNS, datatype=["number", "str", "str"], interactive=True,
            label="The lifts")
    page = gr.HTML()
    rows = gr.Dataframe(label="Lifts", interactive=False)
    files = gr.File(label="Files (the page is ..._session.html)", interactive=False)
    gr.Examples(examples=[[str(TRAINING.source)]], inputs=[video],
                label="Sample (four people, a crate and a wheelbarrow; the table fits it)")
    run.click(review, inputs=[video, parts, target], outputs=[rows, files, page])


def build_demo() -> gr.Blocks:
    posture = DEFAULTS.posture
    with gr.Blocks(title="visionforge - lifting posture") as demo:
        gr.Markdown(
            "# Lifting posture\n"
            "Body pose (YOLO-pose) + ByteTrack. For every person: trunk flexion (hip to "
            "shoulder against the vertical) and the knee angle, every bend with its class "
            "(bent back, semi-squat, bent knees, from the knee angle at the deepest point), "
            "and the time spent with the trunk at 0-20, 20-60 and over 60 degrees. Angles are "
            "only valid from the side or three-quarters; a frontal view is flagged instead. "
            "**A demonstration of pose estimation, not a medical or safety assessment.**"
        )
        with gr.Tab("A place"):
            with gr.Row():
                with gr.Column():
                    video = gr.Video(label="Input video", sources=["upload"])
                    with gr.Row():
                        straight_knee = gr.Slider(100, 175, value=posture.straight_knee_deg, step=1,
                                                  label="Bent back: knee at least (deg)")
                        bend_trunk = gr.Slider(10, 80, value=posture.bend_trunk_deg, step=1,
                                               label="A bend starts: trunk above (deg)")
                    with gr.Row():
                        frontal = gr.Slider(0.4, 1.0, value=posture.frontal_ratio, step=0.01,
                                            label="Frontal view from shoulder ratio")
                        confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                               step=0.05, label="Person detection confidence")
                    cuts = gr.Checkbox(value=DEFAULTS.cut_threshold is not None,
                                       label="Edited video: start tracking over at every cut")
                    with gr.Row():
                        weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                        max_seconds = gr.Slider(0, 120, value=30, step=5,
                                                label="Process at most (seconds, 0 = whole video)")
                    run = gr.Button("Measure posture", variant="primary")
                with gr.Column():
                    result_video = gr.Video(label="Annotated result", interactive=False)
                    bends = gr.Dataframe(label="Bends", interactive=False)
                    chart = gr.Image(label="Trunk and knee angle per person", interactive=False)
                    people = gr.Dataframe(label="Time per trunk band, per person",
                                          interactive=False)
                    files = gr.File(label="Files (JSON, CSV, bends, per-frame angles, chart, log)",
                                    interactive=False)

            gr.Markdown("## The posture log\nThe same page is in the files as `..._logbook.html`: "
                        "there it also keeps the answers.")
            log = gr.HTML()

            examples = [[str(DEFAULTS.source)]]
            if SQUATS.exists():
                examples.append([str(SQUATS)])
            gr.Examples(examples=examples, inputs=[video],
                        label="Samples (box handling, two shots; squats from exercise-counter)")
            run.click(analyse,
                      inputs=[video, straight_knee, bend_trunk, frontal, cuts, confidence, weights,
                              max_seconds],
                      outputs=[result_video, bends, chart, people, files, log])
        with gr.Tab("A training session"):
            build_session()
    return demo


if __name__ == "__main__":
    launch(build_demo())
