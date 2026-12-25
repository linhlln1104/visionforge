"""Gradio demo: upload an exercise video, pick the exercise, get the annotated video, the
repetitions per person, a table of every repetition and the training log. The second tab goes
through a whole training and finds the exercises and the sets by itself.

    python projects/exercise-counter/app.py
"""

from __future__ import annotations

import filecmp
from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
import session_page
from logic import REP_COLUMNS
from pipeline import ExerciseCounterConfig, ExerciseCounterPipeline
from session import WorkoutConfig, WorkoutPipeline

from core.app import launch, page_frame, result_outputs, run_upload
from core.config import load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", ExerciseCounterConfig)
WORKOUT = load_config(HERE / "config-workout.yaml", WorkoutConfig)
MODELS = ["yolo26n-pose.pt", "yolo26s-pose.pt", "yolo26m-pose.pt"]


@lru_cache(maxsize=2)
def get_segmenter(weights: str, confidence: float) -> Segmenter:
    """Build (and keep) the pose model so repeated runs do not reload the weights."""
    return build_segmenter(
        DEFAULTS.model.model_copy(update={"weights": weights, "confidence": confidence})
    )


def describe(exercise: str) -> str:
    preset = DEFAULTS.presets[exercise]
    rest = preset.extended_label if preset.rest == "extended" else preset.flexed_label
    return (f"Angle at the **{preset.joints[1]}** ({'-'.join(preset.joints)}). One repetition "
            f"= a full cycle that starts and ends **{rest}** ({preset.rest}).")


def load_preset(exercise: str):
    """Reset the threshold sliders to the chosen preset's values."""
    preset = DEFAULTS.presets[exercise]
    return (describe(exercise), preset.extended_angle, preset.flexed_angle,
            preset.min_rep_seconds)


def analyse(video: str | None, exercise: str, extended: float, flexed: float,
            min_rep: float, joint_confidence: float, confidence: float, weights: str,
            max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the example) first.")
    if extended <= flexed:
        raise gr.Error("The 'extended' angle must be larger than the 'flexed' angle.")
    config = DEFAULTS.with_preset(exercise, extended_angle=extended, flexed_angle=flexed,
                                  min_rep_seconds=min_rep)
    config = config.model_copy(update={"counting": config.counting.model_copy(
        update={"min_joint_confidence": joint_confidence})})
    if config.page and not filecmp.cmp(video, DEFAULTS.source, shallow=False):
        config = config.model_copy(  # the note is about the sample
            update={"page": config.page.model_copy(update={"note": ""})})
    progress(0, desc="Loading model")
    pipeline = ExerciseCounterPipeline(config, segmenter=get_segmenter(weights, confidence))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    result_video, people, files = result_outputs(result)
    reps = pd.DataFrame(pipeline.rep_table(), columns=list(REP_COLUMNS))
    log = page_frame(result.extras["logbook"], "Training log") if config.page else ""
    return result_video, people, reps, files, log


def analyse_training(video: str | None, exercises: list[str], least: float, pause: float,
                     plan: float, weights: str, progress=gr.Progress()):
    """A whole training (the second tab)."""
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    if not exercises:
        raise gr.Error("Tick at least one exercise to look for.")
    page = WORKOUT.page
    if not filecmp.cmp(video, WORKOUT.source, shallow=False):  # the note is about the sample
        page = session_page.for_own_video(page)
    config = WORKOUT.model_copy(update={
        "exercises": {name: rule for name, rule in WORKOUT.exercises.items() if name in exercises},
        "sets": WORKOUT.sets.model_copy(update={"least": int(least), "pause_s": pause}),
        "page": page.model_copy(update={"plan_repetitions": int(plan)})})
    progress(0, desc="Loading model")
    pipeline = WorkoutPipeline(config, segmenter=get_segmenter(weights, WORKOUT.model.confidence))
    result = run_upload(pipeline, video, progress=progress)
    _, table, files = result_outputs(result)
    return table, files, page_frame(result.extras["training"], "Training")


def build_training() -> None:
    gr.Markdown(
        "One person, filmed by a camera that **stands still**, for a whole training. The program "
        "finds the sets by itself: a repetition counts only in a row of movements that are alike, "
        "with the body in the position of that exercise, so walking about and resting are not "
        "counted. The page below replays the training with the counter, asks about repetitions "
        "that were not clear, compares the sets, and takes your weights and corrections.")
    with gr.Row():
        with gr.Column():
            video = gr.Video(label="Recording of the training", sources=["upload"])
            weights = gr.Dropdown(MODELS, value=WORKOUT.model.weights, label="Model")
        with gr.Column():
            exercises = gr.CheckboxGroup(list(WORKOUT.exercises), value=list(WORKOUT.exercises),
                                         label="Exercises to look for")
            with gr.Row():
                least = gr.Slider(3, 10, value=WORKOUT.sets.least, step=1,
                                  label="Fewest repetitions in a set")
                pause = gr.Slider(2, 20, value=WORKOUT.sets.pause_s, step=1,
                                  label="A longer pause ends a set (seconds)")
            plan = gr.Slider(0, 30, value=WORKOUT.page.plan_repetitions, step=1,
                             label="Repetitions planned for a set (0 = no plan)")
            run = gr.Button("Go through the training", variant="primary")
    page = gr.HTML()
    rows = gr.Dataframe(label="Sets", interactive=False)
    files = gr.File(label="Files (the page is ..._training.html)", interactive=False)
    gr.Examples(examples=[[str(WORKOUT.source)]], inputs=[video],
                label="Sample (29 minutes of video: several minutes on a GPU, much longer on a "
                      "CPU)")
    run.click(analyse_training, inputs=[video, exercises, least, pause, plan, weights],
              outputs=[rows, files, page])


def build_clip() -> None:
    """The first tab."""
    preset = DEFAULTS.preset
    gr.Markdown(
        "Body pose (YOLO-pose) + ByteTrack. For every person the angle at one joint is "
        "measured on the more confidently detected side, smoothed, and a repetition is "
        "counted for each full cycle between the two thresholds (hysteresis: half "
        "repetitions and jitter around one threshold are not counted)."
    )
    with gr.Row():
        with gr.Column():
            video = gr.Video(label="Input video", sources=["upload"])
            exercise = gr.Dropdown(sorted(DEFAULTS.presets), value=DEFAULTS.exercise,
                                   label="Exercise preset")
            explanation = gr.Markdown(describe(DEFAULTS.exercise))
            with gr.Row():   # from 1: the angles must be > 0 (pipeline.Preset)
                extended = gr.Slider(1, 180, value=preset.extended_angle, step=1,
                                     label="Extended above (deg)")
                flexed = gr.Slider(1, 180, value=preset.flexed_angle, step=1,
                                   label="Flexed below (deg)")
            min_rep = gr.Slider(0, 3, value=preset.min_rep_seconds, step=0.1,
                                label="Shortest repetition (seconds)")
            with gr.Row():
                joint_confidence = gr.Slider(
                    0.1, 0.9, value=DEFAULTS.counting.min_joint_confidence, step=0.05,
                    label="Min joint confidence (else the frame is skipped)")
                confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                       step=0.05, label="Person detection confidence")
            with gr.Row():
                weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                max_seconds = gr.Slider(0, 120, value=30, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
            run = gr.Button("Count repetitions", variant="primary")
        with gr.Column():
            result_video = gr.Video(label="Annotated result", interactive=False)
            people = gr.Dataframe(label="Repetitions per person", interactive=False)
            reps = gr.Dataframe(label="Every repetition", interactive=False)
            files = gr.File(label="Summary files (JSON, CSV, per-repetition CSV, log)",
                            interactive=False)

    gr.Markdown("## The training log\nThe same page is in the summary files as "
                "`..._logbook.html`: there it also keeps the answers.")
    log = gr.HTML()

    gr.Examples(examples=[[str(DEFAULTS.source), DEFAULTS.exercise]],
                inputs=[video, exercise], label="Sample video")

    exercise.change(load_preset, inputs=exercise,
                    outputs=[explanation, extended, flexed, min_rep],
                    show_progress="hidden")
    run.click(analyse,
              inputs=[video, exercise, extended, flexed, min_rep, joint_confidence,
                      confidence, weights, max_seconds],
              outputs=[result_video, people, reps, files, log])


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - exercise counter") as demo:
        gr.Markdown("# Exercise repetition counter")
        with gr.Tab("One exercise in a clip"):
            build_clip()
        with gr.Tab("A whole training"):
            build_training()
    return demo


if __name__ == "__main__":
    launch(build_demo())
