"""Gradio demo: upload a video, get the hands with their gesture, the gesture timeline per
hand and the commands the held gestures fired.

    python projects/hand-gestures/app.py
"""

from __future__ import annotations

import filecmp
from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from gesture_model import HandGestureModel
from logic import COMMAND_COLUMNS, GESTURES, SEGMENT_COLUMNS
from pipeline import HandGesturesConfig, HandGesturesPipeline

from core.app import launch, page_frame, result_outputs, run_upload
from core.config import load_config

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", HandGesturesConfig)
MAPPED = [g for g in GESTURES if g != "None"]


@lru_cache(maxsize=4)
def get_model(palm_score: float, landmark_score: float) -> HandGestureModel:
    """Load the three networks once per threshold pair (they take a second to open)."""
    hands = DEFAULTS.hands
    return HandGestureModel(palm_score=palm_score, nms_iou=hands.nms_iou,
                            landmark_score=landmark_score, duplicate_iou=hands.duplicate_iou,
                            threads=hands.threads)


def parse_map(text: str) -> dict[str, str]:
    """``Thumb_Up=like, Victory=next`` -> {"Thumb_Up": "like", "Victory": "next"}."""
    mapping = {}
    for item in text.replace("\n", ",").split(","):
        if not item.strip():
            continue
        gesture, separator, command = item.partition("=")
        gesture, command = gesture.strip(), command.strip()
        if not separator or not command:
            raise gr.Error(f"Write each command as Gesture=command, got {item.strip()!r}")
        if gesture not in MAPPED:
            raise gr.Error(f"Unknown gesture {gesture!r}; use one of {', '.join(MAPPED)}")
        mapping[gesture] = command
    return mapping


def analyse(video: str | None, mode: str, tiles: bool, mirrored: bool, thumb_rule: bool,
            palm_score: float, landmark_score: float, hold: float, cooldown: float,
            command_map: str, max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the example) first.")
    config = DEFAULTS.model_copy(update={
        "hands": DEFAULTS.hands.model_copy(update={
            "mode": mode, "tiles": tiles, "mirrored": mirrored, "palm_score": palm_score,
            "landmark_score": landmark_score}),
        "gestures": DEFAULTS.gestures.model_copy(update={
            "thumb_rule": DEFAULTS.gestures.thumb_rule.model_copy(
                update={"enabled": thumb_rule})}),
        "commands": DEFAULTS.commands.model_copy(update={
            "hold_seconds": hold, "cooldown_seconds": cooldown,
            "map": parse_map(command_map)}),
    })
    if config.page and not filecmp.cmp(video, DEFAULTS.source, shallow=False):
        config = config.model_copy(  # both are about the sample
            update={"page": config.page.model_copy(update={"title": "", "note": ""})})
    progress(0, desc="Loading the networks")
    pipeline = HandGesturesPipeline(config, model=get_model(palm_score, landmark_score))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    result_video, table, files = result_outputs(result)
    commands = pd.DataFrame(pipeline.analytics.command_rows(), columns=list(COMMAND_COLUMNS))
    segments = pd.DataFrame(pipeline.analytics.segment_rows(), columns=list(SEGMENT_COLUMNS))
    page = page_frame(result.extras["page"], "Hand remote") if "page" in result.extras else ""
    return result_video, table, commands, segments, files, page


def build_demo() -> gr.Blocks:
    hands, commands = DEFAULTS.hands, DEFAULTS.commands
    default_map = ", ".join(f"{g}={c}" for g, c in commands.map.items())
    with gr.Blocks(title="visionforge - hand gestures") as demo:
        gr.Markdown(
            "# Hand gestures\n"
            "MediaPipe Hand Gesture Recognition (Qualcomm AI Hub ONNX export, run on the CPU): "
            "palm detector -> 21 hand landmarks -> canned gesture classifier (None, "
            "Closed_Fist, Open_Palm, Pointing_Up, Thumb_Down, Thumb_Up, Victory, ILoveYou). "
            "Each hand is followed and its label smoothed; a gesture held for the hold time "
            "fires its command once. Where the classifier says None, a hand-written landmark "
            "rule may say Thumb_Up / Thumb_Down instead; those labels are marked `(rule)`. "
            "The number in the disc at the wrist is an approximate finger count (rules on the "
            "landmarks)."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Input video", sources=["upload"])
                with gr.Row():
                    mode = gr.Radio(["track", "detect"], value=hands.mode, label="Mode",
                                    info="track: also search where each hand was last frame")
                    tiles = gr.Checkbox(value=hands.tiles, label="Side tiles (small hands)")
                    mirrored = gr.Checkbox(value=hands.mirrored, label="Mirrored view")
                    thumb_rule = gr.Checkbox(value=DEFAULTS.gestures.thumb_rule.enabled,
                                             label="Thumb rule where the classifier says None")
                with gr.Row():
                    palm_score = gr.Slider(0.3, 0.95, value=hands.palm_score, step=0.05,
                                           label="Palm detector threshold")
                    landmark_score = gr.Slider(0.5, 0.99, value=hands.landmark_score,
                                               step=0.01, label="Hand-presence threshold")
                with gr.Row():
                    hold = gr.Slider(0, 3, value=commands.hold_seconds, step=0.1,
                                     label="Hold before a command (s)")
                    cooldown = gr.Slider(0, 5, value=commands.cooldown_seconds, step=0.1,
                                         label="Cooldown per hand (s)")
                command_map = gr.Textbox(value=default_map, lines=2,
                                         label="Commands (Gesture=command, comma-separated)")
                max_seconds = gr.Slider(0, 120, value=40, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Recognise gestures", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                table = gr.Dataframe(label="Per gesture", interactive=False)
                fired = gr.Dataframe(label="Commands fired", interactive=False)
                segments = gr.Dataframe(label="Gesture timeline (one row per hand and gesture)",
                                        interactive=False)
                files = gr.File(label="Files (JSON, CSVs)", interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")
        gr.Markdown(
            "### Hand remote\n"
            "Nothing you enter here is kept. Open `..._remote.html` from the result files "
            "to keep it."
        )
        page = gr.HTML()
        run.click(analyse,
                  inputs=[video, mode, tiles, mirrored, thumb_rule, palm_score, landmark_score,
                          hold, cooldown, command_map, max_seconds],
                  outputs=[result_video, table, fired, segments, files, page])
    return demo


if __name__ == "__main__":
    launch(build_demo())
