"""Gradio demo: upload a video, get the alerts that survive a second look and, separately, the
ones that were set aside, and the page to go through both.

    python projects/alert-review/app.py
"""

from __future__ import annotations

import filecmp
from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from logic import KEPT
from pipeline import COLUMNS, AlertReviewConfig, AlertReviewPipeline
from vlm import QwenLooker

from core.app import event_gallery, launch, page_frame, result_outputs, run_upload
from core.config import load_config

HERE = Path(__file__).resolve().parent
FALLS, PPE = "Falls", "Hard hats and safety vests"
CONFIGS = {FALLS: load_config(HERE / "config.yaml", AlertReviewConfig),
           PPE: load_config(HERE / "config-ppe.yaml", AlertReviewConfig)}
SHOWN = ["alert", "time_s", "check", "decision", "seen", "decided_s"]


@lru_cache(maxsize=1)
def get_looker() -> QwenLooker:
    """The vision-language model, loaded once (about 9 GB of GPU memory)."""
    return QwenLooker(CONFIGS[FALLS].review.device)


def analyse(video: str | None, check: str, sensitive: bool, second_look: bool,
            max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click an example) first.")
    config = CONFIGS[check]
    config = config.model_copy(update={
        "detector": config.detector if sensitive else {},
        "review": config.review.model_copy(update={"enabled": second_look})})
    if config.page and not filecmp.cmp(video, config.source, shallow=False):
        config = config.model_copy(  # the note is about the sample
            update={"page": config.page.model_copy(update={"note": ""})})
    looker = None
    if second_look:
        progress(0, desc="Loading the vision-language model (8.9 GB download the first time)")
        try:
            looker = get_looker()
        except RuntimeError as error:
            raise gr.Error(str(error)) from error
    pipeline = AlertReviewPipeline(config, looker=looker)
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    annotated, _, files = result_outputs(result)
    table = pd.DataFrame(result.table, columns=list(COLUMNS))
    kept = int((table["decision"] == KEPT).sum())
    text = (f"**{len(table)} alerts: {kept} kept, {len(table) - kept} set aside.** Kept alerts "
            "would be sent on (webhook); the others stay in the event log for a later look.")
    pictures = event_gallery(result)
    aside = [item for item in pictures if "alert_set_aside" in item[1]]
    page = page_frame(result.extras["second look"], "Second look") if config.page else ""
    return (text, annotated, [p for p in pictures if p not in aside], aside, table[SHOWN], files,
            page)


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - alert review") as demo:
        gr.Markdown(
            "# Alert review\n"
            "A deliberately jumpy detector raises the alerts; a vision-language model "
            "(Qwen3-VL-4B, on this machine) then looks at each one and says what it sees. "
            "Alerts that clearly are not true are **set aside**, everything else is **kept**. "
            "Needs a GPU with 10 GB of free memory; on the CPU one question takes minutes. "
            "Not a safety device."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Input video", sources=["upload"])
                check = gr.Radio([FALLS, PPE], value=FALLS, label="Alerts to raise")
                sensitive = gr.Checkbox(value=True, label="Jumpy detector (misses less, more "
                                                          "false alarms for the second look)")
                second_look = gr.Checkbox(value=True, label="Second look (off: every alert is "
                                                            "kept, to compare)")
                max_seconds = gr.Slider(0, 120, value=45, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Review the alerts", variant="primary")
                outcome = gr.Markdown()
                table = gr.Dataframe(label="Every alert and what was seen", interactive=False)
            with gr.Column():
                annotated = gr.Video(label="Annotated result", interactive=False)
                kept = gr.Gallery(label="Kept - would be sent on", columns=3, height="auto")
                aside = gr.Gallery(label="Set aside - to look at later", columns=3,
                                   height="auto")
                files = gr.File(label="Files (JSON, CSV, events, both lists as a picture)",
                                interactive=False)

        page = gr.HTML(label="Second look")
        gr.Examples(examples=[[str(config.source), name] for name, config in CONFIGS.items()],
                    inputs=[video, check], label="Sample videos")
        run.click(analyse, inputs=[video, check, sensitive, second_look, max_seconds],
                  outputs=[outcome, annotated, kept, aside, table, files, page])
    return demo


if __name__ == "__main__":
    launch(build_demo())
