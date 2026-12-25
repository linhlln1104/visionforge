"""Gradio demo: upload black-and-white film, get it colourised with a before/after wipe, the
contact sheet, the per-shot table and the decision table.

    python projects/archive-restore/app.py
"""

from __future__ import annotations

import filecmp
from functools import lru_cache
from pathlib import Path

import gradio as gr
from models import Colouriser, Upscaler
from pipeline import ArchiveRestoreConfig, ArchiveRestorePipeline

from core.app import launch, page_frame, result_outputs, run_upload
from core.config import load_config

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", ArchiveRestoreConfig)


@lru_cache(maxsize=1)
def get_colouriser() -> Colouriser:
    """Load DDColor once (225 MB of weights) and keep it for every run."""
    return Colouriser(DEFAULTS.model.weights)


@lru_cache(maxsize=1)
def get_upscaler() -> Upscaler:
    return Upscaler(DEFAULTS.upscale.weights)


def restore(video: str | None, keyframe_fps: float, smoothing: float, rescue: bool,
            tame: bool, wipe_mode: str, upscale: bool, max_seconds: float,
            decisions: str | None = None, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the example) first.")
    sample = filecmp.cmp(video, DEFAULTS.source, shallow=False)
    config = DEFAULTS.model_copy(update={
        "source": DEFAULTS.source if sample else Path(video),
        "decisions": Path(decisions) if decisions else None,
        "colour": DEFAULTS.colour.model_copy(update={
            "keyframe_fps": float(keyframe_fps), "smoothing": float(smoothing),
            "rescue_grey": bool(rescue)}),
        "tame": DEFAULTS.tame.model_copy(update={"enabled": bool(tame)}),
        "output": DEFAULTS.output.model_copy(update={
            "wipe_position": 0.5 if wipe_mode == "fixed in the middle" else None}),
        "upscale": DEFAULTS.upscale.model_copy(update={"enabled": bool(upscale)}),
    })
    if config.page and not sample:
        config = config.model_copy(  # the note is about the sample
            update={"page": config.page.model_copy(update={"note": ""})})
    progress(0, desc="Loading the colour model")
    try:
        pipeline = ArchiveRestorePipeline(config, colouriser=get_colouriser(),
                                          upscaler=get_upscaler() if upscale else None)
        result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    except ValueError as error:
        raise gr.Error(str(error)) from None
    video_out, table, files = result_outputs(result)
    colour = result.extras.get("colour")
    sheet = result.extras.get("sheet")
    compare = [str(path) for label, path in result.extras.items() if label.endswith("_compare")]
    return (video_out, str(colour) if colour else None, str(sheet) if sheet else None,
            compare or None, table, files,
            page_frame(result.extras["page"], "Colour decisions") if config.page else "")


def build_demo() -> gr.Blocks:
    colour = DEFAULTS.colour
    with gr.Blocks(title="visionforge - archive restore") as demo:
        gr.Markdown(
            "# Archive restore\n"
            "Colourises black-and-white film with DDColor (Qualcomm AI Hub, ONNX on the CPU): "
            "cuts and repeated frames are found first, about eight distinct frames a second "
            "are coloured and that colour is laid over every frame's own brightness, grey "
            "shots are redone from a denoised, contrast-stretched copy, the colour is "
            "smoothed over time where the picture is still, and toned down on dark parts "
            "(DDColor paints dark clothes red).\n\n"
            "**The colours are invented by the model, not recovered**: a black-and-white "
            "frame holds no record of the real colours. About one second of CPU time per "
            "coloured frame: keep uploads short."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Black-and-white video", sources=["upload"])
                with gr.Row():
                    keyframe_fps = gr.Slider(2, 15, value=colour.keyframe_fps, step=1,
                                             label="Coloured frames per second")
                    smoothing = gr.Slider(0.1, 1.0, value=colour.smoothing, step=0.05,
                                          label="Weight of new colour on still parts (1 = off)")
                with gr.Row():
                    rescue = gr.Checkbox(value=colour.rescue_grey,
                                         label="Redo grey shots from a denoised, stretched copy")
                    tame = gr.Checkbox(value=DEFAULTS.tame.enabled,
                                       label="Tone down colour on dark parts, cap strong colour")
                upscale = gr.Checkbox(value=False,
                                      label="Upscale 3 stills x4 (Real-ESRGAN, slow)")
                wipe_mode = gr.Radio(["sweeping", "fixed in the middle"], value="sweeping",
                                     label="Before/after divider")
                max_seconds = gr.Slider(0, 60, value=20, step=1,
                                        label="Process at most (seconds, 0 = whole video)")
                decisions = gr.File(label="Review saved from the decision table (optional): "
                                          "what was decided per shot is carried out",
                                    file_types=[".json"], type="filepath")
                run = gr.Button("Colourise", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Before / after (left: the film)",
                                        interactive=False)
                colour_video = gr.Video(label="Colour only", interactive=False)
        sheet = gr.Image(label="Contact sheet", type="filepath", interactive=False)
        compare = gr.Gallery(label="Upscaled stills: pixels, bicubic + unsharp, Real-ESRGAN",
                             columns=1, height="auto")
        table = gr.Dataframe(label="Per shot", interactive=False)
        files = gr.File(label="Files (summary, per-frame table, colour video, sheet, decision "
                              "table)", interactive=False)
        gr.Markdown("## The decision table\nKeep, softer or black and white, shot by shot. The "
                    "same page is in the files as `..._review.html`: there it also keeps the "
                    "answers.")
        check = gr.HTML()

        gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")

        run.click(restore,
                  inputs=[video, keyframe_fps, smoothing, rescue, tame, wipe_mode, upscale,
                          max_seconds, decisions],
                  outputs=[result_video, colour_video, sheet, compare, table, files, check])
    return demo


if __name__ == "__main__":
    launch(build_demo())
