"""Upload one document recording and inspect the chosen page."""

import filecmp
from pathlib import Path

import gradio as gr
from pipeline import DocumentCapturePipeline, DocumentConfig

from core.app import launch, page_frame, run_upload
from core.config import load_config

DEFAULTS = load_config(Path(__file__).with_name("config.yaml"), DocumentConfig)


def capture(video, seconds, progress=gr.Progress()):
    if not video:
        raise gr.Error("Choose a recording first.")
    cfg = DEFAULTS.model_copy(update={"source": Path(video)})
    if cfg.page and not filecmp.cmp(video, DEFAULTS.source, shallow=False):
        cfg.page = cfg.page.model_copy(update={"title": "", "note": ""})  # about the sample
    result = run_upload(DocumentCapturePipeline(cfg), video, max_seconds=seconds, progress=progress)
    stats = result.summary
    if stats["status"] == "captured":
        note = (
            f"**Selected frame #{stats['frame']} at {stats['time_s']:.2f} s** "
            f"from {stats['candidates']} eligible frames. {stats['note']}"
        )
        if stats["selection"] == "alternate":
            note += " Only parts of the page met the sharpness target. Check the rest carefully."
    else:
        note = f"**Retake requested.** {stats['note']} Try a plain surface with even light."
    files = [
        result.extras["result"],
        result.table_path,
        result.summary_path,
        result.extras["frames"],
    ]
    check = ""
    if "page" in result.extras:
        files.append(result.extras["page"])
        check = page_frame(result.extras["page"], "Page check")
    return (
        note,
        str(result.extras["result"]),
        str(result.video_path),
        [str(p) for p in files],
        check,
    )


def build_demo():
    with gr.Blocks(title="visionforge - document capture") as demo:
        gr.Markdown(
            "# Document capture\n"
            "Record one upright A4 sheet on a plain background. Keep all four edges visible, "
            "hold still for a moment and avoid reflections. The selected interval is analysed "
            "before playback. Review small print and the page boundary yourself."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(value=str(DEFAULTS.source), sources=["upload"], label="Recording")
                gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample")
                limit = gr.Slider(0, 120, value=30, step=1, label="Seconds to analyse (0 = all)")
                run = gr.Button("Choose a page", variant="primary")
            with gr.Column():
                note = gr.Markdown()
                page = gr.Image(
                    interactive=False, label="Straightened page or retake card", height=470
                )
                files = gr.File(
                    interactive=False,
                    file_count="multiple",
                    label="Download PNG, summary and frame checks",
                )
        with gr.Tab("Page check"):
            gr.Markdown(
                "Nothing you enter here is kept. Open `..._case.html` from the result files "
                "to keep it."
            )
            check = gr.HTML()
        with gr.Tab("Video"):
            annotated = gr.Video(interactive=False, label="Review the recording and selection")
        outputs = [note, page, annotated, files, check]
        video.change(lambda: ("", None, None, None, ""), outputs=outputs)
        run.click(capture, [video, limit], outputs, api_name="capture_document")
    return demo


if __name__ == "__main__":
    launch(build_demo())
