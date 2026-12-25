"""Inspect two real sparse reconstructions in a self-contained viewer."""

import html
from pathlib import Path

import gradio as gr
from pipeline import ScanConfig, ScanPipeline

from core.app import launch, page_frame, result_outputs, run_upload
from core.config import load_config

DEFAULTS = load_config(Path(__file__).with_name("config.yaml"), ScanConfig)


def analyse(progress=gr.Progress()):
    try:
        result = run_upload(ScanPipeline(DEFAULTS), DEFAULTS.source, progress=progress)
    except (ValueError, RuntimeError, OSError) as exc:
        raise gr.Error(str(exc)) from exc
    report = result.extras["viewer"].read_text(encoding="utf-8")
    frame = (
        '<iframe title="Interactive scan coverage" sandbox="allow-scripts" '
        'style="width:100%;height:880px;border:0" srcdoc="'
        + html.escape(report, quote=True)
        + '"></iframe>'
    )
    plan = page_frame(result.extras["page"], "Photo plan") if "page" in result.extras else ""
    return plan, frame, *result_outputs(result)


def build_demo():
    with gr.Blocks(title="visionforge - scan coverage") as demo:
        gr.Markdown(
            "# Scan coverage\n"
            "Compare a capture with ten photos withheld against the complete set. "
            "The camera ring is hand-labelled. Sparse geometry was computed offline with COLMAP. "
            "The gap measures camera spacing only."
        )
        with gr.Accordion("Source photo reel and custom input", open=False):
            gr.Video(
                value=str(DEFAULTS.source), interactive=False, label="One frame per source photo"
            )
            gr.Markdown(
                "The sample retains the original camera orientations. "
                "Run prepare.py with numbered photos and edit both paths in config.yaml."
            )
        run = gr.Button("Compare camera rings", variant="primary")
        with gr.Tab("Photo plan"):
            gr.Markdown(
                "Nothing you enter here is kept. Open `..._plan.html` from the result files "
                "to keep it."
            )
            plan = gr.HTML()
        with gr.Tab("Reconstruction"):
            gr.Markdown(
                "Drag the reconstruction to rotate. Click a point to see where it was observed. "
                "Open **Inspect all foreground masks** to check the selection for each photo. "
                "You can also download the HTML below and open it offline."
            )
            report = gr.HTML()
        video = gr.Video(interactive=False, label="Before and after")
        table = gr.Dataframe(interactive=False, label="Capture measurements")
        files = gr.File(interactive=False, label="Interactive HTML, ring angles and summaries")
        run.click(
            analyse, outputs=[plan, report, video, table, files], api_name="compare_scan_coverage"
        )
    return demo


if __name__ == "__main__":
    launch(build_demo())
