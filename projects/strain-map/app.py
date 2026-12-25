"""Select a measured frame and compare the map with its original speckle pattern."""

from pathlib import Path

import cv2 as cv
import gradio as gr
from logic import CELLS
from map_view import LABELS
from pipeline import DIGEST, StrainConfig, StrainPipeline
from texture import vertical

from core.app import launch, page_frame, preview_frame, run_upload, to_rgb
from core.config import load_config
from core.review import matches_sample

DEFAULTS = load_config(Path(__file__).with_name("config.yaml"), StrainConfig)


def inspect(state, index):
    if not state:
        return None, None, ""
    i = int(index)
    if i < 0 or i >= len(state["rows"]):
        raise gr.Error("Select a frame from this recording.")
    row = state["rows"][i]
    review = to_rgb(preview_frame(state["result"], i))
    specimen = cv.rotate(vertical(preview_frame(state["source"], i)), cv.ROTATE_90_COUNTERCLOCKWISE)
    if not i:
        return review, specimen, "**Frame 0** sets the reference grid. No measurement yet."
    message = f"**Frame {i}** · {row['valid_cells']}/{CELLS} cells · {row['spans']}/9 spans"
    if row["gauge_percent"] is None:
        message += f" · **Withheld** · {LABELS[row['status']]}"
    else:
        message += f" · **{row['gauge_percent']:.2f}%** median extension"
    return review, specimen, message


def jump(state, key):
    if not state or state[key] is None:
        raise gr.Error("This run has no frame of that type.")
    i = state[key]
    return i, *inspect(state, i)


def control(count=0, index=0):
    return gr.Slider(0, max(count - 1, 1), value=index, step=1, interactive=count > 1)


def analyse(video, adapt_patches=DEFAULTS.adapt_patches, progress=gr.Progress()):
    if not video:
        raise gr.Error("Choose a recording of a speckled tensile specimen.")
    page = DEFAULTS.page
    if page and not matches_sample(Path(video), DIGEST):
        page = page.for_other_video()
    cfg = DEFAULTS.model_copy(
        update={"source": Path(video), "adapt_patches": adapt_patches, "page": page}
    )
    try:
        result = run_upload(StrainPipeline(cfg), video, progress=progress)
    except (ValueError, OSError, RuntimeError, cv.error) as exc:
        raise gr.Error(str(exc)) from exc
    s = result.summary
    state = dict(
        source=str(video),
        result=str(result.video_path),
        rows=result.table,
        last_reported=s["last_reported"],
        first_withheld=s["first_withheld"],
    )
    overview = (
        (
            f"**{s['reported']}/{s['comparisons']} images** with a reading after frame 0. "
            f"Withheld {s['withheld']}. The graph shows the full recording."
        )
        if s["comparisons"]
        else "Only the reference frame was available."
    )
    mode = "Rescaled" if adapt_patches else "Fixed"
    overview += f" {mode} reference patches."
    index = s["last_reported"] or s["first_withheld"] or 0
    files = [result.summary_path, result.table_path, *result.extras.values()]
    return (
        state,
        overview,
        control(result.frames, index),
        gr.Button(interactive=s["last_reported"] is not None),
        gr.Button(interactive=s["first_withheld"] is not None),
        *inspect(state, index),
        str(result.video_path),
        [str(p) for p in files],
        page_frame(result.extras["specimen page"], "Specimen") if page else "",
    )


def reset():
    return (
        None,
        "",
        control(),
        gr.Button(interactive=False),
        gr.Button(interactive=False),
        None,
        None,
        "",
        None,
        [],
        "",
    )


def build_demo():
    with gr.Blocks(title="visionforge - strain map") as demo:
        state = gr.State()
        gr.Markdown(
            "# Strain map\n"
            "Track the changing distance between speckles in a single tensile specimen. "
            "Use the bundled recording or upload a close view against a dark background. "
            "The measured change is in the image plane. Lost tracking cannot date a fracture."
        )
        with gr.Row():
            with gr.Column(scale=2):
                video = gr.Video(
                    value=str(DEFAULTS.source),
                    sources=["upload"],
                    height=315,
                    label="Source recording",
                )
                adaptive = gr.Checkbox(
                    value=DEFAULTS.adapt_patches,
                    label="Adapt patches to stretch",
                    info="Turn off and run again to compare fixed patches. Both use frame 0.",
                )
                run = gr.Button("Map extension", variant="primary")
                overview = gr.Markdown()
                frame = gr.Slider(0, 1, step=1, value=0, label="Frame", interactive=False)
                with gr.Row():
                    last = gr.Button("Last reading", interactive=False)
                    first = gr.Button("First withheld", interactive=False)
                gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample")
            with gr.Column(scale=4):
                note = gr.Markdown()
                review = gr.Image(
                    label="Current measurement", show_label=False, interactive=False, format="png"
                )
                gr.Markdown(
                    "Use the frame slider to inspect a different image. "
                    "Grey cells have lost support. Compare the dots with the texture below."
                )
                specimen = gr.Image(
                    label="Same frame without marks", interactive=False, format="png"
                )
        annotated = gr.Video(label="Full replay", interactive=False)
        files = gr.File(
            label="Summary, frame readings, local cell values and specimen page",
            file_count="multiple",
            interactive=False,
        )
        gr.Markdown(
            "## The specimen page\n"
            "Place gauges after the test and go through the bands. The same page is in the files "
            "as `..._specimen.html`: there it also keeps what you place and type."
        )
        page = gr.HTML()
        results = [state, overview, frame, last, first, review, specimen, note, annotated, files]
        results.append(page)
        video.change(reset, outputs=results)
        adaptive.change(reset, outputs=results)
        run.click(analyse, inputs=[video, adaptive], outputs=results, api_name="map_extension")
        frame.input(inspect, [state, frame], [review, specimen, note], api_name="inspect_extension")
        for button, key in [(last, "last_reported"), (first, "first_withheld")]:
            button.click(lambda s, k=key: jump(s, k), state, [frame, review, specimen, note])
    return demo


if __name__ == "__main__":
    launch(build_demo())
