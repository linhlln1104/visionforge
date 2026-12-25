"""Click two corners on the first frame to measure a small horizontal oscillation."""

from __future__ import annotations

from pathlib import Path

import cv2
import gradio as gr
from logic import order_box
from pipeline import MotionConfig, MotionMagnificationPipeline

from core.app import launch, page_frame, preview_frame, result_outputs, run_upload, to_rgb
from core.config import load_config

DEFAULTS = load_config(Path(__file__).with_name("config.yaml"), MotionConfig)


def source_path(upload):
    # A file upload preserves timing. Always read the sample itself for the default.
    return str(upload or DEFAULTS.source)


def mark(frame, corners):
    image = frame.copy()
    if len(corners) == 4:
        x0, y0, x1, y1 = corners
        cv2.rectangle(image, (x0 - 1, y0 - 1), (x1 + 1, y1 + 1), (42, 242, 178), 1)
        cv2.circle(image, ((x0 + x1) // 2, (y0 + y1) // 2),
                   max(x1 - x0, y1 - y0) // 2 + 8, (42, 242, 178), 1, cv2.LINE_AA)
        patch = frame[y0:y1 + 1, x0:x1 + 1]
        scale = min(320 / patch.shape[1], 180 / patch.shape[0])
        enlarged = cv2.resize(patch, (max(1, round(patch.shape[1] * scale)),
                                      max(1, round(patch.shape[0] * scale))))
        tip = "Selected pixels  `--roi " + " ".join(map(str, corners)) + "`"
        return image, enlarged, corners, tip
    if corners:
        cv2.drawMarker(image, corners, (42, 242, 178), cv2.MARKER_CROSS, 15, 2)
        return image, None, corners, "Click the opposite corner."
    return image, None, (), "Click two opposite corners around the moving detail."


def first_frame(upload):
    frame = to_rgb(preview_frame(source_path(upload)))
    corners = () if upload else DEFAULTS.pixels(frame.shape[1], frame.shape[0])
    return (frame, *mark(frame, corners))


def select_corner(frame, corners, event: gr.SelectData):
    xy = tuple(int(i) for i in event.index[:2])
    if len(corners) == 2:
        try:
            xy = order_box((*corners, *xy), frame.shape[1], frame.shape[0])
        except ValueError as error:
            raise gr.Error(str(error)) from error
    return mark(frame, xy)


def analyse(upload, corners, low, high, gain, progress=gr.Progress()):
    if len(corners) != 4:
        raise gr.Error("Click both corners of the detail first.")
    page = DEFAULTS.page.for_other_video() if upload and DEFAULTS.page else DEFAULTS.page
    try:
        cfg = MotionConfig(source=source_path(upload), output_dir=DEFAULTS.output_dir,
                           roi=corners, units="pixel", gain=gain, low_hz=low, high_hz=high,
                           page=page)
        result = run_upload(MotionMagnificationPipeline(cfg), cfg.source, progress=progress)
    except ValueError as error:
        raise gr.Error(str(error)) from error
    note = result.summary["warning"]
    if result.summary["small_signal_confirmed"]:
        note = ("**Small motion.** Both halves agree on phase and amplitude within the "
                "configured tolerances.\n\n" + note)
    return (*result_outputs(result), str(result.extras["charts"]), note,
            page_frame(result.extras["measuring point"], "Measuring point") if page else "")


def build_demo() -> gr.Blocks:
    frame, selected, zoom, points, status = first_frame(None)
    with gr.Blocks(title="visionforge - motion magnification") as demo:
        gr.Markdown(
            "# Motion magnification\n"
            "The sample follows a tiny bright wire on a pendulum clock. **Measure** uses "
            "the original timestamps. To try your own short video, use a fixed camera and "
            "click **two opposite corners** around a bright detail moving horizontally. "
            "Include dark margins throughout the swing.\n\n"
            "**Aliasing.** At 30 fps a 24 Hz signal can look like 6 Hz. A narrower search "
            "band cannot prevent this. Record again at a higher frame rate to check."
        )
        original, corners = gr.State(frame), gr.State(points)
        with gr.Row():
            with gr.Column(scale=2):
                upload = gr.File(file_types=["video"], type="filepath",
                                 label="Upload a recording, or leave empty for the clock")
                view = gr.Image(selected, label="First frame", interactive=False,
                                type="numpy", format="png")
                tip = gr.Markdown(status)
            with gr.Column():
                detail = gr.Image(zoom, label="Selected detail", interactive=False,
                                  type="numpy", format="png", height=190)
                reset = gr.Button("Reset selection")
                low = gr.Number(DEFAULTS.low_hz, label="Lowest frequency (Hz)")
                high = gr.Number(DEFAULTS.high_hz, label="Highest frequency (Hz)")
                gain = gr.Slider(1, 20, step=0.5, value=DEFAULTS.gain,
                                 label="Motion gain, limited to keep the centre in view")
                run = gr.Button("Measure", variant="primary")
        warning = gr.Markdown()
        output = gr.Video(label="Input and amplified motion")
        table = gr.Dataframe(label="Whole recording", interactive=False)
        chart = gr.Image(label="Position and spectrum", interactive=False)
        files = gr.File(label="Download measurements", file_count="multiple")
        gr.Markdown("## The measuring point\nBoth views in step, the speed of the machine next to "
                    "the peak, and a record to compare with a later take. The same page is in the "
                    "files as `..._point.html`: there it also keeps what you type.")
        page = gr.HTML()
        for trigger in (upload.change, reset.click):
            trigger(first_frame, upload, [original, view, detail, corners, tip])
        view.select(select_corner, [original, corners], [view, detail, corners, tip])
        run.click(analyse, [upload, corners, low, high, gain],
                  [output, table, files, chart, warning, page])
    return demo


if __name__ == "__main__":
    launch(build_demo())
