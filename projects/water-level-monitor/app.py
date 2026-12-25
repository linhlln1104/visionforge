"""Click two known levels on a staff, or run the bundled time lapse."""

from pathlib import Path

import cv2
import gradio as gr
import pandas as pd
import yaml
from logic import TOP
from pipeline import Gauge, WaterConfig, WaterLevelPipeline

from core.app import launch, page_frame, preview_frame, run_upload, to_rgb
from core.config import load_config

DEFAULTS = load_config(Path(__file__).with_name("config.yaml"), WaterConfig)
SAMPLE = "Bundled time lapse"
OWN = "Calibrate my video"


def preview(video):
    if not video:
        raise gr.Error("Choose your video first.")
    frame = preview_frame(video)
    return to_rgb(frame), [], "Click the centre of the upper mark.", ""


def pick_mark(video, points, evt: gr.SelectData):
    if not video or not isinstance(evt.index, (list, tuple)):
        raise gr.Error("Show the first frame before choosing a mark.")
    frame = preview_frame(video)
    selected = [] if len(points) == 2 else list(points)
    selected.append(tuple(int(v) for v in evt.index[:2]))
    for i, (x, y) in enumerate(selected):
        cv2.circle(frame, (x, y), 6, (0, 200, 255), 2)
        cv2.putText(frame, str(i + 1), (x + 12, y + 4), 0, 0.65, (0, 200, 255), 2)
    note = (
        "Click the lower mark." if len(selected) == 1 else "Set the values, then preview the band."
    )
    return to_rgb(frame), selected, f"{selected} · {note}", ""


def calibrated(video, points, upper, lower, width, dry=None, limit_cm=None):
    if not video or len(points) != 2:
        raise gr.Error("Choose two marks on the first frame, upper first.")
    try:
        return WaterConfig(
            source=Path(video),
            output_dir=DEFAULTS.output_dir,
            page=DEFAULTS.page and DEFAULTS.page.model_copy(update={"note": ""}),
            dry_reference=Path(dry) if dry else None,
            dry_to_cm=limit_cm if dry else None,
            gauge=Gauge(
                start=points[0],
                end=points[1],
                units="pixel",
                upper_cm=upper,
                lower_cm=lower,
                width_px=width,
            ),
        )
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc


def band(video, points, upper, lower, width, dry=None, limit_cm=None):
    config = calibrated(video, points, upper, lower, width, dry, limit_cm)
    frame = preview_frame(video)
    try:
        reader = config.reader(frame.shape[1], frame.shape[0])
        staff = reader.staff
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    a, b, c, d = staff.anchor()
    cv2.rectangle(frame, (a, b), (c, d), (0, 180, 255), 2)
    bottom = (staff.upper_cm - reader.low_cm) / (staff.upper_cm - staff.lower_cm)
    for sign in (-1, 1):
        x, y = staff.point(TOP)
        x1, y1 = staff.point(bottom)
        shift = sign * staff.width // 2
        cv2.line(frame, (x + shift, y), (x1 + shift, y1), (190, 226, 66), 2)
    for fraction in (TOP, bottom):
        x, y = staff.point(fraction)
        cv2.line(frame, (x - staff.width // 2, y), (x + staff.width // 2, y), (190, 226, 66), 2)
    note = (
        f"Teal band covers **{reader.low_cm:.1f} to {staff.level(TOP):.1f} cm**. "
        "The orange patch should be dry and have clear markings."
    )
    settings = {
        "sample": False,
        "dry_reference": "my_dry_photo.png" if dry else None,
        "dry_to_cm": config.dry_to_cm,
        "gauge": config.gauge.model_dump(mode="json"),
    }
    if dry:
        note += " Set the path to the original dry photo in the YAML before using the CLI."
    else:
        note += " Without a reference every estimate needs review."
    return to_rgb(frame), note, yaml.safe_dump(settings, sort_keys=False)


def analyse(
    video, mode, points, upper, lower, width, limit, dry=None, limit_cm=None, progress=gr.Progress()
):
    if not video:
        raise gr.Error("Choose the time lapse or your own video.")
    config = (
        DEFAULTS.model_copy(update={"source": Path(video)})
        if mode == SAMPLE
        else calibrated(video, points, upper, lower, width, dry, limit_cm)
    )
    pipe = WaterLevelPipeline(config)
    try:
        result = run_upload(pipe, video, max_seconds=limit, progress=progress)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    s = result.summary
    note = (
        f"**{s['strong']} strong**, **{s['review']} to review**, {s['missing']} missing. "
        f"The sheet shows the first {s['review_frames']} frames. "
        "Teal means the methods agree. Check amber readings first. "
        "Confidence labels describe image evidence. They are not probabilities."
    )
    if config.dry_reference is None:
        note = "**Contrast only. No dry reference. Reflections may look like the staff.** " + note
    files = [result.summary_path, result.table_path, *result.extras.values()]
    return (
        str(result.video_path),
        note,
        str(result.extras["chart"]),
        str(result.extras["review"]),
        pd.DataFrame(pipe.rows),
        [str(p) for p in files],
        page_frame(result.extras["logbook"], "Water level logbook")
        if "logbook" in result.extras else "",
    )


def build_demo():
    with gr.Blocks(title="visionforge - water level monitor") as demo:
        gr.Markdown(
            "# Water level monitor\n"
            "Read one fixed staff gauge. The sample covers 2 July 2023 in 32 photos "
            "taken half an hour apart. The plot leaves gaps for missing estimates. "
            "This demo needs visual review and does not issue warnings."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(
                    value=str(DEFAULTS.source), sources=["upload"], label="Input video"
                )
                gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample")
                mode = gr.Radio([SAMPLE, OWN], value=SAMPLE, label="Calibration")
                points = gr.State([])
                with gr.Accordion("Set two marks for your own video", open=False):
                    gr.Markdown(
                        "Choose **Calibrate my video**. Click two known heights on the "
                        "staff centreline, **higher first**. Select a tall span with "
                        "a dry upper half. Click again to start over."
                    )
                    show = gr.Button("Show first frame and clear marks")
                    still = gr.Image(interactive=False, type="numpy", label="Click two known marks")
                    tip = gr.Markdown()
                    with gr.Row():
                        upper = gr.Number(value=200, label="Upper mark (cm)")
                        lower = gr.Number(value=100, label="Lower mark (cm)")
                        width = gr.Number(value=44, precision=0, label="Inner width (px)")
                    gr.Markdown(
                        "For reflection handling add a low-water photo from the same "
                        "camera, resolution and angle. Set the lowest clearly dry mark. "
                        "Without a photo the app uses contrast alone."
                    )
                    dry = gr.Image(
                        type="filepath",
                        format="png",
                        sources=["upload"],
                        label="Low-water reference (optional)",
                    )
                    limit_cm = gr.Number(
                        value=None, label="Lowest dry mark in photo (cm, blank if fully dry)"
                    )
                    check = gr.Button("Preview readable band")
                    settings = gr.Code(label="Copy into config.yaml", language="yaml")
                limit = gr.Slider(0, 120, value=30, step=1, label="Seconds to process (0 = all)")
                run = gr.Button("Read water level", variant="primary")
            with gr.Column():
                annotated = gr.Video(interactive=False, label="Waterline estimates")
                note = gr.Markdown()
                chart = gr.Image(interactive=False, label="Level over time")
                review = gr.Image(interactive=False, label="Check each waterline")
                files = gr.File(label="Download results", interactive=False)
        table = gr.Dataframe(interactive=False, label="Per-frame readings")
        gr.Markdown(
            "## The logbook\nThe same page is in the result files as `..._logbook.html`: "
            "there it also keeps the answers."
        )
        page = gr.HTML()
        video.change(lambda: (None, [], "", ""), outputs=[still, points, tip, settings])
        show.click(preview, [video], [still, points, tip, settings])
        still.select(pick_mark, [video, points], [still, points, tip, settings])
        check.click(
            band, [video, points, upper, lower, width, dry, limit_cm], [still, tip, settings]
        )
        run.click(
            analyse,
            [video, mode, points, upper, lower, width, limit, dry, limit_cm],
            [annotated, note, chart, review, table, files, page],
            api_name="read_staff",
        )
    return demo


if __name__ == "__main__":
    launch(build_demo())
