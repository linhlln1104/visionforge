"""Gradio demo: read analog dial gauges in a video, log them and raise alarms. No model.

    python projects/gauge-reading/app.py

On the bundled dashboard clip the gauges of ``config.yaml`` are read. For your own video,
find the dial (Hough circles with a protractor of clock angles), type its centre, radius and
two calibration marks, and optionally an alarm.
"""

from __future__ import annotations

import filecmp
from pathlib import Path

import gradio as gr
import pandas as pd
from find_dial import dial_yaml, draw_protractor, median_still
from logic import Dial, find_dials
from pipeline import EVENT_COLUMNS, GaugeReadingConfig, GaugeReadingPipeline

from core.app import launch, page_frame, run_upload, to_rgb
from core.config import load_config

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", GaugeReadingConfig)
MODES = ["the sample's gauges (config.yaml; bundled sample only)", "one gauge, set below"]
COLOURS = [(255, 200, 0), (0, 160, 255), (0, 220, 120), (255, 0, 255), (0, 255, 255)]


def is_bundled_sample(video: str | None) -> bool:
    """Whether ``video`` is the config's sample (Gradio serves it from a copy: compare bytes)."""
    if not video or not Path(video).is_file():
        return False
    return filecmp.cmp(video, DEFAULTS.source, shallow=False)


def find_circles(video: str | None, sensitivity: float):
    if not video:
        raise gr.Error("Upload a video first.")
    still = median_still(Path(video), count=9)
    height, width = still.shape[:2]
    image = still.copy()
    found = find_dials(still, sensitivity=sensitivity)
    lines = []
    for number, (cx, cy, r) in enumerate(found, start=1):
        draw_protractor(image, Dial(cx, cy, r), COLOURS[(number - 1) % len(COLOURS)],
                        f"#{number}")
        lines.append(f"#{number}: centre x {cx:.0f}, y {cy:.0f}, radius {r:.0f} px")
    note = ("\n".join(lines) + "\n\nA circle is often the bezel, not the tick circle: shrink "
            "the radius until it runs through the tick ends. Read the clock angles of two "
            "numbered marks off the protractor.") if found else \
        "No circle found: lower the sensitivity, or type the circle yourself."
    first = found[0] if found else (width / 2, height / 2, min(width, height) / 4)
    return (to_rgb(image), note, round(first[0]), round(first[1]), round(first[2]),
            dial_yaml(Dial(*first), width, height))


def one_gauge(cx: float, cy: float, radius: float, polarity: str, unit: str,
              angle1: float, value1: float, angle2: float, value2: float, direction: str,
              alarm_kind: str, level: float, clear: float, hold: float) -> dict:
    """The ``gauges:`` entry of one gauge set in the app (pixel units)."""
    if not radius or radius <= 0:
        raise gr.Error("Set the radius of the tick circle (pixels).")
    alarms = []
    if alarm_kind in ("above", "below"):
        alarms.append({"name": f"{alarm_kind} {level:g}", alarm_kind: level,
                       "clear": clear if clear else None, "hold_seconds": hold})
    return {
        "name": "gauge", "unit": unit,
        "dial": {"start": [cx, cy], "end": [cx, cy - radius], "units": "pixel"},
        "needle": {"polarity": polarity},
        "calibration": [{"angle": angle1 % 360, "value": value1},
                        {"angle": angle2 % 360, "value": value2}],
        "direction": direction, "decimals": 1, "alarms": alarms,
    }


def analyse(video: str | None, mode: str, max_seconds: float, *values,
            progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video or click the sample first.")
    data = DEFAULTS.model_dump(mode="json")
    if mode == MODES[0]:
        if not is_bundled_sample(video):
            raise gr.Error("The config's gauges were placed on the bundled sample. For another "
                           "video choose 'one gauge' and set its dial.")
    else:
        data["gauges"] = [one_gauge(*values)]
    try:
        config = GaugeReadingConfig.model_validate(data)
    except ValueError as error:
        raise gr.Error(f"Invalid settings: {error}") from error
    if config.page and not is_bundled_sample(video):
        config.page.note = ""  # it is about the sample
    pipeline = GaugeReadingPipeline(config)
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    events = pipeline.event_rows()
    summary = result.summary
    note = [f"{len(events)} alarm event(s) in {summary['duration_s']:.1f} s of video; reading "
            f"cost {summary['analysis_ms_per_frame']['mean']:.1f} ms per frame (no model, CPU)."]
    for name, gauge in summary["gauges"].items():
        st = gauge["readings"]
        note.append(f"**{name}**: {st['confident']} of {st['frames']} frames read with "
                    f"confidence; {st['min']} to {st['max']} {gauge['unit']}, median "
                    f"confidence {gauge['confidence']['median']}.")
    files = [result.summary_path, result.table_path, *result.extras.values()]
    return (str(result.video_path), "\n\n".join(note), pd.DataFrame(result.table),
            pd.DataFrame(events, columns=list(EVENT_COLUMNS)), str(result.extras["chart"]),
            [str(path) for path in files],
            page_frame(result.extras["logbook"], "Gauge log") if config.page else "")


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - gauge reading") as demo:
        gr.Markdown(
            "# Gauge reading: analog dials to numbers\n"
            "No neural network: the needle's angle is found in a ring around the dial centre, "
            "a straight line is fitted to the needle, and the value is read where that line "
            "crosses the tick circle, through a calibration of two (or more) marks. The "
            "readings become a time series with alarms (threshold, hysteresis, hold time).")
        with gr.Row():
            with gr.Column():
                video = gr.Video(value=str(DEFAULTS.source), label="Input video",
                                 sources=["upload"])
                gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video],
                            label="Sample: a car dashboard, tachometer and speedometer")
                mode = gr.Radio(MODES, value=MODES[0], label="Gauges")
                with gr.Accordion("One gauge (for your own video)", open=False):
                    with gr.Row():
                        sensitivity = gr.Slider(10, 80, value=30, step=1,
                                                label="Circle sensitivity (lower finds more)")
                        find = gr.Button("Find dial circles")
                    still = gr.Image(label="Circles found, with clock angles",
                                     interactive=False)
                    found_note = gr.Markdown()
                    found_yaml = gr.Code(label="dial: block for config.yaml", language="yaml")
                    with gr.Row():
                        cx = gr.Number(640, label="centre x (px)")
                        cy = gr.Number(360, label="centre y (px)")
                        radius = gr.Number(150, label="tick circle radius (px)")
                    with gr.Row():
                        polarity = gr.Radio(["bright", "dark"], value="bright",
                                            label="needle: bright on dark / dark on light")
                        unit = gr.Textbox("", label="unit")
                        direction = gr.Radio(["clockwise", "counterclockwise"],
                                             value="clockwise", label="values grow")
                    with gr.Row():
                        angle1 = gr.Number(225, label="mark 1: clock angle")
                        value1 = gr.Number(0, label="mark 1: value")
                        angle2 = gr.Number(135, label="mark 2: clock angle")
                        value2 = gr.Number(100, label="mark 2: value")
                    with gr.Row():
                        alarm_kind = gr.Radio(["none", "above", "below"], value="none",
                                              label="alarm")
                        level = gr.Number(80, label="level")
                        clear = gr.Number(0, label="clear level (0 = same)")
                        hold = gr.Number(0.5, label="hold (s)")
                max_seconds = gr.Slider(0, 60, value=30, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Read the gauges", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                note = gr.Markdown()
                table = gr.Dataframe(label="Gauges", interactive=False)
                events = gr.Dataframe(label="Alarm events", interactive=False)
                chart = gr.Image(label="Readings over time", interactive=False)
                files = gr.File(label="Result files (JSON, CSV, PNG, gauge log)",
                                interactive=False)
        gr.Markdown("## The gauge log\nThe same page is in the files as `..._logbook.html`: "
                    "there it also keeps the answers.")
        log = gr.HTML()
        find.click(find_circles, inputs=[video, sensitivity],
                   outputs=[still, found_note, cx, cy, radius, found_yaml])
        gauge_inputs = [cx, cy, radius, polarity, unit, angle1, value1, angle2, value2,
                        direction, alarm_kind, level, clear, hold]
        run.click(analyse, inputs=[video, mode, max_seconds, *gauge_inputs],
                  outputs=[result_video, note, table, events, chart, files, log],
                  api_name="analyse")
    return demo


if __name__ == "__main__":
    launch(build_demo())
