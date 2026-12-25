"""Gradio demo: draw zones (as YAML/JSON text) over a video, get the annotated video, per-zone
occupancy, visitors and dwell times, and the visit log, where a person corrects the visits.
A second tab keeps a record per person at each table and shows the table manager page.

    python projects/zone-dwell-time/app.py

Zones belong to a camera view, so the app starts on the bundled sample with the zones of
``config.yaml``; upload another video and edit the zones to analyse your own footage. The second
tab does the same with ``config-tables.yaml``.
"""

from __future__ import annotations

import filecmp
from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
import yaml
from pipeline import (
    ZoneDwellConfig,
    ZoneDwellPipeline,
    draw_zones,
    parse_zones,
    zones_to_yaml,
)
from pydantic import ValidationError
from tables_page import TablesConfig

from core.app import launch, page_frame, preview_frame, result_outputs, run_upload, to_rgb
from core.config import PolygonConfig, load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", ZoneDwellConfig)
DEFAULT_ZONES = zones_to_yaml(DEFAULTS.zones)
TABLES = load_config(HERE / "config-tables.yaml", ZoneDwellConfig)
TABLES_VIEW = yaml.safe_dump(
    {"zones": [zone.model_dump(mode="json", exclude={"units"}) for zone in TABLES.zones],
     "seats": TABLES.tables.seats,
     "clock": [point.model_dump() for point in TABLES.tables.clock],
     "title": TABLES.tables.page.title}, sort_keys=False, default_flow_style=None, width=88)
MODELS = ["yolo26n-seg.pt", "yolo26s-seg.pt", "yolo26m-seg.pt"]
VISIT_COLUMNS = ["tracker_id", "zone", "enter_time", "exit_time", "dwell_seconds",
                 "in_progress_at_end"]


@lru_cache(maxsize=2)
def get_segmenter(weights: str, confidence: float) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(
        DEFAULTS.model.model_copy(update={"weights": weights, "confidence": confidence})
    )


def read_zones(text: str) -> list[PolygonConfig]:
    """Parse the zones box, turning any mistake into a message for the user."""
    try:
        return parse_zones(text or "")
    except (ValueError, ValidationError) as error:
        raise gr.Error(f"Zones: {error}") from None


def preview(video: str | None, zones_text: str):
    """First frame of the video with the zones drawn on it."""
    if not video:
        return None
    zones = read_zones(zones_text)
    frame = preview_frame(video)
    height, width = frame.shape[:2]
    draw_zones(frame, [zone.to_pixels(width, height) for zone in zones],
               [zone.name for zone in zones])
    return to_rgb(frame)


def analyse(video: str | None, zones_text: str, grace: float, min_dwell: float,
            confidence: float, weights: str, max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    zones = read_zones(zones_text)
    dwell = DEFAULTS.dwell.model_copy(update={"grace_seconds": grace,
                                              "min_dwell_seconds": min_dwell})
    config = DEFAULTS.model_copy(update={"zones": zones, "dwell": dwell})
    if config.page and not filecmp.cmp(video, DEFAULTS.source, shallow=False):
        config = config.model_copy(  # the note is about the sample
            update={"page": config.page.model_copy(update={"note": ""})})
    progress(0, desc="Loading model")
    pipeline = ZoneDwellPipeline(config, segmenter=get_segmenter(weights, confidence))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    visits = pd.DataFrame(result.summary["visits"], columns=VISIT_COLUMNS)
    log = page_frame(result.extras["logbook"], "Visit log") if config.page else ""
    return (*result_outputs(result), visits, log)


def read_tables(text: str, video: str) -> ZoneDwellConfig:
    """Parse the second tab's camera view, turning any mistake into a message for the user."""
    try:
        view = yaml.safe_load(text or "")
        if not isinstance(view, dict) or set(view) - {"zones", "seats", "clock", "title"}:
            raise ValueError("expected zones, seats, clock and title")
        base = TABLES.tables
        same = filecmp.cmp(video, TABLES.source, shallow=False)
        tables = TablesConfig.model_validate({
            **base.model_dump(), "seats": view.get("seats"),
            "clock": view.get("clock") or [{}],
            "page": {**base.page.model_dump(), "title": str(view.get("title") or ""),
                     "note": base.page.note if same else ""}})  # the note is about the sample
        return ZoneDwellConfig.model_validate({
            **TABLES.model_dump(), "tables": tables,
            "zones": parse_zones(yaml.safe_dump(view.get("zones") or []))})
    except (ValueError, ValidationError, yaml.YAMLError) as error:
        raise gr.Error(f"Camera view: {error}") from None


def follow(video: str | None, view_text: str, weights: str, max_seconds: float,
           progress=gr.Progress()):
    """One record per person at a table; the result is the operator's page, in a frame."""
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    config = read_tables(view_text, video)
    progress(0, desc="Loading model")
    pipeline = ZoneDwellPipeline(
        config, segmenter=get_segmenter(weights, TABLES.model.confidence))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    video_path, table, files = result_outputs(result)
    return page_frame(result.extras["tables"], "Table manager"), table, files, video_path


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - zone dwell time") as demo:
        with gr.Tab("Time the visits"):
            visits_tab(demo)
        with gr.Tab("Manage the tables"):
            tables_tab()
    return demo


def tables_tab() -> None:
    gr.Markdown(
        "# Table manager\n"
        "For a room where people sit for a long time while others walk past them: a cafe, a "
        "library, a waiting room. Every person at a table gets a record (sat down, left, how "
        "long), and the page below shows which table is free, each stay and the whole hour. "
        "The sample is an hour long: with a GPU it takes several minutes, so start with a part "
        "of it. Your answers and notes are kept when you open the downloaded `..._tables.html` "
        "in a browser, not here."
    )
    with gr.Row():
        with gr.Column():
            video = gr.Video(value=str(TABLES.source), label="Input video", sources=["upload"])
            weights = gr.Dropdown(MODELS, value=TABLES.model.weights, label="Model")
            max_seconds = gr.Slider(0, 3600, value=600, step=60,
                                    label="Process at most (seconds, 0 = whole video)")
        view_text = gr.Code(
            value=TABLES_VIEW, language="yaml", lines=12, max_lines=20,
            label="Camera view - the floor under each table as fractions of the frame, seats, "
                  "time of day, title")
    run = gr.Button("Follow the guests", variant="primary")
    page = gr.HTML()
    table = gr.Dataframe(label="Stays", interactive=False)
    with gr.Row():
        files = gr.File(label="Result files (the page, CSV, JSON)", interactive=False)
        result_video = gr.Video(label="Annotated result", interactive=False)
    run.click(follow, inputs=[video, view_text, weights, max_seconds],
              outputs=[page, table, files, result_video], api_name="follow")


def visits_tab(demo: gr.Blocks) -> None:
    dwell = DEFAULTS.dwell
    gr.Markdown(
        "# Zone dwell time\n"
        "Instance segmentation (YOLO-seg) + ByteTrack + named floor zones. A person is in a "
        "zone when their **feet** (the bottom-centre of their box) are inside it. For each "
        "zone you get the live occupancy, the number of distinct visitors and how long each "
        "visit lasted. The sample and its zones are loaded; upload another video and redraw "
        "the zones for your own camera."
    )
    with gr.Row():
        with gr.Column():
            video = gr.Video(value=str(DEFAULTS.source), label="Input video",
                             sources=["upload"])
            zones_text = gr.Code(
                value=DEFAULT_ZONES, language="yaml", lines=8,
                label="Zones - YAML or JSON; points are fractions of the frame "
                      "(x right, y down), at least 3 per zone",
            )
            with gr.Row():
                show = gr.Button("Preview zones")
                reset = gr.Button("Restore the sample's zones")
            zone_preview = gr.Image(label="Zones on the first frame", interactive=False)
            with gr.Row():
                grace = gr.Slider(0, 5, value=dwell.grace_seconds, step=0.25,
                                  label="Grace period (s) - shorter gaps do not split a visit")
                min_dwell = gr.Slider(0, 10, value=dwell.min_dwell_seconds, step=0.25,
                                      label="Minimum dwell (s) - shorter stays are ignored")
            with gr.Row():
                confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                       step=0.05, label="Confidence threshold")
                weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
            max_seconds = gr.Slider(0, 120, value=30, step=5,
                                    label="Process at most (seconds, 0 = whole video)")
            run = gr.Button("Measure dwell time", variant="primary")
        with gr.Column():
            result_video = gr.Video(label="Annotated result", interactive=False)
            table = gr.Dataframe(label="Per-zone statistics", interactive=False)
            visits = gr.Dataframe(label="Visits (times in seconds from the start)",
                                  interactive=False)
            files = gr.File(label="Summary files (JSON, CSV, log)", interactive=False)

    gr.Markdown("## The visit log\nThe same page is in the summary files as "
                "`..._logbook.html`: there it also keeps the answers.")
    log = gr.HTML()

    gr.Examples(examples=[[str(DEFAULTS.source), DEFAULT_ZONES]],
                inputs=[video, zones_text], label="Sample video and its zones")

    preview_io = {"fn": preview, "inputs": [video, zones_text], "outputs": zone_preview,
                  "show_progress": "hidden"}
    show.click(**preview_io, api_name="preview")
    for trigger in (video.change, zones_text.blur):
        trigger(**preview_io, api_visibility="private")
    reset.click(lambda: DEFAULT_ZONES, outputs=zones_text,
                api_visibility="private").then(**preview_io, api_visibility="private")
    demo.load(**preview_io, api_visibility="private")
    run.click(analyse,
              inputs=[video, zones_text, grace, min_dwell, confidence, weights, max_seconds],
              outputs=[result_video, table, files, visits, log], api_name="analyse")


if __name__ == "__main__":
    launch(build_demo())
