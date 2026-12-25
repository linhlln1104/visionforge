"""Gradio demo: motorbike riders without a helmet, each bike judged once, violations as events.

    python projects/helmet-check/app.py
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import classifier as helmet_classifier
import gradio as gr
import pandas as pd
from pipeline import HelmetCheckPipeline, HelmetConfig, detector_config

from core.app import desk_frame, desk_place, event_gallery, launch, run_upload
from core.config import load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", HelmetConfig)
BIKE_COLUMNS = ["bike", "shot", "first_s", "status", "riders", "seats", "no_votes", "readings",
                "riders_seen", "judged_s", "judged_by"]


@lru_cache(maxsize=2)
def detector(confidence: float) -> Segmenter:
    """Build (and keep) the people/bike model so repeated runs do not reload the weights."""
    return build_segmenter(DEFAULTS.model.model_copy(update={"confidence": confidence}))


@lru_cache(maxsize=1)
def helmet_model():
    return helmet_classifier.load(DEFAULTS.classifier.weights, DEFAULTS.classifier.sha256,
                                  DEFAULTS.classifier.threads)


def analyse(video: str | None, share: float, min_readings: int, min_box: float, blur: bool,
            scene_cuts: bool, confidence: float, max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    judge = DEFAULTS.judge.model_copy(update={
        "no_helmet_share": share, "min_readings": int(min_readings),
        "max_readings": max(int(min_readings), DEFAULTS.judge.max_readings),
        "min_box_px": min_box})
    config = DEFAULTS.model_copy(update={
        "model": DEFAULTS.model.model_copy(update={"confidence": confidence}),
        "judge": judge,
        "privacy": DEFAULTS.privacy.model_copy(update={"blur_faces": blur}),
        "scene_cut": DEFAULTS.scene_cut.model_copy(update={"enabled": scene_cuts}),
    })
    progress(0, desc="Loading models")
    pipeline = HelmetCheckPipeline(config, segmenter=detector(detector_config(config).confidence),
                                   classifier=helmet_model())
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    s = result.summary
    share_pct = s["compliance_pct"]
    headline = (f"**{s['bikes_judged']} bikes judged, {s['violations']} with a rider without a "
                f"helmet ({s['riders_no_helmet']} of {s['riders']} riders); compliance "
                + ("-" if share_pct is None else f"{share_pct} %") + ".** "
                + f"{s['bikes_not_judged']} bikes left before they could be judged. "
                + ("Scene cuts at " + ", ".join(f"{t:.1f} s" for t in s["scene_cuts_s"]) + "."
                   if s["scene_cuts_s"] else "No scene cut.")
                + " Every violation needs a human check.")
    bikes = pd.DataFrame(s["bikes"], columns=list(s["bikes"][0]) if s["bikes"] else None)
    bikes = bikes[[c for c in BIKE_COLUMNS if c in bikes.columns]]
    timeline = pd.read_csv(result.extras["timeline"])
    timeline = timeline[pd.to_numeric(timeline["compliance_pct_so_far"],
                                      errors="coerce").notna()]
    timeline = timeline.astype({"compliance_pct_so_far": float})
    files = [result.summary_path, result.table_path,
             *(path for path in result.extras.values() if path.is_file())]
    return (str(result.video_path), headline, pd.DataFrame(result.table), bikes,
            str(result.extras["sheet"]), event_gallery(result), timeline,
            [str(path) for path in files], desk_frame(result))


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - helmet check") as demo:
        gr.Markdown(
            "# Helmet check: motorbike riders without a helmet\n"
            "People and motorbikes are segmented (YOLO-seg); bikes are tracked (ByteTrack, "
            "reset at scene cuts) and each person is put on the bike they ride. About 8 times "
            "a second (at most 10 times) a crop of the bike and its riders goes to a helmet "
            "classifier (ConvNeXt-Tiny trained on Myanmar roadside CCTV, CC BY 4.0) that reads "
            "every seat. Each bike is **judged once**: a rider is 'no helmet' when at least the "
            "chosen share of the bike's readings say so. Faces are blurred below the helmet "
            "line. A demo: the classifier always answers helmet or no helmet, even for a head "
            "it cannot see, so **every violation needs a human check**. Nobody is identified "
            "and no plate is read."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(value=str(DEFAULTS.source), label="Input video",
                                 sources=["upload"])
                share = gr.Slider(0.2, 1.0, value=DEFAULTS.judge.no_helmet_share, step=0.05,
                                  label="Share of a bike's readings that must say 'no helmet'")
                with gr.Row():
                    min_readings = gr.Slider(2, 10, value=DEFAULTS.judge.min_readings, step=1,
                                             label="Readings before a bike is judged")
                    min_box = gr.Slider(50, 300, value=DEFAULTS.judge.min_box_px, step=10,
                                        label="Smallest bike + riders height read (px)")
                with gr.Row():
                    blur = gr.Checkbox(value=DEFAULTS.privacy.blur_faces,
                                       label="Blur faces")
                    scene_cuts = gr.Checkbox(value=DEFAULTS.scene_cut.enabled,
                                             label="Reset tracking at scene cuts")
                confidence = gr.Slider(0.1, 0.9, value=DEFAULTS.model.confidence, step=0.05,
                                       label="Detection confidence")
                max_seconds = gr.Slider(0, 120, value=40, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Check helmets", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                headline = gr.Markdown()
                shots = gr.Dataframe(label="Per shot", interactive=False)
                bikes = gr.Dataframe(label="Every bike read: verdict, seats (H helmet, "
                                           "N no helmet), 'no' votes, readings",
                                     interactive=False)
                sheet = gr.Image(label="Violations (faces blurred)", interactive=False)
                snapshots = gr.Gallery(label="Event snapshots", columns=3, height="auto")
                timeline = gr.LinePlot(x="time_s", y="compliance_pct_so_far",
                                       label="Compliance so far (% of judged bikes)",
                                       y_lim=[0, 100])
                files = gr.File(label="Result files (JSON, CSV, events, PNG)",
                                interactive=False)

        desk = desk_place()

        gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample")
        run.click(analyse,
                  inputs=[video, share, min_readings, min_box, blur, scene_cuts, confidence,
                          max_seconds],
                  outputs=[result_video, headline, shots, bikes, sheet, snapshots, timeline,
                           files, desk],
                  api_name="analyse")
    return demo


if __name__ == "__main__":
    launch(build_demo())
