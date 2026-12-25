"""Gradio demo: upload a top-down drone video, get the stitched map with the camera path and
the vehicles on it, the comparison with a SIFT baseline, the inlier chart and the video.

    python projects/drone-mosaic/app.py
"""

from __future__ import annotations

import filecmp
from functools import lru_cache
from pathlib import Path

import gradio as gr
from features import build_extractor
from pipeline import DroneMosaicConfig, DroneMosaicPipeline

from core.app import launch, page_frame, result_outputs, run_upload
from core.config import load_config
from core.models import Segmenter, build_segmenter
from core.video import video_info

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", DroneMosaicConfig)
MODELS = [
    ("yolo26n-obb.pt - nano (fastest)", "yolo26n-obb.pt"),
    ("yolo26s-obb.pt - small", "yolo26s-obb.pt"),
]
MATCHERS = [("SuperPoint (Qualcomm AI Hub, CPU)", "superpoint"), ("SIFT", "sift"),
            ("ORB", "orb")]
BASELINES = [("SIFT", "sift"), ("ORB", "orb"), ("none", "none")]


@lru_cache(maxsize=2)
def get_segmenter(weights: str, confidence: float) -> Segmenter:
    """Build (and keep) the detector so repeated runs do not reload the weights."""
    return build_segmenter(DEFAULTS.model.model_copy(update={"weights": weights,
                                                             "confidence": confidence}))


@lru_cache(maxsize=3)
def get_extractor(name: str):
    """Build (and keep) a keypoint extractor; SuperPoint's ONNX session loads once."""
    reg = DEFAULTS.registration
    return build_extractor(name, top_k=reg.max_keypoints, width=reg.opencv_width)


def analyse(video: str | None, matcher: str, baseline: str, step: int, detect: bool,
            weights: str, confidence: float, max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    progress(0, desc="Loading models")
    config = DEFAULTS.model_copy(update={
        "registration": DEFAULTS.registration.model_copy(update={
            "matcher": matcher, "baseline": baseline, "keyframe_step": int(step)}),
        "objects": DEFAULTS.objects.model_copy(update={"detect": detect}),
    })
    if config.page:  # the note is about the sample, the areas are places on its whole map
        changes = {}
        if not filecmp.cmp(video, DEFAULTS.source, shallow=False):
            changes = {"note": "", "areas": []}
        elif max_seconds and max_seconds < (video_info(video).duration or 0):
            changes = {"areas": []}
        config = config.model_copy(update={"page": config.page.model_copy(update=changes)})
    segmenter = get_segmenter(weights, confidence) if detect else None
    use_baseline = baseline not in ("none", matcher)
    pipeline = DroneMosaicPipeline(
        config, segmenter=segmenter, extractor=get_extractor(matcher),
        baseline=get_extractor(baseline) if use_baseline else False)
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    video_path, table, files = result_outputs(result)
    extras = result.extras

    def image(key: str) -> str | None:
        return str(extras[key]) if key in extras else None

    sheet = page_frame(extras["survey"], "Street sheet") if config.page else ""
    return (video_path, image("mosaic"), image("comparison"), image("inliers"), table, files,
            sheet)


def build_demo() -> gr.Blocks:
    reg = DEFAULTS.registration
    with gr.Blocks(title="visionforge - drone mosaic") as demo:
        gr.Markdown(
            "# Drone mosaic\n"
            "Stitches a drone video shot **straight down** into one map: SuperPoint keypoints "
            "(Qualcomm AI Hub ONNX, on the CPU) on every 5th frame, mutual nearest-neighbour "
            "matching and a RANSAC similarity per pair; each map pixel comes from the frame "
            "whose centre is nearest. The vehicles (YOLO26-OBB + ByteTrack) are put on the "
            "map: parked ones merged by position, moving ones listed apart (approximate). "
            "A SIFT baseline builds its own map on the same keyframes for comparison. The map "
            "assumes flat ground: roofs and trees lean at the seams."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Input video", sources=["upload"])
                with gr.Row():
                    matcher = gr.Dropdown(MATCHERS, value=reg.matcher, label="Matcher")
                    baseline = gr.Dropdown(BASELINES, value=reg.baseline, label="Baseline")
                step = gr.Slider(1, 30, value=reg.keyframe_step, step=1,
                                 label="Keyframe every N frames")
                detect = gr.Checkbox(value=DEFAULTS.objects.detect,
                                     label="Detect vehicles and put them on the map")
                with gr.Row():
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights,
                                          label="Vehicle model")
                    confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                           step=0.05, label="Confidence threshold")
                max_seconds = gr.Slider(0, 120, value=30, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Build the map", variant="primary")
            with gr.Column():
                mosaic = gr.Image(label="Map: camera path, parked (P) and moving (M) vehicles",
                                  interactive=False)
                result_video = gr.Video(label="Camera view and the map as it grows",
                                        interactive=False)
        with gr.Row():
            comparison = gr.Image(label="Matcher vs baseline", interactive=False)
            chart = gr.Image(label="Inliers per keyframe pair", interactive=False)
        with gr.Row():
            table = gr.Dataframe(label="Summary", interactive=False)
            files = gr.File(label="Result files (PNGs, JSON, CSVs, sheet)", interactive=False)

        gr.Markdown("## The street sheet\nThe same page is in the files as `..._survey.html`: "
                    "there it also keeps your answers and areas.")
        sheet = gr.HTML()

        gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")
        run.click(analyse,
                  inputs=[video, matcher, baseline, step, detect, weights, confidence,
                          max_seconds],
                  outputs=[result_video, mosaic, comparison, chart, table, files, sheet])
    return demo


if __name__ == "__main__":
    launch(build_demo())
