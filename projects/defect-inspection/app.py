"""Gradio demo: teach from good parts (the bundled ones or your own photos), inspect a video of
the line, see every rejected part with its heat map, and move the threshold afterwards without
running anything again.

    python projects/defect-inspection/app.py
"""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import gradio as gr
import pandas as pd
from inspector import Inspector, read_images
from pipeline import DefectInspectionConfig, DefectInspectionPipeline, build_inspector

from core.app import desk_frame, desk_place, launch, run_upload, to_rgb
from core.config import load_config

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", DefectInspectionConfig)
BACKBONES = ["resnet18", "wide_resnet50_2"]
_INSPECTORS: dict[tuple, Inspector] = {}


def get_inspector(files: list[str] | None, backbone: str, part_w: int, part_h: int,
                  progress: gr.Progress) -> Inspector:
    """Teach once per set of good images and settings; later runs reuse it."""
    paths = [Path(f) for f in files or []]
    digest = tuple(sorted(hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in paths))
    size = (int(part_w), int(part_h)) if part_w and part_h else None
    key = (digest, backbone, size)
    if key not in _INSPECTORS:
        progress(0, desc="Teaching from the good parts")
        config = DEFAULTS.model_copy(update={
            "model": DEFAULTS.model.model_copy(update={"weights": backbone}),
            "teach": DEFAULTS.teach.model_copy(update={"part_size": size})})
        good = read_images(paths) if paths else None
        if good is not None and len(good) < 2:
            raise gr.Error("Upload at least two good images: one to learn from and one to "
                           "set the threshold (10 or more is better).")
        if len(_INSPECTORS) >= 2:
            _INSPECTORS.pop(next(iter(_INSPECTORS)))
        _INSPECTORS[key] = build_inspector(config, good)
    return _INSPECTORS[key]


def verdict_text(counts: dict, threshold: float) -> str:
    if not counts["inspected"]:
        return "No part crossed the inspection line."
    return (f"**{counts['inspected']}** parts inspected: **{counts['passed']}** passed, "
            f"**{counts['rejected']}** rejected, yield **{counts['yield_pct']} %** at "
            f"threshold **{threshold:.2f}**.")


def gallery(state: dict, rows: list[dict]) -> list[tuple]:
    return [(state["thumbs"][row["part"]], f"#{row['part']}  {row['time_s']:.1f} s  "
             f"score {row['score']:.2f}  {row['reasons']}")
            for row in rows if row["verdict"] == "reject" and row["part"] in state["thumbs"]]


def bundle(result_dir: Path, stem: str) -> Path:
    """One ZIP with the per-part table, the events and the evidence (snapshots, clips and the
    heat map of every reject)."""
    path = result_dir / f"{stem}_inspection.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for pattern in (f"{stem}_parts.csv", f"{stem}_events.jsonl",
                        f"{stem}_summary.json", f"{stem}_evidence/*"):
            for file in sorted(result_dir.glob(pattern)):
                archive.write(file, file.relative_to(result_dir).as_posix())
    return path


def analyse(video: str | None, good_files: list[str] | None, backbone: str, margin: float,
            part_w: float, part_h: float, max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the example) first.")
    inspector = get_inspector(good_files, backbone, int(part_w or 0), int(part_h or 0),
                              progress)
    config = DEFAULTS.model_copy(update={
        "model": DEFAULTS.model.model_copy(update={"weights": backbone}),
        "threshold": DEFAULTS.threshold.model_copy(update={"margin": float(margin)})})
    pipeline = DefectInspectionPipeline(config, inspector=inspector)
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    stem = result.video_path.name.removesuffix("_annotated.mp4")
    state = {"rows": pipeline.book.rows(), "parts": pipeline.book,
             "thumbs": {part: to_rgb(image) for part, image in pipeline.thumbs.items()},
             "threshold": pipeline.threshold}
    rows = state["rows"]
    files = [str(result.summary_path), str(result.table_path), *map(str, result.extras.values()),
             str(bundle(result.video_path.parent, stem))]
    note = ""
    if inspector.info.get("calibration_outlier"):
        note = (f"\n\nThe threshold is set by one good image, "
                f"`{inspector.info['calibration_outlier']}`, well above the others: check it, "
                "or lower the threshold below.")
    return (str(result.video_path), verdict_text(pipeline.book.counts(), pipeline.threshold)
            + note, pd.DataFrame(rows), gallery(state, rows), files, state,
            gr.update(value=round(pipeline.threshold, 2)), desk_frame(result))


def relabel(state: dict | None, threshold: float):
    """Re-label the stored scores at another threshold: nothing is run again."""
    if not state:
        raise gr.Error("Run an inspection first.")
    counts, rows = state["parts"].counts(threshold), state["parts"].rows(threshold)
    return verdict_text(counts, threshold), pd.DataFrame(rows), gallery(state, rows)


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - defect inspection") as demo:
        gr.Markdown(
            "# Defect inspection\n"
            "Learns what a good part looks like from **good parts only** (PatchCore on an "
            "ImageNet ResNet), then inspects each part once as it crosses the line on the "
            "video: anything unlike every good part scores high and is **rejected**, with a "
            "heat map of where. The threshold is the highest score of the good parts, each "
            "scored by a model taught without it (5 folds). The sample is a montage of VisA "
            "still photos on a drawn belt, not a real line."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Video of the line", sources=["upload"])
                good = gr.File(label="Good parts to learn from (images, one part each; empty = "
                                     "the 50 bundled candle trays)",
                               file_count="multiple", file_types=["image"])
                with gr.Row():
                    backbone = gr.Dropdown(BACKBONES, value=DEFAULTS.model.weights,
                                           label="Backbone (wide_resnet50_2: slower, 138 MB)")
                    margin = gr.Slider(0.8, 1.5, value=DEFAULTS.threshold.margin, step=0.01,
                                       label="Threshold margin (x highest held-out good)")
                with gr.Row():
                    part_w = gr.Number(value=0, precision=0,
                                       label="Part width in the video, px (0 = image size)")
                    part_h = gr.Number(value=0, precision=0,
                                       label="Part height in the video, px (0 = image size)")
                max_seconds = gr.Slider(0, 120, value=60, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Inspect", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                verdict = gr.Markdown()
                threshold = gr.Slider(0.5, 5.0, value=2.0, step=0.01,
                                      label="Re-label at threshold (uses the stored scores)")
                rejects = gr.Gallery(label="Rejected parts (heat map, ring = hottest point)",
                                     columns=3, height="auto")
                parts = gr.Dataframe(label="Every inspected part", interactive=False)
                files = gr.File(label="Files (JSON, CSV, events, ZIP of rejects and evidence)",
                                interactive=False)
        state = gr.State()

        desk = desk_place()

        gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")
        run.click(analyse,
                  inputs=[video, good, backbone, margin, part_w, part_h, max_seconds],
                  outputs=[result_video, verdict, parts, rejects, files, state, threshold,
                           desk])
        threshold.release(relabel, inputs=[state, threshold],
                          outputs=[verdict, parts, rejects])
    return demo


if __name__ == "__main__":
    launch(build_demo())
