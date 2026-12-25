"""Gradio demo: click the objects to follow on the first frame (boxes, or include / exclude
points), optionally a correction on a later frame, and SAM 2.1 follows each one's mask. The mask
check below the results shows where it may have gone wrong.

    python projects/click-to-track/app.py
"""

from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from logic import (
    INCLUDE,
    ClickedCorrection,
    ClickPrompts,
    command_flags,
    order_box,
)
from pipeline import ClickToTrackConfig, ClickToTrackPipeline, hex_to_bgr

from core.app import launch, page_frame, preview_frame, result_outputs, run_upload, to_rgb
from core.config import load_config
from core.video import video_info

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", ClickToTrackConfig)
PALETTE = [hex_to_bgr(value)[::-1] for value in DEFAULTS.annotation.palette or ["#ffb020"]]
MODES = {"Box: click two opposite corners": "box", "Include: a point on the object": "include",
         "Exclude: a point that is not part of it": "exclude"}
HELP = ("Pick each object on the first frame: a **box** (two corners) and/or **include** / "
        "**exclude** points; then **New object** for the next one. Press **Track**.")


@lru_cache(maxsize=2)
def get_model(imgsz: int):
    """Build (and keep) SAM 2 so repeated runs do not reload the weights."""
    from sam2_video import Sam2Video

    return Sam2Video(DEFAULTS.model.model_copy(update={"imgsz": imgsz}))


def is_sample(video: str | None) -> bool:
    """The bundled sample (Gradio serves examples from a cache copy with the same name)."""
    if not video:
        return False
    path, sample = Path(video), Path(DEFAULTS.source)
    return path.name == sample.name and path.stat().st_size == sample.stat().st_size


def colour(number: int) -> tuple[int, int, int]:
    return PALETTE[(number - 1) % len(PALETTE)]


def render(frame: np.ndarray | None, clicks: ClickPrompts):
    """The first frame (RGB) with every object's box and points and the pending corner."""
    if frame is None:
        return None
    image = frame.copy()
    thickness = max(2, round(min(image.shape[:2]) / 360))
    numbered = clicks.numbered()
    current = clicks.objects[-1] if clicks.objects else None
    for number, item in numbered:
        rgb = colour(number)
        label_at = None
        if item.box is not None:
            x1, y1, x2, y2 = (round(v) for v in item.box)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 0), thickness + 2)
            cv2.rectangle(image, (x1, y1), (x2, y2), rgb, thickness)
            label_at = (x1, max(14, y1 - 6))
        for x, y in item.include:
            cv2.circle(image, (round(x), round(y)), thickness * 3, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(image, (round(x), round(y)), thickness * 2, rgb, -1, cv2.LINE_AA)
            label_at = label_at or (round(x) + 8, round(y) - 8)
        for x, y in item.exclude:
            cv2.drawMarker(image, (round(x), round(y)), (255, 40, 40), cv2.MARKER_TILTED_CROSS,
                           thickness * 5, thickness, cv2.LINE_AA)
            label_at = label_at or (round(x) + 8, round(y) - 8)
        if label_at is not None:
            text = f"#{number}" + (" (current)" if item is current else "")
            cv2.putText(image, text, label_at, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4,
                        cv2.LINE_AA)
            cv2.putText(image, text, label_at, cv2.FONT_HERSHEY_SIMPLEX, 0.7, rgb, 2,
                        cv2.LINE_AA)
    if clicks.pending is not None:
        cv2.circle(image, clicks.pending, thickness * 3, (0, 0, 0), -1)
        cv2.circle(image, clicks.pending, thickness * 2, (255, 220, 0), -1)
    return image


def describe(clicks: ClickPrompts, corrections: list[ClickedCorrection],
             frame: np.ndarray | None) -> str:
    numbered = clicks.numbered()
    lines = [f"**{len(numbered)} object{'s' if len(numbered) != 1 else ''}**"
             + (" - first corner set, click the opposite corner" if clicks.pending else "")]
    for number, item in numbered:
        parts = (["box"] if item.box is not None else []) + \
            ([f"{len(item.include)} include"] if item.include else []) + \
            ([f"{len(item.exclude)} exclude"] if item.exclude else [])
        lines.append(f"- #{number}: {', '.join(parts)}")
    for item in corrections:
        lines.append(f"- correction: object #{item.object} on frame {item.frame}")
    if frame is not None and numbered:
        try:
            flags = command_flags(clicks.prompts(), corrections, frame.shape[1], frame.shape[0])
            lines.append(f"\nSame run from the command line: `run.py --source VIDEO {flags}`")
        except ValueError as error:
            lines.append(f"\n{error}")
    return "\n".join(lines) + "\n\n" + HELP


def load_video(video: str | None):
    """Show the first frame; on the bundled sample, start from its two configured fish."""
    clicks = ClickPrompts()
    if not video:
        return None, None, clicks, [], describe(clicks, [], None), gr.update()
    frame = to_rgb(preview_frame(video, 0))
    if is_sample(video):
        height, width = frame.shape[:2]
        for spec in DEFAULTS.objects.specs():
            clicks.new_object()
            prompt = spec.to_pixels(DEFAULTS.objects.units, width, height)
            item = clicks.current
            item.box = prompt.box
            for point, label in zip(prompt.points, prompt.labels, strict=True):
                (item.include if label == INCLUDE else item.exclude).append(point)
        clicks.new_object()
    info = video_info(video)
    seconds = max(0.0, (info.total_frames or 1) / info.fps - 1 / info.fps)
    slider = gr.update(maximum=round(seconds, 2), value=0)
    return (render(frame, clicks), frame, clicks, [], describe(clicks, [], frame), slider)


def on_click(frame, clicks: ClickPrompts, corrections, mode: str, evt: gr.SelectData):
    clicks = copy.deepcopy(clicks)
    if frame is not None and evt.index is not None:
        x, y = (int(value) for value in evt.index[:2])
        clicks.click(x, y, MODES[mode])
    return render(frame, clicks), clicks, describe(clicks, corrections, frame)


def edit(frame, clicks: ClickPrompts, corrections, action: str):
    clicks = copy.deepcopy(clicks)
    {"new": clicks.new_object, "undo": clicks.undo, "clear": clicks.clear}[action]()
    return render(frame, clicks), clicks, describe(clicks, corrections, frame)


# --- corrections ----------------------------------------------------------------------------


def correction_frame(video: str | None, seconds: float, corrections):
    if not video:
        return None, None, None
    info = video_info(video)
    index = min(round(seconds * info.fps), max(0, (info.total_frames or 1) - 1))
    frame = to_rgb(preview_frame(video, index))
    return render_correction(frame, index, corrections, None), frame, None


def render_correction(frame, index: int, corrections: list[ClickedCorrection], pending):
    if frame is None:
        return None
    image = frame.copy()
    thickness = max(2, round(min(image.shape[:2]) / 360))
    for item in corrections:
        if item.frame != index:
            continue
        x1, y1, x2, y2 = (round(v) for v in item.box)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 0), thickness + 2)
        cv2.rectangle(image, (x1, y1), (x2, y2), colour(item.object), thickness)
        cv2.putText(image, f"#{item.object}", (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, colour(item.object), 2, cv2.LINE_AA)
    if pending is not None:
        cv2.circle(image, pending, thickness * 2, (255, 220, 0), -1)
    return image


def frame_index(video: str | None, seconds: float) -> int:
    info = video_info(video)
    return min(round(seconds * info.fps), max(0, (info.total_frames or 1) - 1))


def on_correction_click(video, seconds, cframe, frame, clicks, corrections, pending, number,
                        evt: gr.SelectData):
    corrections = list(corrections)
    if cframe is None or evt.index is None:
        return gr.update(), corrections, pending, describe(clicks, corrections, frame)
    index = frame_index(video, seconds)
    x, y = (int(value) for value in evt.index[:2])
    if index == 0:
        raise gr.Error("Corrections go on a later frame; pick objects on the first frame above.")
    if pending is None or abs(x - pending[0]) < 4 or abs(y - pending[1]) < 4:
        pending = (x, y)
    else:
        box = order_box((*pending, x, y))
        corrections = [item for item in corrections
                       if (item.frame, item.object) != (index, int(number))]
        corrections.append(ClickedCorrection(index, int(number), box))
        pending = None
    return (render_correction(cframe, index, corrections, pending), corrections, pending,
            describe(clicks, corrections, frame))


def clear_corrections(cframe, video, seconds, clicks, frame):
    index = frame_index(video, seconds) if video else 0
    return render_correction(cframe, index, [], None), [], None, describe(clicks, [], frame)


# --- run --------------------------------------------------------------------------------------


def analyse(video: str | None, frame: np.ndarray | None, clicks: ClickPrompts,
            corrections: list[ClickedCorrection], imgsz: int, max_seconds: float,
            progress=gr.Progress()):
    if not video or frame is None:
        raise gr.Error("Upload a video (or click the sample) first.")
    try:
        prompts = clicks.prompts()
    except ValueError as error:
        raise gr.Error(str(error)) from None
    if not prompts:
        raise gr.Error("Pick at least one object: a box (two corners) or an include point.")
    for item in corrections:
        if item.object > len(prompts):
            raise gr.Error(f"The correction names object #{item.object}, but there are "
                           f"{len(prompts)} objects.")
    progress(0, desc="Loading SAM 2")
    model = get_model(int(imgsz))
    sample = is_sample(video)
    config = DEFAULTS.model_copy(update={"source": DEFAULTS.source if sample else Path(video),
                                         "model": model.config})
    if config.page and not sample:
        config = config.model_copy(  # the note is about the sample
            update={"page": config.page.model_copy(update={"note": ""})})
    pipeline = ClickToTrackPipeline(config, model=model, prompts=prompts,
                                    corrections=list(corrections))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    check = page_frame(result.extras["page"], "Mask check") if config.page else ""
    return *result_outputs(result), check


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - click to track") as demo:
        gr.Markdown(
            "# Click to track\n"
            "Pick any objects on the first frame - no class name needed - and **SAM 2.1 tiny** "
            "follows each one's mask through the video. Lost stretches and suspect frames "
            "(a jump, a sudden change of size, a return far from where it was) are listed. "
            "On a CPU it takes about half a second per frame at 512 px."
        )
        frame_state = gr.State(None)
        clicks_state = gr.State(ClickPrompts())
        corrections_state = gr.State([])
        pending_state = gr.State(None)
        cframe_state = gr.State(None)
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Input video", sources=["upload"])
                first = gr.Image(label="First frame - click to pick objects", interactive=False,
                                 type="numpy")
                mode = gr.Radio(list(MODES), value=next(iter(MODES)), label="Click mode")
                with gr.Row():
                    new = gr.Button("New object")
                    undo = gr.Button("Undo")
                    clear = gr.Button("Clear objects")
                status = gr.Markdown(describe(ClickPrompts(), [], None))
                with gr.Accordion("Correction on a later frame (optional)", open=False):
                    gr.Markdown("Pick the frame where an object went wrong, choose the object, "
                                "and click two corners around where it really is.")
                    seconds = gr.Slider(0, 60, value=0, step=0.1, label="Frame (seconds)")
                    number = gr.Number(value=1, precision=0, minimum=1, label="Object number")
                    later = gr.Image(label="Click two corners", interactive=False, type="numpy")
                    clear_fix = gr.Button("Clear corrections")
                with gr.Row():
                    imgsz = gr.Dropdown([512, 1024], value=DEFAULTS.model.imgsz,
                                        label="Input size (1024 for small objects, ~3x slower)")
                    max_seconds = gr.Slider(0, 60, value=8, step=1,
                                            label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Track", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                table = gr.Dataframe(label="Objects", interactive=False)
                files = gr.File(label="Result files (JSON, CSVs, mask video, prompts image, "
                                      "check page)", interactive=False)
        gr.Markdown("## The mask check\nWhere an object was lost or its mask looks wrong, and a "
                    "record per object. A box pulled there gives the command with the correction. "
                    "The same page is in the files as `..._review.html`: there it also keeps the "
                    "answers.")
        check = gr.HTML()

        gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")

        video.change(load_video, inputs=video,
                     outputs=[first, frame_state, clicks_state, corrections_state, status,
                              seconds], show_progress="hidden")
        # Clicks, new object, undo and clear run one at a time, in order (one concurrency
        # group, every click queued), so each sees the objects left by the one before.
        edits = {"outputs": [first, clicks_state, status], "show_progress": "hidden",
                 "trigger_mode": "multiple", "concurrency_id": "clicks", "concurrency_limit": 1}
        first.select(on_click, inputs=[frame_state, clicks_state, corrections_state, mode],
                     **edits)
        for button, action in ((new, "new"), (undo, "undo"), (clear, "clear")):
            button.click(lambda f, c, k, a=action: edit(f, c, k, a),
                         inputs=[frame_state, clicks_state, corrections_state], **edits)
        seconds.change(correction_frame, inputs=[video, seconds, corrections_state],
                       outputs=[later, cframe_state, pending_state], show_progress="hidden")
        later.select(on_correction_click,
                     inputs=[video, seconds, cframe_state, frame_state, clicks_state,
                             corrections_state, pending_state, number],
                     outputs=[later, corrections_state, pending_state, status],
                     show_progress="hidden", trigger_mode="multiple", concurrency_id="clicks",
                     concurrency_limit=1)
        clear_fix.click(clear_corrections,
                        inputs=[cframe_state, video, seconds, clicks_state, frame_state],
                        outputs=[later, corrections_state, pending_state, status],
                        show_progress="hidden")
        run.click(analyse, inputs=[video, frame_state, clicks_state, corrections_state, imgsz,
                                   max_seconds],
                  outputs=[result_video, table, files, check], concurrency_limit=1)
    return demo


if __name__ == "__main__":
    launch(build_demo())
