"""Review a time lapse from one fixed maize dish."""

from pathlib import Path

import cv2
import gradio as gr
import pandas as pd
from pipeline import DIGEST, SeedConfig, SeedPipeline
from prepare import runtime
from worker import detector

from core.app import launch, page_frame, preview_frame, run_upload, to_rgb
from core.config import load_config
from core.review import matches_sample

DEFAULTS = load_config(Path(__file__).with_name("config.yaml"), SeedConfig)


def focus(seeds, tips):
    # Prioritise pale tips, then uncertain negatives. This is a suggested crop only.
    choices = tips or [box for box in seeds if box.label == 1] or seeds
    if not choices:
        return 0.5, 0.5
    box = min(choices, key=lambda b: b.score)
    return (box.left + box.right) / 2, (box.top + box.bottom) / 2


def inspect_image(state, index, step, selected=None):
    """Use identical pixel coordinates in the original captures, never a tracked identity."""
    if not state or not 0 <= index < len(state["rows"]):
        raise gr.Error("Choose a frame from the completed run.")
    row = state["rows"][index]
    current = preview_frame(state["source"], index)
    height, width = current.shape[:2]
    side = max(1, round(min(width, height) / 4))
    if selected is None:
        u, v = state["focus"][index]
        selected = (round(width * u), round(height * v))
    x, y = selected
    left = min(max(0, x - side // 2), width - side)
    top = min(max(0, y - side // 2), height - side)
    photos = []
    for delta, title in ((-step, "Before"), (0, "Selected"), (step, "After")):
        n = index + int(delta)
        if not 0 <= n < len(state["rows"]):
            continue
        frame = current if n == index else preview_frame(state["source"], n)
        crop = frame[top : top + side, left : left + side]
        zoom = cv2.resize(crop, (480, 480), interpolation=cv2.INTER_CUBIC)
        r = state["rows"][n]
        label = f"{title}  /  #{n}  /  {r['hours']:g} h  /  dish count {r['sprouted']}"
        photos.append((to_rgb(zoom), label))
    cv2.rectangle(current, (left, top), (left + side - 1, top + side - 1), (29, 175, 255), 2)
    explanation = row["review"] or "No automatic flag"
    tip = f"**Frame {index} · {row['hours']:g} h.** {explanation}. "
    tip += "Choose a spot in the image to compare the same area across captures."
    return (index, selected), to_rgb(current), photos, tip


def inspect_row(state, step, evt: gr.SelectData):
    index = int(evt.row_value[0]) if evt.row_value is not None else evt.index[0]
    return inspect_image(state, index, step)


def inspect_flag(state, step, evt: gr.SelectData):
    return inspect_image(state, state["saved"][evt.index], step)


def inspect_spot(state, selection, step, evt: gr.SelectData):
    return inspect_image(state, selection[0], step, evt.index)


def refresh(state, selection, step):
    if not selection:
        return (gr.skip(),) * 4
    return inspect_image(state, selection[0], step, selection[1])


def clear_results():
    # Clear server-side paths and the selected patch along with the visible results.
    return None, "", None, [], None, None, None, None, [], "", ""


def analyse(video, minutes, limit, step=1, progress=gr.Progress()):
    if not video:
        raise gr.Error("Choose the sample or upload one time lapse.")
    page = DEFAULTS.page
    if page is not None and not matches_sample(Path(video), DIGEST, size=5533133):
        page = page.model_copy(update={"note": ""})  # the note is about the sample
    try:
        config = SeedConfig(
            source=Path(video),
            output_dir=DEFAULTS.output_dir,
            minutes_per_image=None if minutes == 0 else minutes,
            review_limit=DEFAULTS.review_limit,
            page=page,
        )
        config.interval()
        progress(0, desc="Starting the maize detector")
        with detector(runtime(), "cpu") as (detect, info):
            pipe = SeedPipeline(config, detect, info)
            result = run_upload(pipe, video, max_seconds=limit, progress=progress)
    except (RuntimeError, OSError, ValueError) as exc:
        raise gr.Error(str(exc)) from exc

    s = result.summary
    stills = [path for name, path in result.extras.items() if name != "logbook"]
    logbook = result.extras.get("logbook")
    note = (
        f"**{result.frames} images** across {s['hours']:g} capture hours. "
        f"**{s['review_frames']} flagged**, including {s['count_change_or_gap']} changes or gaps. "
        f"The count fell {s['count_drops']} times. "
        f"The gallery shows the first {len(stills)} flagged frames."
    )
    gallery = [
        (str(p), f"{row['hours']:g} h / {row['review']}")
        for p, i in zip(stills, s["saved_frames"], strict=True)
        for row in [result.table[i]]
    ]
    files = [str(p) for p in (result.table_path, result.summary_path, logbook) if p]
    state = dict(
        source=str(video),
        rows=result.table,
        saved=s["saved_frames"],
        focus=[focus(a, b) for a, b in zip(pipe.detections, pipe.tips, strict=True)],
    )
    index = next((i for i, roi in enumerate(pipe.tips) if roi), next(iter(pipe.flagged), 0))
    return (
        str(result.video_path),
        note,
        pd.DataFrame(result.table),
        gallery,
        files,
        state,
        *inspect_image(state, index, step),
        page_frame(logbook, "Seed logbook") if logbook else "",
    )


def build_demo():
    with gr.Blocks(title="visionforge - seed germination") as demo:
        gr.Markdown(
            "# Seed germination\n"
            "Use a fixed camera above one maize dish. Supply exactly one video frame "
            "per capture. The bundled sample has 97 images over 48 hours. "
            "Check the original images before relying on the counts."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(value=str(DEFAULTS.source), sources=["upload"], label="Time lapse")
                gr.Examples(
                    examples=[[str(DEFAULTS.source)]], inputs=[video], label="Bundled sample"
                )
                minutes = gr.Number(
                    value=0, minimum=0, label="Minutes between captures (0 for sample only)"
                )
                limit = gr.Slider(
                    0, 120, value=30, step=1, label="Playback seconds to read (0 = all)"
                )
                run = gr.Button("Read the dish", variant="primary")
            with gr.Column():
                result = gr.Video(interactive=False, label="Visible sprouts and percentage by hour")
                note = gr.Markdown()
                files = gr.File(label="Download readings and summary", file_count="multiple")
        gallery = gr.Gallery(
            label="Review suggestions", columns=4, interactive=False, allow_preview=False
        )
        gr.Markdown(
            "## Inspect small roots\n"
            "Select a suggestion or **any row**, including unchanged counts. Amber outlines "
            "mark places to check. The count stays unchanged. Frame numbers start at zero.\n\n"
            "**Pale patches can be glare.** On five other dishes, only 2 of 34 highlighted "
            "locations matched a seed labelled as sprouted."
        )
        state = gr.State()
        selection = gr.State()
        with gr.Row():
            table = gr.Dataframe(interactive=False, label="Independent counts")
            selected = gr.Image(
                interactive=False, label="Selected image", type="numpy", format="png", height=420
            )
        message = gr.Markdown()
        step = gr.Radio([1, 2, 4, 8], value=1, label="Compare this many captures before and after")
        zoom = gr.Gallery(
            label="Same area · select to enlarge",
            columns=3,
            rows=1,
            object_fit="contain",
            height=400,
            interactive=False,
            format="png",
        )
        gr.Markdown(
            "## The logbook\n"
            "One record per seed. The same page is in the result files as `..._logbook.html`: "
            "there it also keeps the answers."
        )
        page = gr.HTML()
        inspection = [selection, selected, zoom, message]
        outputs = [result, note, table, gallery, files, state, *inspection, page]
        job = run.click(
            analyse,
            [video, minutes, limit, step],
            outputs,
            api_name="read_dish",
        )
        controls = [
            table.select(inspect_row, [state, step], inspection),
            gallery.select(inspect_flag, [state, step], inspection),
            selected.select(inspect_spot, [state, selection, step], inspection),
            step.input(refresh, [state, selection, step], inspection),
        ]
        for source in (video, minutes, limit):
            source.change(clear_results, outputs=outputs, cancels=[job, *controls])
    return demo


if __name__ == "__main__":
    launch(build_demo())
