"""Compare the three views and record a human call, one dart at a time."""

import tempfile
from pathlib import Path

import blind
import gradio as gr
import numpy as np
import pandas as pd
from engine import Engine
from logic import MARKS, REASONS, choose
from pipeline import DIGEST, DartConfig, DartPipeline, split_views

from core.app import RUN_PREFIX, launch, page_frame, preview_frame, run_upload, to_rgb
from core.config import load_config
from core.review import matches_sample
from core.runner import write_table

DEFAULTS = load_config(Path(__file__).with_name("config.yaml"), DartConfig)
OPTIONS = ["Three close-ups", "Camera 0", "Camera 1", "Camera 2"]


def throws(rows):
    return [row for row in rows if row["step"] in (1, 2, 3)]


def sheet(rows):
    return pd.DataFrame(
        throws(rows),
        columns=["group", "step", "cam0", "cam1", "cam2", "reason", "suggestion", "reviewer"],
    )


def picture(state, index, camera):
    if not state or index is None:
        return None
    if camera == OPTIONS[0]:
        return to_rgb(preview_frame(state["result"], index))
    i = OPTIONS.index(camera) - 1
    parts = [split_views(preview_frame(state["source"], k))[i] for k in (index - 1, index)]
    return to_rgb(np.vstack(parts))


def inspect(state, index, camera):
    if not state or index is None:
        return None, "", "Pending"
    row = state["rows"][index]
    msg = f"**Group {row['group']} · Dart {row['step']}**  /  {REASONS[row['reason']]}. "
    msg += f"Suggested bed **{row['suggestion']}**." if row["suggestion"] else "No bed suggested."
    return picture(state, index, camera), msg, row["reviewer"]


def save_call(state, index, choice):
    if not state or index is None:
        raise gr.Error("Run the review and select a throw first.")
    try:
        rows = choose(state["rows"], index, choice)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    record = write_table(Path(state["result"]).with_name("my_calls.csv"), throws(rows))
    row = rows[index]
    pending = sum(r["reviewer"] == "Pending" for r in rows)
    return (
        dict(state, rows=rows),
        sheet(rows),
        str(record),
        (
            f"Saved **{choice}** for group {row['group']}, dart {row['step']}. "
            f"{pending} still pending. Download the CSV before starting another review."
        ),
    )


def page_for(video):
    """The dart log of the config. Its note is about the sample, so other videos go without."""
    page = DEFAULTS.page
    if page is None or matches_sample(Path(video), DIGEST):
        return page
    return page.model_copy(update={"note": ""})


def analyse(video, limit, camera, progress=gr.Progress()):
    if not video:
        raise gr.Error("Choose the sample or a three-view replay.")
    try:
        config = DartConfig(
            source=Path(video), output_dir=DEFAULTS.output_dir, page=page_for(video)
        )
        progress(0, desc="Loading three Dartscribe models")
        pipeline = DartPipeline(config, Engine("cpu"))
        result = run_upload(pipeline, video, max_seconds=limit, progress=progress)
    except (RuntimeError, ValueError, OSError) as exc:
        raise gr.Error(str(exc)) from exc
    rows = result.table
    picks = throws(rows)
    if not picks:
        raise gr.Error("Read at least one throw after the empty board.")
    index = next(
        (r["frame"] for r in picks if r["reason"] == "disagree"),
        next((r["frame"] for r in picks if not r["suggestion"]), picks[0]["frame"]),
    )
    choices = [
        (f"Group {r['group']} · Dart {r['step']}  /  {r['reason']}", r["frame"]) for r in picks
    ]
    state = dict(rows=rows, source=str(video), result=str(result.video_path))
    s = result.summary
    note = (
        f"**{s['throws']} throws** · {s['suggested']} suggestions · {s['held']} held. "
        "Every call starts pending. Check the full camera views if the ring looks misplaced."
    )
    if s["partial_group_frames"]:
        note += " The last group is incomplete."
    return (
        state,
        str(result.video_path),
        note,
        [str(result.table_path), str(result.summary_path), *map(str, result.extras.values())],
        gr.Dropdown(choices=choices, value=index, interactive=True),
        *inspect(state, index, camera),
        sheet(rows),
        None,
        "",
        page_frame(result.extras["logbook"], "Dart log") if "logbook" in result.extras else "",
    )


def clear():
    return (
        None,
        None,
        "",
        None,
        gr.Dropdown(choices=[], value=None, interactive=True),
        None,
        "",
        "Pending",
        None,
        None,
        "",
        "",
    )


def blind_picture(state, index, camera):
    if not state or index is None:
        return None, "Pending"
    call = state["calls"][index]
    frame = 5 * call["group"] + call["step"]
    return picture(state, frame, camera), call["call"]


def draft(state, camera, previous=0):
    calls = state["calls"]
    idx = next((i for i, r in enumerate(calls) if r["call"] == "Pending"), previous)
    choices = [
        (f"Group {r['group']} · Dart {r['step']} / {r['call']}", i) for i, r in enumerate(calls)
    ]
    path = write_table(Path(state["folder"]) / "blind_calls.csv", calls)
    pending = sum(r["call"] == "Pending" for r in calls)
    return (
        state,
        gr.Dropdown(choices=choices, value=idx, interactive=True),
        *blind_picture(state, idx, camera),
        str(path),
        f"**{pending} of {len(calls)} pending.** Download the CSV to resume later.",
        gr.Button(interactive=not pending),
        None,
        None,
    )


def start_blind(video, imported, camera):
    try:
        source = video or str(DEFAULTS.source)
        calls = blind.read_calls(source, imported)
        state = dict(source=source, calls=calls, folder=tempfile.mkdtemp(prefix=RUN_PREFIX))
        return draft(state, camera)
    except (RuntimeError, ValueError, OSError) as exc:
        raise gr.Error(str(exc)) from exc


def record_blind(state, index, mark, camera):
    if not state or index is None or not 0 <= index < len(state["calls"]) or mark not in MARKS:
        raise gr.Error("Start an unlocked review and select a valid throw and call.")
    calls = state["calls"].copy()
    calls[index] = dict(calls[index], call=mark)
    return draft(dict(state, calls=calls), camera, index)


def reveal(state, progress=gr.Progress()):
    if not state:
        raise gr.Error("Start a blind review first.")
    try:
        calls = state["calls"]
        blind.require_complete(calls)
        source = state["source"]
        if blind.template(source)[0]["source_sha256"] != calls[0]["source_sha256"]:
            raise ValueError("The recording changed. Start a new review.")
        config = DartConfig(source=Path(source), output_dir=DEFAULTS.output_dir)
        progress(0, desc="Comparing recorded calls")
        result = run_upload(DartPipeline(config, Engine("cpu")), source, progress=progress)
        detail, path, lines = blind.report(calls, result)
        return (
            None,
            gr.Dropdown(interactive=False),
            None,
            "Pending",
            str(Path(state["folder"]) / "blind_calls.csv"),
            "Locked. " + "  \n".join(lines),
            gr.Button(interactive=False),
            pd.DataFrame(detail).drop(columns=["source_sha256"]),
            str(path),
        )
    except (RuntimeError, ValueError, OSError) as exc:
        raise gr.Error(str(exc)) from exc


def blind_controls():
    gr.Markdown(
        "Record calls from the original frames before seeing any predictions. "
        "Keep Assisted review closed until you finish. Leave both files empty to practise "
        "on the training sample. For independent review use a fresh, unmarked recording."
    )
    state = gr.State()
    with gr.Row():
        video = gr.File(label="Original recording", file_types=["video"])
        imported = gr.File(label="Resume blind_calls.csv (optional)", file_types=[".csv"])
    start = gr.Button("Start blind review", variant="primary")
    with gr.Row():
        selected = gr.Dropdown(choices=[], value=None, label="Throw", interactive=True)
        camera = gr.Radio(OPTIONS[1:], value=OPTIONS[1], label="View")
    with gr.Row():
        image = gr.Image(
            interactive=False,
            format="png",
            height=550,
            scale=3,
            label="Original frames · before above, after below",
        )
        with gr.Column(scale=1):
            gr.Markdown(
                "S single · D double · T treble · B25 outer bull · B50 inner bull. "
                "Use OUT for a miss, Unclear when unreadable or Pending to undo. "
                "Saving opens the first pending throw."
            )
            mark = gr.Dropdown(choices=MARKS, value="Pending", label="Your bed", interactive=True)
            save = gr.Button("Save blind call", variant="primary")
            status = gr.Markdown()
            csv = gr.File(label="Human calls only", interactive=False)
            lock = gr.Button("Lock and compare", interactive=False)
    table = gr.Dataframe(interactive=False, label="Locked calls versus camera 0 and all views")
    comparison = gr.File(label="Comparison CSV", interactive=False)
    outputs = [state, selected, image, mark, csv, status, lock, table, comparison]
    jobs = [
        start.click(start_blind, [video, imported, camera], outputs),
        selected.input(blind_picture, [state, selected, camera], [image, mark]),
        camera.input(lambda s, i, c: blind_picture(s, i, c)[0], [state, selected, camera], image),
        save.click(record_blind, [state, selected, mark, camera], outputs),
        lock.click(reveal, [state], outputs),
    ]

    def reset():
        return (
            None,
            gr.Dropdown(choices=[], value=None),
            None,
            "Pending",
            None,
            "",
            gr.Button(interactive=False),
            None,
            None,
        )

    for widget in (video, imported):
        widget.change(reset, outputs=outputs, cancels=jobs)
    return state


def build_demo():
    with gr.Blocks(title="visionforge - dart replay") as demo:
        gr.Markdown(
            "# Dart replay\n"
            "Compare three simultaneous views before and after each throw. "
            "Use the sample or a 2 × 2 camera grid with five frames per group. "
            "Place cameras in the top left, top right and bottom left. "
            "Start with the empty board, then three throws and a removal image."
        )
        with gr.Tab("Blind review"):
            reviewing = blind_controls()
        with gr.Tab("Assisted review") as assisted:
            with gr.Row():
                with gr.Column():
                    video = gr.Video(
                        value=str(DEFAULTS.source), sources=["upload"], label="Three-view recording"
                    )
                    gr.Examples(
                        examples=[[str(DEFAULTS.source)]], inputs=[video], label="Bundled sample"
                    )
                    limit = gr.Slider(
                        0, 120, value=0, step=1, label="Playback seconds to read (0 = all)"
                    )
                    run = gr.Button("Compare the throws", variant="primary")
                with gr.Column():
                    result = gr.Video(label="Replay at one still per second", interactive=False)
                    note = gr.Markdown()
                    files = gr.File(
                        label="Original suggestions and run details", file_count="multiple"
                    )
            gr.Markdown(
                "## Make your call\n"
                "The upper row shows the previous image. The lower row shows the update. "
                "Each green ring is one camera's estimate. Select a camera to see the full board."
            )
            state = gr.State()
            with gr.Row():
                selected = gr.Dropdown(choices=[], value=None, label="Throw", interactive=True)
                camera = gr.Radio(OPTIONS, value=OPTIONS[0], label="View")
            message = gr.Markdown()
            with gr.Row():
                image = gr.Image(
                    interactive=False,
                    format="png",
                    type="numpy",
                    height=500,
                    scale=3,
                    label="Before and after · open full screen to compare",
                )
                with gr.Column(scale=1):
                    gr.Markdown(
                        "**S** single · **D** double · **T** treble. "
                        "**B25** outer bull · **B50** inner bull. Use **OUT** for a miss, "
                        "**Unclear** for an unresolved throw or **Pending** to clear a decision."
                    )
                    mark = gr.Dropdown(
                        choices=MARKS, value="Pending", label="Your call", interactive=True
                    )
                    save = gr.Button("Save this call", variant="primary")
                    outcome = gr.Markdown()
                    calls = gr.File(label="Your decisions · no running total")
            grid = gr.Dataframe(
                interactive=False, label="Individual cameras, suggestions and your calls"
            )
            gr.Markdown(
                "## The dart log\nThe same page is in the result files as `..._logbook.html`. "
                "There it also keeps the points you type."
            )
            logbook = gr.HTML()
            outputs = [
                state,
                result,
                note,
                files,
                selected,
                image,
                message,
                mark,
                grid,
                calls,
                outcome,
                logbook,
            ]
            jobs = [
                run.click(analyse, [video, limit, camera], outputs, api_name="review_darts"),
                selected.input(inspect, [state, selected, camera], [image, message, mark]),
                camera.input(picture, [state, selected, camera], image),
                save.click(save_call, [state, selected, mark], [state, grid, calls, outcome]),
            ]
            for control in (video, limit):
                control.change(clear, outputs=outputs, cancels=jobs)
        reviewing.change(lambda state: gr.Tab(interactive=state is None), reviewing, assisted)
    return demo


if __name__ == "__main__":
    launch(build_demo())
