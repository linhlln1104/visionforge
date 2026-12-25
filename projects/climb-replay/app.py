"""Mark holds, then review a suggested moment with a few seconds of surrounding video."""

from pathlib import Path

import cv2
import gradio as gr
from logic import parse_route
from pipeline import ClimbReplayConfig, ClimbReplayPipeline, export_cue, load_route

from core.app import launch, page_frame, preview_frame, result_outputs, run_upload, to_rgb
from core.config import load_config

DEFAULTS = load_config(Path(__file__).with_name("config.yaml"), ClimbReplayConfig)


def marked(image, points):
    """Use source pixels throughout. Gradio maps clicks back to the native resolution."""
    view = image.copy()
    if points:
        try:
            route = parse_route(points, image.shape[1], image.shape[0])
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        size = max(8, round(image.shape[0] / 67))
        for key, center in zip(route.ids, route.centers, strict=True):
            x, y = map(round, center)
            cv2.circle(view, (x, y), size, (15, 27, 39), 4, cv2.LINE_AA)
            cv2.circle(view, (x, y), size, (84, 230, 200), 2, cv2.LINE_AA)
            tx = x + size + 3 if x < image.shape[1] / 2 else x - 4 * size
            cv2.rectangle(view, (tx, y - size), (tx + 3 * size, y + size), (15, 27, 39), -1)
            cv2.putText(
                view,
                str(key),
                (tx + 3, y + size // 2),
                0,
                size / 22,
                (248, 250, 250),
                max(1, size // 8),
                cv2.LINE_AA,
            )
        return view, f"**{len(route.ids)} hand holds** mapped."
    return view, "Click the centre of each hand hold in the image first."


def prepare(upload):
    frame = to_rgb(preview_frame(upload or DEFAULTS.source))
    data = [] if upload else load_route(DEFAULTS)
    return frame, data, *marked(frame, data)


def add_point(image, data, evt: gr.SelectData):
    if isinstance(data, dict):
        raise gr.Error("The sample has a fixed route. Upload your own climb to mark holds.")
    points = [*data, list(map(int, evt.index[:2]))]
    return points, *marked(image, points)


def undo(image, data):
    points = data[:-1] if isinstance(data, list) else data
    return points, *marked(image, points)


def play(state, key):
    if not state or key not in state["choices"]:
        raise gr.Error("Choose a suggestion from the completed run.")
    return str(export_cue(state["video"], state["choices"][key], state["fps"]))


def analyse(upload, data, padding, progress=gr.Progress()):
    # Never carry a previous recording's pixel coordinates across an upload.
    if upload and (not isinstance(data, list) or not data):
        raise gr.Error("Mark the holds on the first frame of your upload.")
    config = DEFAULTS.model_copy(
        update={
            "source": Path(upload) if upload else DEFAULTS.source,
            "padding_s": padding,
        }
    )
    if upload and config.page:  # the note is about the sample
        config.page = config.page.model_copy(update={"note": ""})
    try:
        pipe = ClimbReplayPipeline(config, route_data=data if upload else None)
        result = run_upload(pipe, config.source, progress=progress)
    except (OSError, ValueError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc
    choices = {}
    for row in result.table:
        key = f"Hold {row['hold']} · {row['hand']} · {row['first_s']:.2f} s · frame {row['first']}"
        if row["review_frames"]:
            key += f" · check {row['review_frames']} inferred frames"
        choices[key] = row
    state = {"video": result.video_path, "fps": result.info.fps, "choices": choices}
    first = next(iter(choices), None)
    note = (
        f"**{len(choices)} suggestions** in {result.frames} frames. "
        "Keep the full video available. A pause near a hold can be missed or start early."
    )
    return (
        state,
        gr.Dropdown(choices=list(choices), value=first, interactive=bool(choices)),
        play(state, first) if first else None,
        note,
        *result_outputs(result),
        page_frame(result.extras["logbook"], "Climb log") if "logbook" in result.extras else "",
    )


def clear():
    empty = gr.Dropdown(choices=[], value=None, interactive=False)
    return None, empty, None, "", None, None, [], ""


def build_demo():
    frame, points, view, tip = prepare(None)
    with gr.Blocks(title="visionforge - climb replay") as demo:
        gr.Markdown(
            "# Climb replay\n"
            "Choose **Find hand cues** to analyse the sample, then select a hold and hand. "
            "The circles suggest where to look. They cannot confirm a grip or measure force."
        )
        image, data, state = gr.State(frame), gr.State(points), gr.State()
        with gr.Row():
            with gr.Column(scale=2):
                upload = gr.File(
                    label="Own recording (optional)", file_types=["video"], type="filepath"
                )
                gr.Markdown("Use one climber and a fixed camera. On uploads, click each hand hold.")
                wall = gr.Image(
                    view,
                    label="Route map",
                    height=485,
                    interactive=False,
                    type="numpy",
                    format="png",
                )
                status = gr.Markdown(tip)
                undo_btn = gr.Button("Undo last point")
            with gr.Column(scale=3):
                pad = gr.Slider(
                    0,
                    10,
                    step=0.5,
                    value=DEFAULTS.padding_s,
                    label="Seconds before and after each cue",
                )
                run = gr.Button("Find hand cues", variant="primary")
                note = gr.Markdown()
                choice = gr.Dropdown(
                    choices=[], label="Hold · hand · time · first frame", interactive=False
                )
                clip = gr.Video(label="Selected cue with context")
        full = gr.Video(label="Full replay · check for missed moments here")
        table = gr.Dataframe(label="Suggestions in video order", interactive=False)
        files = gr.File(label="Download the JSON, the CSV and the climb log", file_count="multiple")
        gr.Markdown(
            "## The climb log\nEvery contact with its moment in the replay. The same page is in "
            "the files as `..._logbook.html`. There it also keeps the answers."
        )
        logbook = gr.HTML()
        outputs = [state, choice, clip, note, full, table, files, logbook]
        upload.change(prepare, upload, [image, data, wall, status]).then(clear, None, outputs)
        wall.select(add_point, [image, data], [data, wall, status]).success(clear, None, outputs)
        undo_btn.click(undo, [image, data], [data, wall, status]).then(clear, None, outputs)
        run.click(analyse, [upload, data, pad], outputs)
        choice.input(play, [state, choice], clip)
    return demo


if __name__ == "__main__":
    launch(build_demo())
