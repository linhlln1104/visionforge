"""Explore sections on a recording, a still frame, in a lesson or with a live browser camera."""

import filecmp
from base64 import b64decode, b64encode
from io import BytesIO
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from drawing import preview
from PIL import Image
from pipeline import PaperConfig, PaperPipeline
from pydantic import Field

from core.app import launch, page_frame, preview_frame, run_upload, to_rgb
from core.config import StrictModel, load_config
from core.paths import ASSETS_DIR
from core.video import VideoInfo

DEFAULTS = load_config(Path(__file__).with_name("config.yaml"), PaperConfig)


def redraw(still, level):
    if still is None:
        return None
    image, sample, camera = still
    return to_rgb(preview(image, sample, camera, DEFAULTS.marker_id, level))


def choose(recording, frame, level):
    if recording is None:
        return None, None
    path, samples, camera = recording
    index = max(0, min(len(samples) - 1, int(frame) - 1))
    still = (preview_frame(path, index), samples[index], camera)
    return still, redraw(still, level)


def controls(count=0, selected=1):
    frame = gr.Slider(
        1,
        max(2, count),
        value=selected,
        step=1,
        interactive=count > 1,
        label="Frame number · release to load",
    )
    level = gr.Slider(
        0.45,
        2.55,
        value=1.5,
        step=0.01,
        interactive=bool(count),
        label="Plane position d · drag to slice the cube",
    )
    return frame, level


def analyse(video, progress=gr.Progress()):
    if not video:
        raise gr.Error("Choose a recorded video.")
    config = DEFAULTS.model_copy(update={"source": Path(video)}, deep=True)
    if config.page and not filecmp.cmp(video, DEFAULTS.source, shallow=False):
        config.page.title = config.page.note = ""  # both are about the sample
    pipeline = PaperPipeline(config)
    try:
        result = run_upload(pipeline, video, progress=progress)
    except (ValueError, RuntimeError, OSError, cv2.error) as exc:
        raise gr.Error(str(exc)) from exc
    s = result.summary
    samples = pipeline.samples
    # Prefer a large, legible marker with no jump warning.
    clear = [item for item in samples if item.status == "tracked"]
    selected = max(clear, key=lambda item: cv2.contourArea(item.points)).frame if clear else 1
    recording = (video, samples, pipeline.camera)
    still, view = choose(recording, selected, 1.5)
    note = (
        f"**{s['anchored_frames']} of {len(samples)} frames anchored** · "
        f"{s['lost_frames']} hidden · {s['unstable_frames']} pose jumps over 30°. "
    )
    if clear:
        note += f"Frame {selected} has the largest marker among frames without a jump warning."
    else:
        note += f"Show a single DICT_5X5_50 marker with ID {config.marker_id} and a white border."
    page = result.extras.get("page")
    return (
        page_frame(page, "The lesson") if page else "",
        str(result.video_path),
        note,
        [str(path) for path in (result.table_path, result.summary_path, page) if path],
        recording,
        *controls(len(samples), selected),
        still,
        view,
    )


def clear():
    return "", None, "", [], None, *controls(), None, None


class CameraFrame(StrictModel):
    image: str = Field(max_length=4_000_000)
    level: float = Field(ge=0.45, le=2.55)
    count: int = Field(ge=0, le=1_000_000)
    rotation: tuple[float, float, float] | None = None


def camera_frame(payload):
    """Process one bounded browser JPEG, keeping rotation history in the active tab."""
    data = CameraFrame.model_validate(payload)
    with Image.open(BytesIO(b64decode(data.image, validate=True)), formats=["JPEG"]) as im:
        w, h = im.size
        if min(w, h) < 16 or max(w, h) > 1280:
            raise ValueError("Unsupported webcam frame size.")
        image = cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)
    runner = PaperPipeline(DEFAULTS.model_copy(update={"device": "cpu"}))
    runner.start(VideoInfo(w, h, 0, None, realtime=True))
    if data.rotation is not None:
        r = np.asarray(data.rotation, dtype=float)
        if not np.isfinite(r).all() or np.linalg.norm(r) > np.pi + 1e-6:
            raise ValueError("Invalid previous camera orientation.")
        runner.previous = r.reshape(3, 1)
    sample = runner.track(image, data.count, 0, data.level)
    board = preview(image, sample, runner.camera, DEFAULTS.marker_id, data.level, live=True)
    note = {
        "lost": f"Cube hidden. Show one complete marker {DEFAULTS.marker_id} with white margins.",
        "unstable": "Pose jump over 30°. Hold the paper steady and check the orientation.",
        "tracked": f"Anchored to marker {DEFAULTS.marker_id}. Pose is approximate.",
    }
    return {
        "image": b64encode(cv2.imencode(".jpg", board)[1]).decode("ascii"),
        "note": note[sample.status],
        "rotation": None if runner.previous is None else runner.previous.ravel().tolist(),
    }


def webcam_view():
    gr.Markdown(
        "Print the square without cropping its white border. Allow camera access and "
        "show the paper in good light. Move the slider to change the section. "
        "Browser images go to the Gradio server for processing."
    )
    if DEFAULTS.marker_id == 37:
        gr.DownloadButton(
            "Print marker 37 (PNG)",
            value=str(ASSETS_DIR / "paper-geometry/marker-37.png"),
        )
    gr.HTML(
        html_template=Path(__file__).with_name("camera.html").read_text(encoding="utf-8"),
        js_on_load=Path(__file__).with_name("camera.js").read_text(encoding="utf-8"),
        server_functions=[camera_frame],
        css_template="""
          .desk {display:grid;grid-template-columns:1fr 2fr;gap:20px}
          .actions {display:flex;gap:10px}
          button {padding:9px 14px;font-weight:600;background:#11645c;color:white;border-radius:8px}
          button.stop {background:#903e25}
          button:disabled {opacity:.5}
          video,img,input {width:100%;margin-top:12px;border-radius:8px}
          video {background:#0f1b25;aspect-ratio:16/9;object-fit:contain}
          output {font-weight:bold;float:right}
          @media(max-width:760px){.desk{grid-template-columns:1fr}}
        """,
    )


def recording_view(lesson):
    with gr.Row():
        with gr.Column(scale=1):
            video = gr.Video(value=str(DEFAULTS.source), sources=["upload"], label="Recording")
            run = gr.Button("Run the sweep", variant="primary")
            reset = gr.Button("Restore sample")
            gr.Markdown(
                f"Use a short recording of a single DICT_5X5_50 marker, "
                f"ID {DEFAULTS.marker_id}. Pose is approximate."
            )
        with gr.Column(scale=2):
            movie = gr.Video(interactive=False, label="Automatic sweep")
            note = gr.Markdown()
    gr.Markdown(
        "## Freeze a frame and drag the plane\n"
        "Try d = 1, 1.5 and 2. The frame number appears on the left of the video. "
        "When tracking fails, the mathematical section still works."
    )
    recording = gr.State()
    still = gr.State()
    with gr.Row():
        frame, level = controls()
    view = gr.Image(interactive=False, label="Frozen view", format="webp")
    files = gr.File(interactive=False, label="Frame measurements and summary")
    outputs = [lesson, movie, note, files, recording, frame, level, still, view]
    run.click(analyse, video, outputs, api_name="slice_cube")
    frame.release(choose, [recording, frame, level], [still, view], trigger_mode="always_last")
    level.input(redraw, [still, level], view, show_progress="hidden", trigger_mode="always_last")
    video.input(clear, outputs=outputs, queue=False)
    reset.click(lambda: (str(DEFAULTS.source), *clear()), outputs=[video, *outputs], queue=False)


def build_demo():
    with gr.Blocks(title="visionforge - paper geometry") as demo:
        gr.Markdown(
            "# Paper geometry\n"
            "Can a cube have a six-sided cross section? Follow the gold plane through the "
            "wireframe. The right panel shows the section viewed straight on."
        )
        lesson = gr.HTML(render=False)
        with gr.Tab("Recorded video"):
            recording_view(lesson)
        with gr.Tab("Lesson"):
            gr.Markdown(
                "Eight questions about the cube, for one pupil or a class. Run the sweep on "
                "**Recorded video** first. Open `..._lesson.html` from the result files to keep "
                "the votes or to print the worksheet. Here nothing is kept."
            )
            lesson.render()
        with gr.Tab("Live camera"):
            webcam_view()
    return demo


if __name__ == "__main__":
    launch(build_demo())
