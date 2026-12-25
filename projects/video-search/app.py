"""Gradio demo: index a video once, then search it as often as you like.

    python projects/video-search/app.py
"""

from __future__ import annotations

import tempfile
from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from library import clip_names, index_videos, write_library
from logic import VideoIndex, Vocabulary, moment_rows, name_rows, parse_queries
from pipeline import VideoSearchConfig, VideoSearchPipeline, index_vocabulary
from results import answer, write_outputs

from core.app import launch, page_frame, run_upload
from core.config import load_config
from core.paths import ASSETS_DIR
from core.video import video_info

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", VideoSearchConfig)
LIBRARY = load_config(HERE / "library.yaml", VideoSearchConfig)
MOST_VIDEOS, MOST_SECONDS, MOST_MB = 12, 900, 150
VOCABULARY = Vocabulary.from_file()
MODELS = [
    ("yoloe-26n-seg-pf.pt - prompt-free, nano", "yoloe-26n-seg-pf.pt"),
    ("yoloe-26s-seg-pf.pt - prompt-free, small", "yoloe-26s-seg-pf.pt"),
]
SAMPLES = ["queue-monitor", "turning-counts", "platform-safety", "zone-dwell-time",
           "wildlife-monitor", "footfall-heatmap"]


@lru_cache(maxsize=2)
def get_segmenter(weights: str):
    """Build (and keep) the model so repeated indexing does not reload the weights."""
    from core.models import build_segmenter

    names = index_vocabulary(list(DEFAULTS.model.classes), VOCABULARY)
    return build_segmenter(DEFAULTS.model.model_copy(update={"weights": weights,
                                                             "classes": names}))


def names_table(index_path: str | None, confidence: float) -> pd.DataFrame:
    if not index_path:
        return pd.DataFrame(columns=["name", "frames", "share_pct", "first_s", "last_s"])
    rows = name_rows(VideoIndex.load(index_path), confidence, DEFAULTS.search.list_limit)
    return pd.DataFrame([{key: row[key] for key in ("name", "frames", "share_pct", "first_s",
                                                    "last_s")} for row in rows])


def build_index(video: str | None, weights: str, every_s: float, max_seconds: float,
                progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click a sample) first.")
    progress(0, desc="Loading model")
    try:
        segmenter = get_segmenter(weights)
    except (ValueError, RuntimeError) as error:
        raise gr.Error(str(error)) from None
    config = DEFAULTS.model_copy(update={
        "index": DEFAULTS.index.model_copy(update={"every_s": every_s})})
    pipeline = VideoSearchPipeline(config, segmenter=segmenter)
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    index_path = str(result.extras["index"])
    info = result.summary["index"]
    size = Path(index_path).stat().st_size / 1024
    status = (f"**Indexed** {info['seconds']:.1f} s of video: "
              f"{result.summary['sampling']['sampled_frames']} frames looked at, "
              f"{info['detections']:,} detections under {info['names']} names "
              f"({size:.0f} KB index, {result.seconds:.0f} s). Now type what to look for.")
    files = [index_path, str(result.extras["names"]), str(result.video_path)]
    return (index_path, video, status, names_table(index_path, DEFAULTS.search.confidence),
            files)


def run_search(index_path: str | None, video: str | None, queries: str, confidence: float,
               follow: bool, video_mode: str):
    if not index_path:
        raise gr.Error("Index a video first (button above).")
    wanted = parse_queries(queries)
    if not wanted:
        raise gr.Error("Type at least one thing to look for, e.g. 'bus, trash can'.")
    settings = DEFAULTS.search.model_copy(update={
        "confidence": confidence, "follow_tracks": 0.2 if follow else None}).moment_settings()
    found = answer(index_path, wanted, settings, VOCABULARY)
    output_dir = Path(index_path).parent
    stem = Path(index_path).name.removesuffix("_index.json")
    files = write_outputs(found, output_dir, stem, Path(video) if video else None, settings,
                          video_mode=video_mode, pad_s=DEFAULTS.search.pad_s,
                          columns=DEFAULTS.search.columns)
    messages = "\n".join(f"- {r.message}" for r in found.results)
    headline = f"{messages}\n\nAnswered in {found.seconds * 1000:.0f} ms from the index."
    return (headline, pd.DataFrame(moment_rows(found.results)), str(files["sheet"]),
            str(files["timeline"]), str(files["video"]) if "video" in files else None,
            [str(path) for label, path in files.items() if label != "video"])


def build_page(files: list[str] | None, progress=gr.Progress()):
    """Index every video and put them into one search page."""
    videos = [Path(file) for file in files or []]
    if not videos:
        raise gr.Error("Add at least one video (or click the samples) first.")
    seconds = sum(info.duration or 0 for info in map(video_info, videos))
    megabytes = sum(video.stat().st_size for video in videos) / 1e6
    if len(videos) > MOST_VIDEOS or seconds > MOST_SECONDS or megabytes > MOST_MB:
        raise gr.Error(f"At most {MOST_VIDEOS} videos, {MOST_SECONDS // 60} minutes and "
                       f"{MOST_MB} MB here; run.py --config library.yaml has no such limit.")
    progress(0, desc="Loading model")
    try:
        segmenter = get_segmenter(LIBRARY.model.weights)
    except (ValueError, RuntimeError) as error:
        raise gr.Error(str(error)) from None
    folder = Path(tempfile.mkdtemp(prefix="visionforge-library-"))
    names = clip_names(videos)
    if any(len(name) > 60 for name in names):  # uploads of the same name, in folders named by hash
        names = [f"{number}-{video.stem}" for number, video in enumerate(videos, 1)]
    done = iter(range(1, len(videos) + 1))
    indexes = index_videos(
        VideoSearchPipeline(LIBRARY, segmenter=segmenter), videos, names, folder,
        progress=lambda text: progress(next(done) / (len(videos) + 1), desc=text))
    # the page in this window cannot reach files on the disk: the videos go into it
    page = LIBRARY.library.page.model_copy(update={"note": "", "embed_mb": MOST_MB})
    out, facts = write_library(folder / "search.html",
                               LIBRARY.library.model_copy(update={"page": page}), videos, names,
                               indexes, LIBRARY.search.moment_settings(), VOCABULARY)
    status = (f"{facts['videos']} videos, {facts['seconds']:.0f} s, "
              f"{facts['frames_looked_at']:,} frames looked at, {facts['names']} names seen. "
              "Marks made here are lost when the window closes; the downloaded page keeps them.")
    return page_frame(out, "Video search"), str(out), status


def library_tab() -> None:
    gr.Markdown("Add recordings, then type a word on the page below: every moment it is in view, "
                "from all of them. Click a moment to watch it; say whether it is right.")
    files = gr.File(label="Videos", file_count="multiple", file_types=["video"])
    with gr.Row():
        button = gr.Button("Make them searchable", variant="primary")
        samples = gr.Button("Use six sample videos instead (from other projects)")
    status = gr.Markdown()
    page = gr.HTML()
    download = gr.File(label="The page as one file", interactive=False)
    button.click(build_page, inputs=[files], outputs=[page, download, status],
                 api_name="library")
    samples.click(lambda progress=gr.Progress(): build_page(
        [str(ASSETS_DIR / name / "sample.mp4") for name in SAMPLES], progress),
        outputs=[page, download, status], api_name="library_samples")


def single_tab() -> None:
    index_state = gr.State(None)
    video_state = gr.State(None)
    with gr.Row():
        with gr.Column():
            video = gr.Video(label="Video", sources=["upload"])
            gr.Examples(examples=[[str(ASSETS_DIR / name / "sample.mp4")]
                                  for name in SAMPLES], inputs=[video],
                        label="Sample videos (from other projects)")
            with gr.Row():
                weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                every = gr.Slider(0.1, 2.0, value=DEFAULTS.index.every_s, step=0.05,
                                  label="Look at one frame every (s)")
            max_seconds = gr.Slider(0, 600, value=120, step=10,
                                    label="Index at most (seconds, 0 = whole video)")
            index_button = gr.Button("Index", variant="primary")
            status = gr.Markdown("Not indexed yet.")
        with gr.Column():
            names = gr.Dataframe(label="Seen in this video (most frequent first) - "
                                       "often the best way to find what to ask for",
                                 interactive=False)
    with gr.Row():
        queries = gr.Textbox(value=", ".join(DEFAULTS.search.queries),
                             label="Look for (comma-separated)", scale=3)
        confidence = gr.Slider(0.1, 0.9, value=DEFAULTS.search.confidence, step=0.05,
                               label="Confidence", scale=1)
    with gr.Row():
        follow = gr.Checkbox(value=False, label="Follow linked objects across their "
                                                "other names")
        video_mode = gr.Radio(["none", "moments", "full"], value="moments",
                              label="Result video")
        search_button = gr.Button("Search", variant="primary")
    headline = gr.Markdown()
    moments = gr.Dataframe(label="Moments", interactive=False)
    with gr.Row():
        sheet = gr.Image(label="Best frame of each moment", interactive=False)
        strip = gr.Image(label="Timeline", interactive=False)
    result_video = gr.Video(label="Result video", interactive=False)
    files = gr.File(label="Files (index, names, moments, answers, images)",
                    interactive=False)

    video.change(lambda: (None, None, "Not indexed yet.", names_table(None, 0.3)),
                 outputs=[index_state, video_state, status, names])
    index_button.click(build_index, inputs=[video, weights, every, max_seconds],
                       outputs=[index_state, video_state, status, names, files])
    search_button.click(run_search,
                        inputs=[index_state, video_state, queries, confidence, follow,
                                video_mode],
                        outputs=[headline, moments, sheet, strip, result_video, files])
    queries.submit(run_search,
                   inputs=[index_state, video_state, queries, confidence, follow,
                           video_mode],
                   outputs=[headline, moments, sheet, strip, result_video, files])


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - video search") as demo:
        gr.Markdown(
            "# Video search\n"
            "**Index once, search many times.** The prompt-free YOLOE model looks at a few "
            "frames per second and stores everything it sees under its own names (a "
            "vocabulary of 4,585 names). Then every search is answered from that index in "
            "milliseconds, without the model: type kinds of objects (`bus`, `trash can`, "
            "`dog`, `backpack`), not phrases, colours or actions. It finds kinds of objects, "
            "never a particular person; names describing people by gender, age, ethnicity, "
            "religion or appearance are not searchable."
        )
        with gr.Tab("Many videos, one search page"):
            library_tab()
        with gr.Tab("One video, step by step"):
            single_tab()
    return demo


if __name__ == "__main__":
    launch(build_demo())
