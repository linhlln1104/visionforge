"""Build a synopsis and inspect any track in its original context."""

from __future__ import annotations

import filecmp
from functools import lru_cache
from pathlib import Path

import gradio as gr
from pipeline import SynopsisConfig, SynopsisPipeline, coverage_message, write_review

from core.annotate import draw_polygons
from core.app import launch, page_frame, preview_frame, run_upload, to_rgb
from core.config import load_config
from core.models import build_segmenter
from core.turning import gates_to_yaml, parse_gates

DEFAULTS = load_config(Path(__file__).with_name("config.yaml"), SynopsisConfig)
GATES = gates_to_yaml(DEFAULTS.gates)
COLUMNS = ["vehicle", "class", "origin", "destination", "status", "first_seen_s",
           "last_seen_s", "missing_frames", "partial_frames", "tracker_ids"]


@lru_cache(maxsize=1)
def detector():
    return build_segmenter(DEFAULTS.model)


def gates_for(text):
    try:
        return parse_gates(text or "")
    except ValueError as exc:
        raise gr.Error(str(exc)) from None


def preview(video, text):
    if not video:
        return None
    frame = preview_frame(video)
    h, w = frame.shape[:2]
    zones = gates_for(text)
    return to_rgb(draw_polygons(frame, [g.to_pixels(w, h) for g in zones],
                                labels=[g.name for g in zones]))


def analyse(video: str | None, text: str, limit: float, gap: int, progress=gr.Progress()):
    if not video:
        raise gr.Error("Choose a video first.")
    settings = DEFAULTS.synopsis.model_copy(update={"gap_px": int(gap)})
    cfg = DEFAULTS.model_copy(update={"gates": gates_for(text), "synopsis": settings})
    if cfg.page and not filecmp.cmp(video, DEFAULTS.source, shallow=False):
        cfg.page = cfg.page.model_copy(update={"title": "", "note": ""})  # about the sample
    progress(0, desc="Loading model")
    pipe = SynopsisPipeline(cfg, detector())
    result = run_upload(pipe, video, max_seconds=limit, progress=progress)
    rows = result.table
    s = result.summary
    message = (f"**{s['mode'].title()}** · {s['source_s']:.2f} s to {s['replay_s']:.2f} s. "
               f"{s['notice']}\n\n{coverage_message(s)}")
    if s["mode"] == "composite":
        message += (f"\n\nSaved {s['saved_pct']:.1f}% of the time. "
                    f"Flagged {s['flagged_patches']} possibly partial views. "
                    f"Left {s['labels']['omitted']} labels in the index only.")
    choices = [(f"#{r['vehicle']}   {r['first_seen_s']:.2f}–{r['last_seen_s']:.2f} s"
                f"   {r['origin'] or '?'} → {r['destination'] or '?'}   ({r['status']})",
                str(r["vehicle"])) for r in rows]
    data = {"headers": COLUMNS, "data": [[r[c] for c in COLUMNS] for r in rows]}
    files = [result.summary_path, result.table_path, *result.extras.values()]
    state = {"path": video, "folder": str(result.video_path.parent), "rows": rows,
             "length": result.frames}
    page = result.extras.get("review page")
    return (str(result.video_path), message, data, [str(path) for path in files], state,
            gr.update(choices=choices, value=None, interactive=bool(rows)), None,
            page_frame(page, "Synopsis review", 900) if page else "")


def original_window(key, state):
    """The selected id indexes this session's results. Never use user text as a path."""
    if not state or key is None:
        return None
    row = next((r for r in state["rows"] if str(r["vehicle"]) == key), None)
    if row is None:
        raise gr.Error("Select a track from the current result.")
    clip = Path(state["folder"]) / f"vehicle_{row['vehicle']}.mp4"
    return str(write_review(Path(state["path"]), row, state["length"], clip))


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - video synopsis") as demo:
        gr.Markdown(
            "# Video synopsis\n"
            "Review complete journeys at a fixed junction. **The composite combines different "
            "times.** A vehicle's clock refers to the source, and its neighbours may have "
            "passed seconds earlier. An amber **!** flags a possible obstruction. "
            "Select an ID to check the original before interpreting any interaction. "
            "Use a short recording with a fixed frame rate."
        )
        state = gr.State()
        with gr.Row():
            with gr.Column():
                video = gr.Video(value=str(DEFAULTS.source), sources=["upload"],
                                 label="Original recording")
                with gr.Accordion("Change the gates for a different camera", open=False):
                    text = gr.Code(value=GATES, language="yaml", lines=6,
                                   label="One gate per road, as fractions of the image")
                    with gr.Row():
                        show = gr.Button("Preview gates")
                        reset = gr.Button("Restore sample gates")
                    zones = gr.Image(label="Gates", interactive=False)
                with gr.Row():
                    limit = gr.Slider(5, 120, value=40, step=5, label="First seconds to read")
                    gap = gr.Slider(0, 64, value=DEFAULTS.synopsis.gap_px, step=1,
                                    label="Space between vehicles (px)")
                run = gr.Button("Make synopsis", variant="primary")
            with gr.Column():
                result = gr.Video(label="Composite or full original interval", interactive=False)
                message = gr.Markdown()
                choice = gr.Dropdown(label="Review a vehicle in the original",
                                     choices=[], interactive=False)
                original = gr.Video(label="Original view with up to 1 s of context on each side",
                                    interactive=False)
        table = gr.Dataframe(label="Vehicle index including unfinished tracks", interactive=False)
        files = gr.File(label="Summary, frame index and review page", interactive=False)
        gr.Markdown("## The review page\nThe composite next to the original, when there is a "
                    "composite. The same page is in the files as `..._synopsis.html`: there it "
                    "also keeps the case.")
        page = gr.HTML()
        gr.Examples(examples=[[str(DEFAULTS.source), GATES]], inputs=[video, text],
                    label="Sample recording and gates")
        show.click(preview, inputs=[video, text], outputs=zones, api_visibility="private")
        reset.click(lambda: GATES, outputs=text, api_visibility="private")
        run.click(analyse, [video, text, limit, gap],
                  [result, message, table, files, state, choice, original, page],
                  api_name="analyse")
        choice.input(original_window, [choice, state], original, api_visibility="private")
    return demo


if __name__ == "__main__":
    launch(build_demo())
