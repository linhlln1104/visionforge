"""Review meter-recorded drops and their matching camera frames."""

from pathlib import Path

import gradio as gr
import pandas as pd
from logic import gaps, load_meter
from pipeline import SolarConfig, SolarEventPipeline

from core.app import launch, page_frame, run_upload
from core.config import load_config
from core.review import matches_sample

DEFAULTS = load_config(Path(__file__).with_name("config.yaml"), SolarConfig)
HEADERS = [
    "event",
    "before",
    "after",
    "before_kw",
    "after_kw",
    "loss_kw",
    "before_offset_s",
    "after_offset_s",
]


def describe_gaps(intervals):
    if not intervals:
        return ""
    message = (
        f"**Missing data · {sum(g.minutes for g in intervals)} min**  "
        "\nPurple bands mark missing minutes. Times below are inclusive."
        "\n\n|First minute|Last minute|Reason|\n|---|---|---|"
    )
    for g in intervals[:8]:
        message += f"\n|{g.start:%Y-%m-%d %H:%M}|{g.end:%Y-%m-%d %H:%M}|{g.reason}|"
    if len(intervals) > 8:
        message += (
            f"\n\nShowing 8 of {len(intervals)} intervals. Download the gaps CSV after review."
        )
    return message


def choose_event(name, cards):
    return (cards or {}).get(name)


def logbook_settings(video, meter):
    """The page's note describes the sample: leave it out for any other video or meter file."""
    sample = Path(meter).read_bytes() == DEFAULTS.meter.read_bytes() and matches_sample(
        Path(video), load_meter(DEFAULTS.meter)[1]
    )
    if sample or DEFAULTS.page is None:
        return DEFAULTS.page
    return DEFAULTS.page.model_copy(update={"note": ""})


def analyse(video, meter, threshold, progress=gr.Progress()):
    if not video or not meter:
        raise gr.Error("Choose both the recording and its meter CSV.")
    try:
        config = SolarConfig(
            source=Path(video),
            meter=Path(meter),
            output_dir=DEFAULTS.output_dir,
            threshold_kw=threshold,
            page=logbook_settings(video, meter),
        )
        pipeline = SolarEventPipeline(config)
        result = run_upload(pipeline, video, progress=progress)
    except (ValueError, OSError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc
    s = result.summary
    message = (
        f"**{s['events']} measured drops** across {s['valid_windows']} complete windows. "
        f"Skipped {s['skipped_windows']} windows with missing inputs. "
        f"Threshold {threshold:g} kW over 5 minutes. "
    )
    if not s["video_checksum_verified"]:
        message += "**CSV has no checksum.** Check that its clock matches the video. "
    if not s["valid_windows"]:
        message += "The recording needs at least six consecutive readings."
    elif not result.table:
        message += "No drop reached the threshold."
    else:
        message += f"The largest drop was **{s['largest_drop_kw']:.2f} kW**."
    message += (
        f"\n\nCamera timestamps supplied for {s['camera_timestamps']} of "
        f"{s['frames_processed']} frames. Offsets are camera time minus meter time in seconds."
    )
    if pipeline.gaps:
        message += "\n\n" + describe_gaps(pipeline.gaps)
    cards = {}
    for row in sorted(result.table, key=lambda r: -r["loss_kw"]):
        start = row["before"].replace("T", " ")[:16]
        label = f"#{row['event']:02d}   {start}   /   -{row['loss_kw']:.2f} kW"
        cards[label] = str(result.extras[f"drop_{row['event']:02d}"])
    first = next(iter(cards), None)
    menu = gr.Dropdown(choices=list(cards), value=first, interactive=bool(cards))
    files = [result.summary_path, result.table_path, *result.extras.values()]
    return (
        str(result.video_path),
        message,
        menu,
        cards,
        choose_event(first, cards),
        pd.DataFrame(result.table, columns=HEADERS),
        [str(p) for p in files],
        page_frame(result.extras["logbook"], "Solar plant logbook")
        if "logbook" in result.extras
        else "",
    )


def clear(message=""):
    return (
        None,
        message,
        gr.Dropdown(choices=[], value=None),
        {},
        None,
        pd.DataFrame(columns=HEADERS),
        [],
        "",
    )


def preview_meter(path):
    """A preflight, before the video and checksum have been verified."""
    if not path:
        return clear()
    try:
        rows, _ = load_meter(Path(path))
    except (OSError, ValueError) as exc:
        return clear(f"**CSV error**  {exc}")
    note = describe_gaps(gaps(rows)) or "No missing minutes in the CSV."
    return clear(f"**CSV preview** · {len(rows)} rows. Video pairing pending.\n\n{note}")


def build_demo():
    with gr.Blocks(title="visionforge - solar event review") as demo:
        gr.Markdown(
            "# Solar event review\n"
            "Match recorded power drops to sky images. Orange markers show the start of each "
            "selected five-minute interval. The meter records the drop. The photos show the "
            "sky at the time, without attributing a cause."
        )
        with gr.Row():
            with gr.Column(scale=2):
                video = gr.Video(value=str(DEFAULTS.source), sources=["upload"], label="Time lapse")
                meter = gr.File(value=str(DEFAULTS.meter), file_types=[".csv"], label="Meter CSV")
                threshold = gr.Number(
                    value=DEFAULTS.threshold_kw, label="Minimum 5-minute drop (kW)"
                )
                run = gr.Button("Find measured drops", variant="primary")
                reset = gr.Button("Restore the Stanford sample")
                with gr.Accordion("Use your own recording", open=False):
                    gr.Markdown(
                        "Upload a time lapse and a matching CSV, one row per frame. "
                        "Use whole local minutes in increasing order. Leave kW blank for "
                        "a missing reading. The optional camera_timestamp column uses "
                        "YYYY-MM-DD HH:MM:SS. Leave unknown camera times blank. "
                        "The sample CSV is linked to the sample video.\n"
                        "```csv\nframe,timestamp,kw\n0,2025-04-01 12:00,13.2\n"
                        "1,2025-04-01 12:01,12.8\n```"
                    )
            with gr.Column(scale=3):
                output = gr.Video(interactive=False, label="Meter trace and recording")
                note = gr.Markdown()
                event = gr.Dropdown(choices=[], label="Compare an event, largest first")
                cards = gr.State({})
                pair = gr.Image(interactive=False, label="Start and five minutes later")
        table = gr.Dataframe(
            headers=HEADERS, interactive=False, label="Measured drops in time order"
        )
        files = gr.File(interactive=False, label="Download tables, summary and comparisons")
        gr.Markdown(
            "## The logbook\nThe same page is in the files as `..._logbook.html`. "
            "There it also keeps the answers."
        )
        page = gr.HTML()
        outputs = [output, note, event, cards, pair, table, files, page]
        run.click(analyse, [video, meter, threshold], outputs, api_name="review_solar_events")
        event.input(choose_event, [event, cards], pair)
        video.input(lambda: (None, *clear()), outputs=[meter, *outputs], queue=False)
        meter.change(preview_meter, inputs=meter, outputs=outputs, queue=False)
        threshold.input(lambda: clear(), outputs=outputs, queue=False)
        reset.click(
            lambda: (str(DEFAULTS.source), str(DEFAULTS.meter), DEFAULTS.threshold_kw, *clear()),
            outputs=[video, meter, threshold, *outputs],
            queue=False,
        )
    return demo


if __name__ == "__main__":
    launch(build_demo())
