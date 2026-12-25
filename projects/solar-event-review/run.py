"""Review measured five-minute power drops against time-lapse images."""

from pathlib import Path

from pipeline import SolarConfig, SolarEventPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline
from core.video import LiveSource


def main():
    parser = base_parser(__doc__, Path(__file__).with_name("config.yaml"))
    parser.add_argument("--meter", type=Path, help="matching CSV with frame,timestamp,kw")
    args = parser.parse_args()
    if isinstance(args.source, LiveSource):
        parser.error("This project requires a recorded file.")
    if args.weights or args.confidence is not None or args.device not in (None, "auto", "cpu"):
        parser.error("Measured power review uses CPU only. There are no model weights.")
    overrides = overrides_from_args(args)
    overrides.pop("model.device", None)
    if args.meter:
        overrides["meter"] = args.meter.resolve()
    try:
        config = load_config(args.config, SolarConfig, overrides)
        if (args.source or args.meter) and config.page and "page.note" not in overrides:
            config.page.note = ""  # the note is about the sample
        result = run_pipeline(
            SolarEventPipeline(config),
            config.source,
            config.output_dir,
            show=config.show,
            progress=print_progress,
            max_frames=config.max_frames,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    summary = result.summary
    if not summary["video_checksum_verified"]:
        print("CSV has no video checksum. Check that its timestamps match this recording.")
    print(
        f"{summary['events']} measured drops across {summary['valid_windows']} valid windows. "
        f"{summary['skipped_windows']} skipped due to missing inputs."
    )
    print_result(result)
    if "logbook" in result.extras:
        print(f"open     {result.extras['logbook']}")


if __name__ == "__main__":
    main()
