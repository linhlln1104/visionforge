"""Suggest moments to review when the climber's hands approach mapped holds."""

from pathlib import Path

from pipeline import ClimbReplayConfig, ClimbReplayPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline


def main():
    parser = base_parser(__doc__, Path(__file__).with_name("config.yaml"))
    parser.add_argument("--route", type=Path, help="JSON of hand hold centres in source pixels.")
    parser.add_argument("--hold", type=int, help="Export review clips for this hold ID.")
    args = parser.parse_args()
    changes = overrides_from_args(args)
    if args.route:
        changes["route"] = str(args.route.resolve())
    changes["hold"] = args.hold
    config = load_config(args.config, ClimbReplayConfig, changes)
    if args.source and config.page and "page.note" not in changes:
        config.page.note = ""  # the note is about the sample
    try:
        result = run_pipeline(
            ClimbReplayPipeline(config),
            config.source,
            config.output_dir,
            max_frames=config.max_frames,
            show=config.show,
            progress=print_progress,
        )
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print_result(result)
    if config.hold is not None and not any(name.startswith("hold ") for name in result.extras):
        print(f"No suggestions at hold {config.hold}. Check the full replay.")
    print(f"Pose on {result.summary['inference_device']}. {result.summary['note']}")
    if "logbook" in result.extras:
        print(f"open    {result.extras['logbook']}")


if __name__ == "__main__":
    main()
