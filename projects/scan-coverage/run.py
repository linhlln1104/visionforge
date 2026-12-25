"""Compare the largest angular gap in two sparse reconstructions."""

from pathlib import Path

from pipeline import ScanConfig, ScanPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline
from core.video import LiveSource


def main():
    parser = base_parser(__doc__, Path(__file__).with_name("config.yaml"))
    parser.add_argument("--reconstruction", type=Path, help="matched scan.json from prepare.py")
    args = parser.parse_args()
    if isinstance(args.source, LiveSource):
        parser.error("This project requires a recorded file.")
    if args.weights or args.confidence is not None:
        parser.error("This project does not use model weights.")
    overrides = overrides_from_args(args)
    overrides["device"] = overrides.pop("model.device", None)
    if args.reconstruction:
        overrides["reconstruction"] = args.reconstruction.resolve()
    try:
        config = load_config(args.config, ScanConfig, overrides)
        if args.source and config.page:
            for name in {"title", "note"} - {key.removeprefix("page.") for key in overrides}:
                setattr(config.page, name, "")  # both are about the sample
        result = run_pipeline(
            ScanPipeline(config),
            config.source,
            config.output_dir,
            show=config.show,
            progress=print_progress,
            max_frames=config.max_frames,
        )
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))
    for row in result.table:
        print(
            row["stage"], f"{row['gap_deg']} deg" if row["gap_deg"] is not None else row["status"]
        )
    print_result(result)
    if "page" in result.extras:
        print(f"open     {result.extras['page']}")


if __name__ == "__main__":
    main()
