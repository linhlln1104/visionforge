"""Map relative extension of a single marked tensile specimen."""

from pathlib import Path

from pipeline import StrainConfig, StrainPipeline
from specimen_page import read_gauges

from core.cli import base_parser, overrides_from_args, print_progress
from core.config import load_config
from core.runner import run_pipeline


def main():
    parser = base_parser(__doc__, Path(__file__).with_name("config.yaml"))
    parser.add_argument("--gauges", type=Path, metavar="FILE",
                        help="gauges saved on the specimen page of another test")
    args = parser.parse_args()
    if args.weights or args.confidence is not None:
        parser.error("This project uses image tracking without a model.")
    changes = overrides_from_args(args)
    changes["device"] = changes.pop("model.device", None)
    try:
        if args.gauges:
            changes["page.gauges"] = read_gauges(args.gauges)
        config = load_config(args.config, StrainConfig, changes)
        if args.source and config.page:
            config.page = config.page.for_other_video(changes)
        result = run_pipeline(
            StrainPipeline(config),
            config.source,
            config.output_dir,
            max_frames=config.max_frames,
            show=config.show,
            progress=print_progress,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    s = result.summary
    print(f"Patch matching on {s['correlation_device']}. Optical flow on CPU.")
    print(
        f"{result.frames} frames in {result.seconds:.2f}s. "
        f"{s['reported']} reported, {s['withheld']} withheld after the reference."
    )
    print(s["note"])
    for p in (result.video_path, result.summary_path, result.table_path, *result.extras.values()):
        print(p)
    if "specimen page" in result.extras:
        print(f"open    {result.extras['specimen page']}")


if __name__ == "__main__":
    main()
