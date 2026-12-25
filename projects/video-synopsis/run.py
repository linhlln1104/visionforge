"""Condense complete movements in a fixed-camera, constant-frame-rate video file."""

from pathlib import Path

from pipeline import SynopsisConfig, SynopsisPipeline, coverage_message, write_review

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline
from core.video import LiveSource

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__, HERE / "config.yaml")
    parser.add_argument("--review", type=int, metavar="ID",
                        help="also extract the original interval for this vehicle")
    args = parser.parse_args()
    overrides = overrides_from_args(args)
    config = load_config(args.config, SynopsisConfig, overrides)
    if args.source and config.page:  # title and note are about the sample
        for field in ("title", "note"):
            if f"page.{field}" not in overrides:
                setattr(config.page, field, "")
    if isinstance(config.source, LiveSource):
        parser.error("Video synopsis requires a local video file")
    print("Use a fixed frame rate. The replay is timed in frames at the source's nominal fps.")
    pipeline = SynopsisPipeline(config)
    print(f"{config.model.weights} on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir, show=config.show,
                          max_frames=config.max_frames, progress=print_progress)
    print_result(result)
    s = result.summary
    print(f"{s['mode']}   {s['source_s']}s -> {s['replay_s']}s   {s['notice']}")
    print(coverage_message(s))
    if args.review is not None:
        row = next((r for r in result.table if r["vehicle"] == args.review), None)
        if row is None:
            parser.error(f"Vehicle #{args.review} is absent from this run")
        dest = config.output_dir / f"{config.source.stem}_vehicle_{args.review}.mp4"
        print("Review", write_review(config.source, row, result.frames, dest))
    if "review page" in result.extras:
        print(f"open  {result.extras['review page']}")


if __name__ == "__main__":
    main()
