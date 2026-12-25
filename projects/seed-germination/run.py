"""Read a maize time lapse and flag changes in the visible sprout count."""

from pathlib import Path
from time import perf_counter

from pipeline import SeedConfig, SeedPipeline
from prepare import runtime
from worker import detector

from core.cli import base_parser, overrides_from_args, print_progress
from core.config import load_config
from core.runner import run_pipeline


def main():
    parser = base_parser(__doc__, Path(__file__).with_name("config.yaml"))
    parser.add_argument(
        "--prepare-only", action="store_true", help="Prepare the worker and weights."
    )
    parser.add_argument(
        "--minutes-per-image", type=float, help="Capture interval, not playback fps."
    )
    args = parser.parse_args()
    if (
        args.weights
        or args.confidence is not None
        or args.device not in (None, "auto", "cpu", "cuda:0")
    ):
        parser.error("Fixed model and thresholds. Use --device cpu or cuda:0.")
    changes = overrides_from_args(args)
    changes.pop("model.device", None)
    changes["minutes_per_image"] = args.minutes_per_image
    config = load_config(args.config, SeedConfig, changes)
    if args.source and config.page is not None:  # the note is about the sample
        config = config.model_copy(update={"page": config.page.model_copy(update={"note": ""})})
    if not args.prepare_only:
        config.interval()
    backend = runtime(install=True)
    if args.prepare_only:
        print(f"Ready at {backend[1]}")
        return
    start = perf_counter()
    with detector(backend, "cuda:0" if args.device == "cuda:0" else "cpu") as (detect, info):
        print(f"TensorFlow {info['tensorflow']} on {info['device']}. Reading one maize dish.")
        result = run_pipeline(
            SeedPipeline(config, detect, info),
            config.source,
            config.output_dir,
            max_frames=config.max_frames,
            show=config.show,
            progress=print_progress,
        )
    print(
        f"{result.frames} images in {perf_counter() - start:.1f}s including worker startup. "
        f"{result.summary['review_frames']} flagged for review."
    )
    for p in (result.video_path, result.table_path, result.summary_path):
        print(p)
    stills = [path for name, path in result.extras.items() if name != "logbook"]
    if stills:
        print("Review stills", stills[0].parent)
    if "logbook" in result.extras:
        print(f"open    {result.extras['logbook']}")


if __name__ == "__main__":
    main()
