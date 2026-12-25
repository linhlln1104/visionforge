"""Count items crossing a line on a conveyor and report the line's throughput.

    python projects/conveyor-counting/run.py                       # sample video, default config
    python projects/conveyor-counting/run.py --source my.mp4 --classes bottle \
        --line 0.5 0.1 0.5 0.9 --stop-after 3 --bin 10
    python projects/conveyor-counting/run.py --config projects/conveyor-counting/config-bags.yaml

With ``config-bags.yaml`` it writes the register of a baggage carousel seen from the side: every
bag with its picture, colour and place on the belt (``bag_pipeline.py``).
"""

from __future__ import annotations

from pathlib import Path

import bag_page
import yaml
from bag_pipeline import BagConfig, BagPipeline
from pipeline import ConveyorCountingConfig, ConveyorCountingPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def is_register(path: Path) -> bool:
    """Whether a config describes a baggage register (``belt:``) or a counting line."""
    return "belt" in (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})


def run_register(args, overrides: dict) -> None:
    config = load_config(args.config, BagConfig, overrides)
    if args.source:  # the note is about the sample
        config = config.model_copy(update={"page": bag_page.for_own_video(config.page)})
    print(f"source  {config.source}")
    pipeline = BagPipeline(config)
    print(f"model   {config.model.weights} on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    print_result(result)
    totals = result.summary["totals"]
    print(f"\nbags {totals['bags']}  to check {totals['to_check']}")
    if "register" in result.extras:
        print(f"open    {result.extras['register']}")


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--line", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                        help="counting line from (X1, Y1) to (X2, Y2), as fractions of the "
                             "frame (or pixels with --set line.units=pixel)")
    parser.add_argument("--classes", nargs="+", metavar="CLASS",
                        help="COCO classes that are items, e.g. bottle cup (default: config)")
    parser.add_argument("--window", type=float,
                        help="rolling window of the live items-per-minute rate, in seconds")
    parser.add_argument("--stop-after", type=float,
                        help="flag the line as stopped after this many seconds without an item")
    parser.add_argument("--bin", dest="bin_seconds", type=float,
                        help="length of one time bin of the CSV, in seconds")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    if is_register(args.config):
        if any((args.line, args.classes, args.window, args.stop_after, args.bin_seconds)):
            parser.error("--line, --classes, --window, --stop-after and --bin are for the counting "
                         "line; the register takes --set belt.line=0.5 and the like")
        run_register(args, overrides)
        return
    overrides["model.classes"] = args.classes
    overrides["throughput.window_seconds"] = args.window
    overrides["throughput.stop_after_seconds"] = args.stop_after
    overrides["throughput.bin_seconds"] = args.bin_seconds
    if args.line:
        overrides["line.start"] = args.line[:2]
        overrides["line.end"] = args.line[2:]
    config = load_config(args.config, ConveyorCountingConfig, overrides)
    if args.source and config.page and "page.note" not in overrides:
        config.page.note = ""  # it is about the sample

    print(f"source  {config.source}")
    pipeline = ConveyorCountingPipeline(config)
    print(f"model   {config.model.weights} on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    print_result(result)
    flow = result.summary
    peak, gap = flow["peak_rate_per_min"], flow["longest_gap_s"]
    print(f"\nitems {flow['total']}  mean {flow['mean_rate_per_min']:.1f}/min  "
          f"peak {peak:.1f}/min  longest gap {'-' if gap is None else f'{gap:.1f}s'}  "
          f"stoppages {len(flow['stoppages'])} ({flow['stopped_s']:.1f}s flagged)")
    if "logbook" in result.extras:
        print(f"open    {result.extras['logbook']}")


if __name__ == "__main__":
    main()
