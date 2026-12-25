"""Count farm animals in a video: live count, peak, unique ids, optional line crossings.

    python projects/livestock-counting/run.py                     # sample video, default config
    python projects/livestock-counting/run.py --source herd.mp4 --classes sheep --no-line
    python projects/livestock-counting/run.py --source gate.mp4 --line 0.5 0.1 0.5 0.9
    python projects/livestock-counting/run.py --config projects/livestock-counting/config-herd.yaml

With ``config-herd.yaml`` it checks a grazing herd filmed from above: every animal with its picture,
coat and place on the pasture (``herd_pipeline.py``).
"""

from __future__ import annotations

from pathlib import Path

import herd_page
import yaml
from herd_pipeline import HerdConfig, HerdPipeline
from pipeline import LivestockCountingConfig, LivestockCountingPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def is_herd_check(path: Path) -> bool:
    """Whether a config describes a herd seen from above (``herd:``) or the counting of a video."""
    return "herd" in (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})


def run_herd_check(args, overrides: dict) -> None:
    config = load_config(args.config, HerdConfig, overrides)
    if args.source:  # the note is about the sample
        config = config.model_copy(update={"page": herd_page.for_own_video(config.page)})
    print(f"source  {config.source}")
    pipeline = HerdPipeline(config)
    print(f"model   {config.model.weights} @ {config.model.imgsz}px on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir, max_frames=config.max_frames,
                          show=config.show, progress=print_progress)
    print_result(result)
    totals = result.summary["totals"]
    print(f"\nanimals {totals['animals']}  to check {totals['to_check']}")
    if "herd page" in result.extras:
        print(f"open    {result.extras['herd page']}")


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--classes", nargs="+", metavar="CLASS",
                        help="COCO classes to count, e.g. cow sheep horse")
    parser.add_argument("--imgsz", type=int, help="inference size in pixels (default 640)")
    line = parser.add_mutually_exclusive_group()
    line.add_argument("--line", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                      help="counting line from (X1, Y1) to (X2, Y2), as fractions of the frame")
    line.add_argument("--no-line", action="store_true",
                      help="no counting line (static herd): live count, peak, unique ids only")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["model.classes"] = args.classes
    overrides["model.imgsz"] = args.imgsz
    if is_herd_check(args.config):
        if args.line or args.no_line:
            parser.error("--line and --no-line are for the counting line; the herd check has none")
        run_herd_check(args, overrides)
        return
    if args.line:
        overrides["line.start"] = args.line[:2]
        overrides["line.end"] = args.line[2:]
    config = load_config(args.config, LivestockCountingConfig, overrides)
    if config.page is not None:  # its note and way names are about the sample
        config.page = config.page.elsewhere(bool(args.source), bool(args.line), overrides)
    if args.no_line:
        config = config.model_copy(update={"line": None})

    print(f"source  {config.source}")
    pipeline = LivestockCountingPipeline(config)
    print(f"model   {config.model.weights} @ {config.model.imgsz}px on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir, max_frames=config.max_frames,
                          show=config.show, progress=print_progress)
    print_result(result)
    headline = result.summary["headline"]
    if headline["crossed_line"] is not None:
        print(f"crossed the line  {headline['crossed_line']}")
    print(f"peak in view      {headline['peak_simultaneous']}")
    print(f"unique ids        {headline['unique_ids_estimate']} "
          "(estimate - tracker id switches inflate it)")
    if "count sheet" in result.extras:
        print(f"open    {result.extras['count sheet']}")


if __name__ == "__main__":
    main()
