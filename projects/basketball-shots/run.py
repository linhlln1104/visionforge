"""Count basketball shot attempts and whether each one is made or missed.

    python projects/basketball-shots/run.py                 # sample video, default config
    python projects/basketball-shots/run.py --source game.mp4 --rim 0.47 0.30 0.53 0.30
    python projects/basketball-shots/run.py --config projects/basketball-shots/config-workout.yaml
"""

from __future__ import annotations

from pathlib import Path

import practice_page
from logbook_page import for_own_video
from logic import whole_percentage
from pipeline import BasketballShotsConfig, BasketballShotsPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--imgsz", type=int, help="inference size (default 1280)")
    parser.add_argument("--rim", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"),
                        help="one rim for the whole video, as fractions of the frame: its "
                             "left and right side at the height of its centre (replaces the "
                             "rims of config.yaml)")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["model.imgsz"] = args.imgsz
    if args.rim is not None:
        x1, y1, x2, y2 = args.rim
        overrides["rims"] = [{"start": [x1, y1], "end": [x2, y2], "at_s": 0.0}]
    config = load_config(args.config, BasketballShotsConfig, overrides)
    if args.source and "page.note" not in overrides:  # the note is about the sample
        config = config.model_copy(update={
            "page": for_own_video(config.page),
            "practice": practice_page.for_own_video(config.practice)})
    if args.rim is not None:  # another rim is another camera: these floor points are not its own
        config = config.model_copy(update={"court": None})

    print(f"source  {config.source}")
    pipeline = BasketballShotsPipeline(config)
    print(f"model   {config.model.weights} at {config.model.imgsz} on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show, progress=print_progress)
    print_result(result)  # score per scene; the shots CSV and the chart come from finish()
    totals = result.summary["totals"]
    pct = whole_percentage(totals["made"], totals["missed"])
    print(f"shots {totals['shots']}: made {totals['made']}, missed {totals['missed']}, "
          f"unclear {totals['unclear']}" + ("" if pct is None else f" ({pct} % made)"))
    for shot in result.summary["shots"]:
        shooter = "-" if shot["shooter"] is None else f"#{shot['shooter']}"
        print(f"  #{shot['shot']:<2} {shot['time_s']:6.2f} s  scene {shot['scene']}  "
              f"{shot['result']:<8} shooter {shooter:<4} {shot['reason']}")
    for name in ("logbook", "practice"):
        if name in result.extras:
            print(f"open    {result.extras[name]}")


if __name__ == "__main__":
    main()
