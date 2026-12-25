"""Track the players of a team sport and split them into two teams by kit colour.

    python projects/team-tracking/run.py                         # sample video, default config
    python projects/team-tracking/run.py --source my.mp4 --fit-seconds 5 --imgsz 1280
    python projects/team-tracking/run.py --config projects/team-tracking/config-soccer.yaml
"""

from __future__ import annotations

from pathlib import Path

from soccer import build_pipeline, read_config

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--fit-seconds", type=float,
                        help="learn the two kit colours on this first part of the video")
    parser.add_argument("--imgsz", type=int, help="inference size; raise it for small players")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["teams.fit_seconds"] = args.fit_seconds
    overrides["model.imgsz"] = args.imgsz
    config = read_config(args.config, overrides)
    if args.source and config.page and "page.note" not in overrides:
        config.page.note = ""  # the note is about the sample

    print(f"source  {config.source}")
    pipeline = build_pipeline(config)
    print(f"model   {config.model.weights} on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show, progress=print_progress)
    print_result(result)  # video, JSON, CSV and the position map written by pipeline.finish()
    if "match review" in result.extras:
        print(f"open    {result.extras['match review']}")


if __name__ == "__main__":
    main()
