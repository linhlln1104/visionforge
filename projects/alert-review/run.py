"""Give every alert of the fall or PPE demo a second look before it is sent on.

    python projects/alert-review/run.py                              # sample: falls at home
    python projects/alert-review/run.py --config projects/alert-review/config-ppe.yaml
    python projects/alert-review/run.py --source my.mp4 --check ppe
"""

from __future__ import annotations

from pathlib import Path

from pipeline import DETECTORS, AlertReviewConfig, AlertReviewPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent
CONFIGS = {"falls": HERE / "config.yaml", "ppe": HERE / "config-ppe.yaml"}


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], CONFIGS["falls"])
    parser.add_argument("--check", choices=sorted(CONFIGS),
                        help="use the bundled config for falls or for hard hats and vests")
    parser.add_argument("--review-device", metavar="DEVICE",
                        help="device of the second look only: auto, cpu, cuda:0")
    parser.add_argument("--no-review", action="store_true",
                        help="pass every alert on without a second look (to compare)")
    args = parser.parse_args()
    if args.check and args.config == CONFIGS["falls"]:
        args.config = CONFIGS[args.check]

    overrides = overrides_from_args(args)
    overrides["check"] = args.check
    overrides["review.device"] = args.review_device or args.device
    if args.no_review:
        overrides["review.enabled"] = False
    config = load_config(args.config, AlertReviewConfig, overrides)
    if args.source and config.page and "page.note" not in overrides:
        config.page.note = ""  # the note is about the sample
    if not isinstance(config.source, Path) or config.source.is_file():
        print(f"source    {config.source}\nalerts    {DETECTORS[config.check][0]}")
    else:
        parser.error(f"no such video: {config.source}")
    try:
        pipeline = AlertReviewPipeline(config)
    except RuntimeError as error:  # no room on the GPU, transformers missing
        raise SystemExit(f"error: {error}") from error
    if pipeline.reviewer is not None:
        print(f"review    Qwen3-VL-4B on {pipeline.reviewer.looker.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    summary = result.summary
    print(f"\n{summary['alerts']} alerts: {summary['kept']} kept "
          f"({summary['kept_without_review']} without a review), {summary['set_aside']} set aside")
    print_result(result)
    if "second look" in result.extras:
        print(f"open      {result.extras['second look']}")


if __name__ == "__main__":
    main()
