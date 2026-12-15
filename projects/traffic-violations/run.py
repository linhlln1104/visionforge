"""Traffic-rule checks for a fixed street camera: red light (signal state read from the
pixels of the heads), wrong way and no stopping, each violation an event with evidence.

    python projects/traffic-violations/run.py                    # sample video, default config
    python projects/traffic-violations/run.py --no-test-rules    # only the real rules
    python projects/traffic-violations/run.py --source my_junction.mp4 --config my.yaml
"""

from __future__ import annotations

from pathlib import Path

from pipeline import TrafficViolationsConfig, TrafficViolationsPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import NULL, load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--no-test-rules", action="store_true",
                        help="drop the red-light rules marked 'test: true' (on the sample "
                             "that leaves no red-light rule: it has no real violation)")
    parser.add_argument("--whole-frame", action="store_true",
                        help="detect vehicles in the whole picture, not only detect_region")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    if args.whole_frame:
        overrides["detect_region"] = NULL
    config = load_config(args.config, TrafficViolationsConfig, overrides)
    if args.no_test_rules:
        config = config.without_test_rules()

    print(f"source  {config.source}")
    for head in config.heads:
        print(f"head    {head.name}: {head.controls or '(approach not described)'}")
    for rule in config.red_light:
        print(f"rule    red light '{rule.name}' on head {rule.head}"
              + ("  - TEST rule, not real violations" if rule.test else ""))
    for rule in config.wrong_way:
        print(f"rule    wrong way '{rule.name}', allowed direction {list(rule.allowed)}")
    for rule in config.no_stopping:
        print(f"rule    no stopping '{rule.name}' after {rule.stop_seconds:g} s, "
              f"{', '.join(rule.hours)} on {', '.join(rule.days)}")
    pipeline = TrafficViolationsPipeline(config)
    print(f"model   {config.model.weights} at {config.model.imgsz} px on "
          f"{pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    print_result(result)
    summary = result.summary
    for name, head in summary["heads"].items():
        changes = ", ".join(f"{c['state']} at {c['time_s']:.2f} s" for c in head["changes"])
        print(f"  head {name} ({head['width_px']} px wide): {changes or 'never read'}")
    tests = summary["violations_from_test_rules"]
    print(f"  violations: {summary['violations']}"
          + (f" - {tests} from TEST rules, not real violations" if tests else ""))


if __name__ == "__main__":
    main()
