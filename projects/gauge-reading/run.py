"""Read analog dial gauges in a video and log them over time, with alarms.

    python projects/gauge-reading/run.py                          # the bundled dashboard clip
    python projects/gauge-reading/run.py --source my_video.mp4 --config my_gauges.yaml
    python projects/gauge-reading/run.py --set track_shift=false
"""

from __future__ import annotations

from pathlib import Path

from pipeline import GaugeReadingConfig, GaugeReadingPipeline

from core.cli import base_parser, format_table, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    args = parser.parse_args()
    if args.weights or args.confidence is not None or args.device:
        parser.error("--weights, --confidence and --device do not apply: gauge-reading uses "
                     "no model (classical needle reading on the CPU)")
    overrides = overrides_from_args(args)
    for key in ("model.weights", "model.confidence", "model.device"):
        overrides.pop(key, None)
    config = load_config(args.config, GaugeReadingConfig, overrides)
    if args.source and config.page and "page.note" not in overrides:
        config.page.note = ""  # it is about the sample

    pipeline = GaugeReadingPipeline(config)
    print(f"source  {config.source}")
    print("model   none: classical needle reading (OpenCV + numpy) on the CPU")
    print(f"gauges  {', '.join(g.name for g in config.gauges)}")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    print_result(result)
    events = pipeline.event_rows()
    print("\nAlarm events:" if events else "\nno alarm raised")
    if events:
        print(format_table(events))
    for name, gauge in result.summary["gauges"].items():
        pivot = gauge["pivot"]
        where = (f"{pivot['distance_px']} px from the dial centre "
                 f"(dx {pivot['offset_from_dial_centre_px'][0]}, "
                 f"dy {pivot['offset_from_dial_centre_px'][1]})"
                 if pivot.get("estimate_px") else pivot["note"])
        print(f"{name}: confidence median {gauge['confidence']['median']}, "
              f"min {gauge['confidence']['min']}; pivot {where}")
    cost = result.summary["analysis_ms_per_frame"]
    print(f"\nreading cost: {cost['mean']:.1f} ms per frame for "
          f"{len(config.gauges)} gauge(s) (median {cost['median']:.1f}); the rest of the time "
          "is decoding, drawing and encoding")
    if "logbook" in result.extras:
        print(f"open    {result.extras['logbook']}")


if __name__ == "__main__":
    main()
