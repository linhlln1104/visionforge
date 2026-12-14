"""Left-luggage alarm for a fixed camera: objects put down on the floor, their owner, and when
they are left unattended, abandoned or picked up.

    python projects/abandoned-object/run.py                       # sample video, default config
    python projects/abandoned-object/run.py --source assets/abandoned-object/pickedup.mp4
    python projects/abandoned-object/run.py --source my.mp4 --abandoned 60 --radius 0.1
"""

from __future__ import annotations

from pathlib import Path

from pipeline import AbandonedObjectConfig, AbandonedObjectPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--unattended", type=float, metavar="SECONDS",
                        help="nobody near this long = unattended (rules.unattended_seconds)")
    parser.add_argument("--abandoned", type=float, metavar="SECONDS",
                        help="nobody near this long = abandoned, an alarm "
                             "(rules.abandoned_seconds)")
    parser.add_argument("--radius", type=float, metavar="FRACTION",
                        help="'near' distance as a share of the frame width (rules.radius)")
    parser.add_argument("--no-floor", action="store_true",
                        help="analyse the whole picture instead of the floor area of the config")
    parser.add_argument("--no-snapshots", action="store_true",
                        help="do not write a PNG per alarm")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["rules.unattended_seconds"] = args.unattended
    overrides["rules.abandoned_seconds"] = args.abandoned
    overrides["rules.radius"] = args.radius
    if args.no_snapshots:
        overrides["output.snapshots"] = False
    config = load_config(args.config, AbandonedObjectConfig, overrides)
    if args.no_floor:
        config = config.model_copy(update={"floor": None})
    rules = config.rules
    if rules.abandoned_seconds < rules.unattended_seconds:
        parser.error("abandoned_seconds must be at least unattended_seconds")

    print(f"source  {config.source}")
    print(f"rules   unattended after {rules.unattended_seconds:g} s, abandoned after "
          f"{rules.abandoned_seconds:g} s with nobody within {rules.radius:g} of the frame width")
    pipeline = AbandonedObjectPipeline(config)
    print(f"model   {config.model.weights} (people only) on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir, max_frames=config.max_frames,
                          show=config.show, progress=print_progress)
    print_result(result)
    for event in result.summary["events"]:
        person = f" #{event['person']}" if event["person"] != "" else ""
        note = f"  ({event['note']})" if event["note"] else ""
        print(f"  {event['time_s']:6.2f} s  object {event['object']}  {event['event']}{person}"
              f"{note}")


if __name__ == "__main__":
    main()
