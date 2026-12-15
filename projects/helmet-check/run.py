"""Find motorbike riders without a helmet: judge every tracked bike once, log the violations.

    python projects/helmet-check/run.py                       # the bundled sample
    python projects/helmet-check/run.py --no-helmet-share 0.5 # stricter "no helmet" vote
    python projects/helmet-check/run.py --source street.mp4 --no-scene-cuts
    python projects/helmet-check/run.py --source rtsp://camera/stream --show
"""

from __future__ import annotations

from pathlib import Path

from pipeline import HelmetCheckPipeline, HelmetConfig

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--no-helmet-share", type=float, metavar="SHARE",
                        help="share of a bike's readings that must say 'no helmet' for a "
                             "rider (judge.no_helmet_share, default 0.5)")
    parser.add_argument("--min-readings", type=int, metavar="N",
                        help="readings a bike needs before it is judged (judge.min_readings)")
    parser.add_argument("--min-box", type=float, metavar="PX",
                        help="read a bike only while bike + riders are this tall "
                             "(judge.min_box_px, default 100)")
    parser.add_argument("--classifier", metavar="ONNX",
                        help="a local copy of the helmet classifier (classifier.weights)")
    parser.add_argument("--no-blur", action="store_true",
                        help="do not blur faces in the video and the evidence")
    parser.add_argument("--no-scene-cuts", action="store_true",
                        help="do not reset the tracker at scene cuts (one fixed camera)")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["judge.no_helmet_share"] = args.no_helmet_share
    overrides["judge.min_readings"] = args.min_readings
    overrides["judge.min_box_px"] = args.min_box
    if args.classifier:
        overrides["classifier.weights"] = str(Path(args.classifier).expanduser().resolve())
    if args.no_blur:
        overrides["privacy.blur_faces"] = False
    if args.no_scene_cuts:
        overrides["scene_cut.enabled"] = False
    config = load_config(args.config, HelmetConfig, overrides)

    print(f"source   {config.source}")
    pipeline = HelmetCheckPipeline(config)
    print(f"models   {config.model.weights} (people, bikes) on {pipeline.segmenter.device}, "
          f"helmet classifier on the CPU")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    print_result(result)
    s = result.summary
    share = s["compliance_pct"]
    print(f"\nscene cuts at {s['scene_cuts_s']} s; {s['bikes_judged']} bikes judged, "
          f"{s['violations']} with a rider without a helmet ({s['riders_no_helmet']} of "
          f"{s['riders']} riders); compliance " + ("-" if share is None else f"{share} %")
          + f"; {s['bikes_not_judged']} bikes left before they could be judged")
    for bike in s["bikes"]:
        if bike["status"] == "violation":
            print(f"  bike {bike['bike']:<4} shot {bike['shot']}  {bike['first_s']:6.2f}-"
                  f"{bike['last_s']:6.2f} s  {bike['seats']:<16} no votes {bike['no_votes']:<6}"
                  f" of {bike['readings']} readings")


if __name__ == "__main__":
    main()
