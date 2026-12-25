"""Stitch a top-down drone video into one map and put the vehicles on it.

    python projects/drone-mosaic/run.py                       # sample video, default config
    python projects/drone-mosaic/run.py --source flight.mp4 --matcher sift --baseline none
    python projects/drone-mosaic/run.py --no-objects --step 3   # the map only, more keyframes
"""

from __future__ import annotations

from pathlib import Path

from pipeline import DroneMosaicConfig, DroneMosaicPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--matcher", choices=["superpoint", "sift", "orb"],
                        help="keypoints used to build the mosaic (default superpoint)")
    parser.add_argument("--baseline", choices=["sift", "orb", "none"],
                        help="second matcher run on the same keyframes for comparison")
    parser.add_argument("--step", type=int, help="every N-th frame is a keyframe (default 5)")
    parser.add_argument("--scale", type=float, help="mosaic pixels per frame pixel (default 1)")
    parser.add_argument("--no-objects", action="store_true",
                        help="skip vehicle detection: build the mosaic only")
    parser.add_argument("--crop", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                        help="use only this part of the frame, as fractions (left top right "
                             "bottom), e.g. 0 0 1 0.9 to leave out a caption at the bottom")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["registration.matcher"] = args.matcher
    overrides["registration.baseline"] = args.baseline
    overrides["registration.keyframe_step"] = args.step
    overrides["mosaic.scale"] = args.scale
    if args.no_objects:
        overrides["objects.detect"] = False
    if args.crop:
        overrides["crop.boxes"] = [args.crop]
    config = load_config(args.config, DroneMosaicConfig, overrides)
    if args.source and config.page and "page.note" not in overrides:
        config.page.note = ""  # the note is about the sample
    if (args.source or args.crop or args.max_frames) and config.page \
            and "page.areas" not in overrides:
        config.page.areas = []  # and the areas are places on the map of its whole flight

    print(f"source  {config.source}")
    pipeline = DroneMosaicPipeline(config)
    reg = config.registration
    baseline = "" if pipeline.baseline_extractor is None else f", baseline {reg.baseline}"
    print(f"mosaic  {reg.matcher} (CPU), a keyframe every {reg.keyframe_step} frames{baseline}")
    if pipeline.segmenter is not None:
        print(f"model   {config.model.weights} at {config.model.imgsz} px on "
              f"{pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir, max_frames=config.max_frames,
                          show=config.show, progress=print_progress)
    print_result(result)
    if "survey" in result.extras:
        print(f"open     {result.extras['survey']}")


if __name__ == "__main__":
    main()
