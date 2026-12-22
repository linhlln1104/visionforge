"""Measure and magnify a bright feature moving horizontally in a recorded video."""

from pathlib import Path

from pipeline import MotionConfig, MotionMagnificationPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline


def main():
    parser = base_parser(__doc__, Path(__file__).with_name("config.yaml"))
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                        help="two corners in pixels, inclusive")
    parser.add_argument("--gain", type=float, help="requested display gain, 1 to 20")
    args = parser.parse_args()
    if args.weights or args.confidence is not None or args.device not in (None, "cpu", "auto"):
        parser.error("This is a CPU algorithm with no model weights or detection threshold.")
    overrides = overrides_from_args(args)
    overrides.pop("model.device", None)
    if args.roi is not None:
        overrides["roi"] = args.roi
        overrides["units"] = "pixel"
    overrides["gain"] = args.gain
    config = load_config(args.config, MotionConfig, overrides)
    print("CPU only. At 30 fps, 24 Hz can look like 6 Hz even with a narrow search band.")
    result = run_pipeline(MotionMagnificationPipeline(config), config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show, progress=print_progress)
    print_result(result)
    print(result.summary["warning"])


if __name__ == "__main__":
    main()
