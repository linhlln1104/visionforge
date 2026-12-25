"""Estimate water level against a calibrated staff and save review frames."""

from pathlib import Path

from pipeline import WaterConfig, WaterLevelPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline


def main():
    parser = base_parser(__doc__, Path(__file__).with_name("config.yaml"))
    args = parser.parse_args()
    if args.weights or args.confidence is not None or args.device not in (None, "cpu", "auto"):
        parser.error("This gauge uses CPU image processing only. No model weights or GPU.")
    overrides = overrides_from_args(args)
    overrides.pop("model.device", None)
    config = load_config(args.config, WaterConfig, overrides)
    if args.source and config.page is not None:  # the note is about the sample
        config = config.model_copy(update={"page": config.page.model_copy(update={"note": ""})})
    if config.dry_reference is None:
        print("WARNING: no dry reference. Contrast only. Review all readings for reflections.")
    print("Reading the calibrated gauge with OpenCV on CPU. Check waterlines in the review sheet.")
    result = run_pipeline(
        WaterLevelPipeline(config),
        config.source,
        config.output_dir,
        max_frames=config.max_frames,
        show=config.show,
        progress=print_progress,
    )
    print_result(result)
    if "logbook" in result.extras:
        print(f"open    {result.extras['logbook']}")


if __name__ == "__main__":
    main()
