"""Choose one frame from a recording and save a straightened A4 page or a retake card."""

from pathlib import Path

from pipeline import DocumentCapturePipeline, DocumentConfig

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline


def main():
    parser = base_parser(__doc__, Path(__file__).with_name("config.yaml"))
    args = parser.parse_args()
    if args.weights or args.confidence is not None or args.device not in (None, "auto", "cpu"):
        parser.error("Document capture uses OpenCV on CPU without model weights.")
    overrides = overrides_from_args(args)
    overrides.pop("model.device", None)
    config = load_config(args.config, DocumentConfig, overrides)
    if args.source and config.page:
        for name in {"title", "note"} - {key.removeprefix("page.") for key in overrides}:
            setattr(config.page, name, "")  # both are about the sample
    result = run_pipeline(
        DocumentCapturePipeline(config),
        config.source,
        config.output_dir,
        max_frames=config.max_frames,
        show=config.show,
        progress=print_progress,
    )
    print_result(result)
    print(result.summary["note"])
    if "page" in result.extras:
        print(f"open     {result.extras['page']}")


if __name__ == "__main__":
    main()
