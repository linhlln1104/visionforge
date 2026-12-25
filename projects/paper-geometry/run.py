"""Explore diagonal sections of a cube anchored to one printed ArUco marker."""

from pathlib import Path

from pipeline import PaperConfig, PaperPipeline

from core.cli import base_parser, overrides_from_args, print_progress
from core.config import load_config
from core.runner import run_pipeline
from core.video import LiveSource


def main():
    parser = base_parser(__doc__, Path(__file__).with_name("config.yaml"))
    args = parser.parse_args()
    if isinstance(args.source, LiveSource):
        parser.error("Choose a recording for two-pass analysis.")
    if args.weights or args.confidence is not None:
        parser.error("ArUco markers do not need weights or a confidence setting.")
    overrides = overrides_from_args(args)
    overrides["device"] = overrides.pop("model.device", None)
    try:
        config = load_config(args.config, PaperConfig, overrides)
        if args.source and config.page:
            for name in {"title", "note"} - {key.removeprefix("page.") for key in overrides}:
                setattr(config.page, name, "")  # both are about the sample
        result = run_pipeline(
            PaperPipeline(config),
            config.source,
            config.output_dir,
            show=config.show,
            progress=print_progress,
            max_frames=config.max_frames,
        )
    except (RuntimeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    s = result.summary
    print(
        f"{s['anchored_frames']}/{result.frames} anchored, {s['lost_frames']} lost, "
        f"{s['unstable_frames']} pose jumps. {result.seconds:.2f}s ({result.fps:.2f} fps)."
    )
    print(result.video_path, result.summary_path, result.table_path, sep="\n")
    if "page" in result.extras:
        print(f"open {result.extras['page']}")


if __name__ == "__main__":
    main()
