"""Review three simultaneous cameras in five-frame dart packets."""

from pathlib import Path
from time import perf_counter

from blind import read_calls, report, require_complete
from engine import DIGEST, Engine, locate
from pipeline import DartConfig, DartPipeline

from core.cli import base_parser, overrides_from_args, print_progress
from core.config import load_config
from core.runner import run_pipeline


def main():
    parser = base_parser(__doc__, Path(__file__).with_name("config.yaml"))
    parser.add_argument(
        "--prepare-only", action="store_true", help="Cache three Dartscribe models."
    )
    parser.add_argument(
        "--calls", type=Path, help="Compare exact beds against a completed blind_calls.csv."
    )
    args = parser.parse_args()
    if args.weights or args.confidence is not None:
        parser.error("The three model files and operating thresholds are fixed.")
    changes = overrides_from_args(args)
    changes.pop("model.device", None)
    changes["device"] = args.device
    config = load_config(args.config, DartConfig, changes)
    if args.source and config.page and "page.note" not in changes:
        config.page.note = ""  # the note is about the sample
    if args.calls:
        if args.prepare_only or config.max_frames or config.show:
            parser.error("--calls requires an uninterrupted full recording.")
        try:
            calls = read_calls(config.source, args.calls)
            require_complete(calls)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    if args.prepare_only:
        for name in DIGEST:
            print(locate(name, install=True))
        return
    t = perf_counter()
    engine = Engine(config.device, install=True)
    print(engine.info, flush=True)
    result = run_pipeline(
        DartPipeline(config, engine),
        config.source,
        config.output_dir,
        max_frames=config.max_frames,
        show=config.show,
        progress=print_progress,
    )
    if args.calls:
        _, path, lines = report(calls, result)
        print(*lines, path, sep="\n")
    s = result.summary
    print(
        f"{result.frames} frames in {perf_counter() - t:.2f}s including startup. "
        f"{s['suggested']} suggestions and {s['held']} holds. All throws need your decision."
    )
    for path in (result.video_path, result.table_path, result.summary_path):
        print(path)
    if "logbook" in result.extras:
        print(f"open    {result.extras['logbook']}")


if __name__ == "__main__":
    main()
