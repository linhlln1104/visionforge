"""Compare model sizes on the same clip, with the same tracker and counting rule.

    python projects/model-comparison/run.py                        # default clip, nano vs small
    python projects/model-comparison/run.py --models n s m         # add the medium model
    python projects/model-comparison/run.py --clip footfall-heatmap --models n m
    python projects/model-comparison/run.py --clip all --models n s m   # every clip + chart
"""

from __future__ import annotations

from pathlib import Path

from bench_page import share, write_page
from pipeline import ModelComparisonConfig, ModelComparisonPipeline

from core.cli import base_parser, format_table, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def run_clip(config: ModelComparisonConfig, *, quiet: bool = False):
    """One clip. ``quiet``: it is one of several, which get one table and one page together."""
    stem = config.clip or config.source.stem
    print(f"clip    {stem}   source {config.source}")
    pipeline = ModelComparisonPipeline(config)
    pipeline.own_page = not quiet
    print(f"models  {', '.join(config.checkpoints)} on {pipeline.device}, "
          f"imgsz {config.model.imgsz}, confidence {config.model.confidence}")
    if config.truth_note:
        print(f"note    {config.truth_note}")
    result = run_pipeline(pipeline, config.source, config.output_dir, stem=stem,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    if not quiet:
        print_result(result)
        if "page" in result.extras:
            print(f"open    {result.extras['page']}")
    return result, pipeline


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--clip", nargs="+", metavar="NAME",
                        help="clip(s) of config.yaml to run, or 'all'; more than one also "
                             "writes the model x clip table and chart")
    parser.add_argument("--models", nargs="+", metavar="SIZE",
                        help="sizes to compare, left to right, the first being the reference: "
                             "letters of the clip's model family (n s m l x) or checkpoint "
                             "files (default: n s)")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    if args.models:
        overrides["models"] = args.models

    base = load_config(args.config, ModelComparisonConfig, overrides)
    names = args.clip or [base.clip]
    if names == ["all"]:
        names = list(base.clips)
    unknown = [name for name in names if name not in base.clips]
    if unknown:
        parser.error(f"unknown clip(s) {unknown}; choose from {list(base.clips)} or 'all'")

    if len(names) == 1:
        config = load_config(args.config, ModelComparisonConfig, {**overrides, "clip": names[0]})
        if args.source and config.page:  # nothing about the samples holds for another video
            config.page = config.page.other_video(overrides.get("page.note", ""))
        run_clip(config)
        return

    from benchmark import write_benchmark

    results, shares = {}, []
    for name in names:
        config = load_config(args.config, ModelComparisonConfig, {**overrides, "clip": name})
        result, pipeline = run_clip(config, quiet=True)
        print(f"{result.frames} frames in {result.seconds:.1f}s ({result.fps:.1f} fps)\n")
        results[name] = result
        if config.page and not args.source:  # one video under several rules gets no page
            shares.append(share(pipeline))
    files, rows = write_benchmark(results, base.output_dir)
    if shares:
        files |= write_page(base.output_dir / "bench.html", base.page, shares)
    print(format_table(rows))
    print()
    for label, path in files.items():
        print(f"{label:<8} {path}")
    if shares:
        print(f"open     {files['page']}")


if __name__ == "__main__":
    main()
