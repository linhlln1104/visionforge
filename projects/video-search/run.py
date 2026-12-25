"""Search a video for kinds of objects: index once with the model, then answer from the index.

    python projects/video-search/run.py                          # index the sample + 4 queries
    python projects/video-search/run.py --search-only --query bus --query "trash can"
    python projects/video-search/run.py --search-only --list     # what is in the index
    python projects/video-search/run.py --source clip.mp4 --index-only
    python projects/video-search/run.py --config projects/video-search/library.yaml
                                                 # one search page over many videos
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from library import clip_names, find_videos, index_videos, write_library
from logic import VideoIndex, Vocabulary, moment_rows, name_rows, parse_queries
from pipeline import VideoSearchConfig
from results import answer, write_outputs

from core.cli import base_parser, format_table, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def search_library(config: VideoSearchConfig, config_path: Path, search_only: bool) -> None:
    """Index what is not indexed yet and write the search page."""
    videos = find_videos(config.library.videos, Path(config_path).resolve().parent)
    if not videos:
        sys.exit(f"No video matches {', '.join(config.library.videos)}")
    names = clip_names(videos)
    print(f"videos  {len(videos)}")
    if search_only:
        indexes = [config.output_dir / f"{name}_index.json" for name in names]
        missing = [path.name for path in indexes if not path.is_file()]
        if missing:
            sys.exit(f"No index yet: {', '.join(missing[:5])}. Run without --search-only first.")
    else:
        from pipeline import VideoSearchPipeline  # builds the model: the slow part

        pipeline = VideoSearchPipeline(config)
        print(f"model   {config.model.weights} on {pipeline.segmenter.device}")
        indexes = index_videos(pipeline, videos, names, config.output_dir)
    page, facts = write_library(config.output_dir / "search.html", config.library, videos, names,
                                indexes, config.search.moment_settings())
    print(f"index   {facts['frames_looked_at']:,} frames looked at in "
          f"{facts['seconds'] / 60:.0f} min of video, {facts['names']} names")
    print(f"open    {page}")


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--query", "-q", action="append", default=[],
                        help="what to look for (repeatable, or comma-separated); replaces "
                             "search.queries")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--index-only", action="store_true", help="index, do not search")
    stage.add_argument("--search-only", action="store_true",
                       help="answer from an existing index without loading the model")
    parser.add_argument("--list", nargs="?", const=0, type=int, metavar="N",
                        help="print the names in the index, most frequent first (N rows, "
                             "default search.list_limit)")
    parser.add_argument("--index", type=Path, help="index file (default: "
                        "<output-dir>/<video stem>_index.json)")
    parser.add_argument("--threshold", type=float, help="search confidence (search.confidence)")
    parser.add_argument("--video", choices=["none", "moments", "full"],
                        help="result video: only the moments, the whole video with matches "
                             "boxed, or none (search.video)")
    parser.add_argument("--follow-tracks", nargs="?", const=0.2, type=float, metavar="SHARE",
                        help="also count a linked object's frames under other names when at "
                             "least SHARE of them carry a searched name (default 0.2)")
    parser.add_argument("--videos", nargs="+", metavar="PATTERN",
                        help="with library.yaml: the videos to search together, e.g. "
                             "\"recordings/*.mp4\" (library.videos)")
    parser.add_argument("--every", type=float, help="seconds between sampled frames "
                        "(index.every_s)")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["search.confidence"] = args.threshold
    overrides["search.video"] = args.video
    overrides["search.follow_tracks"] = args.follow_tracks
    overrides["index.every_s"] = args.every
    if args.videos:
        overrides["library.videos"] = [str(Path(p).absolute()) for p in args.videos]
        overrides.setdefault("library.page.note", "")  # the note is about the samples
    config = load_config(args.config, VideoSearchConfig, overrides)
    if config.library is not None:
        search_library(config, args.config, args.search_only)
        return
    queries = parse_queries(",".join(args.query)) if args.query else list(config.search.queries)
    stem = config.source.stem
    index_path = args.index.resolve() if args.index else config.output_dir / f"{stem}_index.json"

    if not args.search_only:
        from pipeline import VideoSearchPipeline  # builds the model: the slow part

        print(f"source  {config.source}")
        pipeline = VideoSearchPipeline(config)
        print(f"model   {config.model.weights} on {pipeline.segmenter.device}, "
              f"{len(pipeline.class_names):,} names ({pipeline.denied_left_out} left out: they "
              f"describe people), one frame every {config.index.every_s} s")
        result = run_pipeline(pipeline, config.source, config.output_dir, stem=stem,
                              max_frames=config.max_frames, show=config.show,
                              progress=print_progress)
        print_result(result)
        index_path = result.extras["index"]
        minutes = max(result.summary["index"]["seconds"], 1e-6) / 60
        size = index_path.stat().st_size
        print(f"index    {size / 1024:.0f} KB ({size / 1024 / minutes:.0f} KB per minute of "
              f"video), {result.summary['index']['detections']} detections, "
              f"{result.summary['index']['names']} names")
        if args.index_only:
            return
        print()

    if not index_path.is_file():
        sys.exit(f"No index at {index_path}: run without --search-only first "
                 "(or give --index).")
    started = time.perf_counter()
    settings = config.search.moment_settings()
    vocabulary = Vocabulary.from_file()
    if args.list is not None:
        index = VideoIndex.load(index_path)
        limit = args.list or config.search.list_limit
        print(f"{index.source}: {len(index.sampled)} frames looked at over "
              f"{index.duration_s:.1f} s; names at confidence >= {settings.confidence}, most "
              "frequent first")
        print(format_table(name_rows(index, settings.confidence, limit)))
        if not args.query:
            return
        print()
    found = answer(index_path, queries, settings, vocabulary)
    print(f"searching {found.index.source} ({len(found.index.sampled)} frames looked at, "
          f"{found.index.duration_s:.1f} s) at confidence >= {settings.confidence}")
    for result in found.results:
        print(f"  {result.message}")
    print()
    print(format_table(moment_rows(found.results)))
    print()
    print(f"answered in {(time.perf_counter() - started) * 1000:.0f} ms from the index "
          "(no model loaded)")
    files = write_outputs(found, config.output_dir, stem, config.source
                          if isinstance(config.source, Path) else None, settings,
                          video_mode=config.search.video, pad_s=config.search.pad_s,
                          columns=config.search.columns)
    for label, path in files.items():
        print(f"{label:<8} {path}")


if __name__ == "__main__":
    main()
