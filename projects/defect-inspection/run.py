"""Inspect parts on a belt, learning only from good parts: reject the ones that look different.

    python projects/defect-inspection/run.py                       # sample video, default config
    python projects/defect-inspection/run.py --source line.mp4 --good my_good_parts/ --margin 1.1
"""

from __future__ import annotations

from pathlib import Path

from pipeline import DefectInspectionConfig, DefectInspectionPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--good", type=Path, metavar="FOLDER",
                        help="folder of images of good parts to learn from (teach.folder)")
    parser.add_argument("--margin", type=float,
                        help="threshold = highest held-out good score x this (threshold.margin)")
    parser.add_argument("--threshold", type=float,
                        help="a fixed reject threshold instead (threshold.value)")
    parser.add_argument("--line", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                        help="inspection line from (X1, Y1) to (X2, Y2), fractions of the frame")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["teach.folder"] = str(args.good.resolve()) if args.good else None
    overrides["threshold.margin"] = args.margin
    overrides["threshold.value"] = args.threshold
    if args.line:
        overrides["line.start"] = args.line[:2]
        overrides["line.end"] = args.line[2:]
    config = load_config(args.config, DefectInspectionConfig, overrides)

    print(f"source  {config.source}")
    pipeline = DefectInspectionPipeline(config)
    info = pipeline.inspector.info
    print(f"model   PatchCore on {info['backbone']} ({info['device']}), parts "
          f"{info['part_size'][0]}x{info['part_size'][1]} px, threshold "
          f"{pipeline.threshold:.3f} ({info['threshold_rule']})")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    print_result(result)
    summary = result.summary
    rejects = ", ".join(f"#{r['part']} {r['score']:.2f}" for r in summary["rejects"]) or "none"
    print(f"\ninspected {summary['inspected']}  rejected {summary['rejected']}  "
          f"yield {summary['yield_pct']} %  threshold {summary['threshold']:.3f}  "
          f"rejects: {rejects}")


if __name__ == "__main__":
    main()
