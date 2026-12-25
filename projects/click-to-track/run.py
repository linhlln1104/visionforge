"""Follow the objects you pick on the first frame through a video with SAM 2.1.

    python projects/click-to-track/run.py                     # sample video, its two clownfish
    python projects/click-to-track/run.py --source my.mp4 --box 0.31,0.40,0.52,0.60
    python projects/click-to-track/run.py --box 0.1,0.2,0.3,0.6 --include 2:0.62,0.48 \\
        --exclude 2:0.66,0.55 --correct 150:1:0.12,0.25,0.31,0.62 --imgsz 1024
"""

from __future__ import annotations

from pathlib import Path

from logic import parse_box, parse_correction, parse_point
from pipeline import ClickToTrackConfig, ClickToTrackPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def prompt_overrides(args) -> dict:
    """The object and correction flags as config overrides (they replace the config's lists)."""
    overrides: dict = {}
    if args.box or args.include or args.exclude:
        clicks: dict[int, dict] = {}
        for key, items in (("include", args.include or []), ("exclude", args.exclude or [])):
            for number, point in items:
                clicks.setdefault(number, {"object": number, "include": [], "exclude": []})
                clicks[number][key].append(list(point))
        overrides["objects.boxes"] = [list(box) for box in args.box or []]
        overrides["objects.clicks"] = [clicks[number] for number in sorted(clicks)]
        overrides["objects.names"] = []
        overrides["objects.units"] = "relative"
        overrides["corrections"] = []
    if args.correct:
        overrides["corrections"] = [{"frame": frame, "object": number, "box": list(box)}
                                    for frame, number, box in args.correct]
    if args.name:
        overrides["objects.names"] = args.name
    return overrides


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--box", action="append", type=parse_box, metavar="X1,Y1,X2,Y2",
                        help="an object to follow, boxed on the first frame in fractions of the "
                             "frame (repeat for several; replaces the config's objects)")
    parser.add_argument("--include", action="append", type=parse_point, metavar="N:X,Y",
                        help="a point on object N (adds to box N, or makes object N after the "
                             "boxes)")
    parser.add_argument("--exclude", action="append", type=parse_point, metavar="N:X,Y",
                        help="a point next to object N that is not part of it")
    parser.add_argument("--correct", action="append", type=parse_correction,
                        metavar="FRAME:N:X1,Y1,X2,Y2",
                        help="re-prompt object N with this box on a later frame (repeatable; "
                             "replaces the config's corrections)")
    parser.add_argument("--name", action="append", help="a name per object, in order")
    parser.add_argument("--imgsz", type=int,
                        help="SAM 2 input size (512 default; 1024 for small objects, slower)")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides.update(prompt_overrides(args))
    overrides["model.imgsz"] = args.imgsz
    config = load_config(args.config, ClickToTrackConfig, overrides)
    if args.source and config.page and "page.note" not in overrides:
        config.page.note = ""  # the note is about the sample

    print(f"source  {config.source}")
    pipeline = ClickToTrackPipeline(config)
    objects = config.objects.specs()
    print(f"model   {config.model.weights} at {config.model.imgsz} px on {pipeline.model.device}, "
          f"{len(objects)} object(s), {len(config.corrections)} correction(s)")
    result = run_pipeline(pipeline, config.source, config.output_dir, max_frames=config.max_frames,
                          show=config.show, progress=print_progress)
    print_result(result)
    summary = result.summary
    for item in summary["lost_intervals"]:
        end = "end of video" if item["until_end"] else f"{item['end_s']:.2f} s"
        print(f"object {item['object']} lost {item['start_s']:.2f} s - {end} "
              f"(frames {item['start_frame']}-{item['end_frame']})")
    suspects = summary["suspect_frames"]
    if suspects:
        shown = ", ".join(f"{s['frame']} #{s['object']} {s['reason']}" for s in suspects[:12])
        more = f" and {len(suspects) - 12} more" if len(suspects) > 12 else ""
        print(f"{len(suspects)} suspect frame flag(s): {shown}{more}")
    else:
        print("no suspect frames")
    for item in summary["corrections"]["not_reached"]:
        print(f"warning: the correction on frame {item['frame']} (object {item['object']}) was "
              "never reached")
    if "page" in result.extras:
        print(f"open    {result.extras['page']}")


if __name__ == "__main__":
    main()
