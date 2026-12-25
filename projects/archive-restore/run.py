"""Colourise black-and-white film with DDColor, shot by shot, and show it as a before/after wipe.

    python projects/archive-restore/run.py                     # sample video, default config
    python projects/archive-restore/run.py --source old_film.mp4
    python projects/archive-restore/run.py --upscale           # also upscale 3 stills x4
    python projects/archive-restore/run.py --wipe 0.5          # divider fixed in the middle
    python projects/archive-restore/run.py --no-tame           # the model's colour as it is
    python projects/archive-restore/run.py --decisions sample_review.json    # what you decided

The colours are invented by the model, not recovered from the film.
"""

from __future__ import annotations

from pathlib import Path

from pipeline import ArchiveRestoreConfig, ArchiveRestorePipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--keyframe-fps", type=float,
                        help="distinct frames per second through the colour model (default 8)")
    parser.add_argument("--smoothing", type=float,
                        help="weight of a new keyframe's colour on still pixels; 1 = no smoothing")
    parser.add_argument("--no-rescue", action="store_true",
                        help="never redo grey shots from a denoised, contrast-stretched copy")
    parser.add_argument("--no-tame", action="store_true",
                        help="keep the model's colour as it is: no toning down of dark pixels, "
                             "no chroma cap")
    parser.add_argument("--wipe", type=float, metavar="FRACTION",
                        help="fixed divider position (0-1) instead of the sweep")
    parser.add_argument("--upscale", action="store_true",
                        help="upscale a few stills x4 with Real-ESRGAN, next to bicubic + unsharp")
    parser.add_argument("--stills", type=int, help="how many stills --upscale makes (default 3)")
    parser.add_argument("--decisions", type=Path,
                        help="a review saved from the decision table: keep, soften or leave each "
                             "shot black and white")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["colour.keyframe_fps"] = args.keyframe_fps
    overrides["colour.smoothing"] = args.smoothing
    overrides["output.wipe_position"] = args.wipe
    overrides["upscale.stills"] = args.stills
    if args.no_rescue:
        overrides["colour.rescue_grey"] = False
    if args.no_tame:
        overrides["tame.enabled"] = False
    if args.upscale:
        overrides["upscale.enabled"] = True
    overrides["decisions"] = str(args.decisions.resolve()) if args.decisions else None
    config = load_config(args.config, ArchiveRestoreConfig, overrides)
    if args.source and config.page and "page.note" not in overrides:
        config.page.note = ""  # the note is about the sample

    print(f"source      {config.source}")
    pipeline = ArchiveRestorePipeline(config)
    print(f"model       {config.model.weights} (Qualcomm AI Hub, ONNX Runtime on the CPU)")
    if config.upscale.enabled:
        print(f"upscale     {config.upscale.stills} stills with {config.upscale.weights}")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    print_result(result)
    s = result.summary
    flicker = (f"flicker {s['flicker_raw_mean']} -> {s['flicker_smoothed_mean']} "
               f"({-s['flicker_reduction_pct']:+.0f} %)" if s["flicker_reduction_pct"] is not None
               else "flicker -")
    print(f"{s['shots']} shots, {s['distinct_frames']} distinct of {s['frames']} frames, "
          f"{s['keyframes']} keyframes ({s['model_calls']['plain']} plain + "
          f"{s['model_calls']['prepared']} prepared model runs, {s['model_seconds']} s); "
          f"redone from the prepared copy: shots {s['prepared_shots'] or 'none'}; "
          f"{flicker}; grey frames {s['grey_frames']}")
    for row in getattr(pipeline, "upscale_results", []):
        print(f"still {row['still']} at {row['time_s']} s: PSNR from half size, bicubic+unsharp "
              f"{row['psnr_from_half_bicubic_unsharp']} dB, Real-ESRGAN "
              f"{row['psnr_from_half_esrgan']} dB ({row['esrgan_seconds']} s)")
    print("The colours are invented by the model, not recovered from the film.")
    if "page" in result.extras:
        print(f"open    {result.extras['page']}")


if __name__ == "__main__":
    main()
