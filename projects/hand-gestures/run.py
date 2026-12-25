"""Recognise hand gestures, follow each hand and turn held gestures into commands.

    python projects/hand-gestures/run.py                         # sample video, default config
    python projects/hand-gestures/run.py --source 0 --mirrored --show     # webcam, selfie view
    python projects/hand-gestures/run.py --tiles --landmark-score 0.8     # crowds of small hands
    python projects/hand-gestures/run.py --commands hand-commands.yaml    # saved from the page
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pipeline import HandGesturesConfig, HandGesturesPipeline
from remote_page import read_commands

from core.cli import base_parser, format_table, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--mode", choices=["track", "detect"],
                        help="track (default): also search where each hand was on the last "
                             "frame; detect: palm detector only (faster)")
    parser.add_argument("--tiles", action="store_true", default=None,
                        help="also detect palms in a left and a right square tile")
    parser.add_argument("--landmark-score", type=float, metavar="S",
                        help="drop crops whose hand-presence score is below S (default 0.9)")
    parser.add_argument("--mirrored", action="store_true", default=None,
                        help="the video is a mirrored / selfie view (swaps left and right)")
    parser.add_argument("--commands", type=Path, metavar="FILE",
                        help="hold time, wait and commands as saved from the page")
    args = parser.parse_args()
    if args.weights or args.device:
        parser.error("--weights and --device do not apply: hand-gestures runs the three "
                     "MediaPipe networks from Qualcomm AI Hub on the CPU (ONNX Runtime); "
                     "--confidence sets the palm detector threshold")

    overrides = overrides_from_args(args)
    for key in ("model.weights", "model.confidence", "model.device"):
        overrides.pop(key, None)
    overrides["hands.palm_score"] = args.confidence
    overrides["hands.mode"] = args.mode
    overrides["hands.tiles"] = args.tiles
    overrides["hands.landmark_score"] = args.landmark_score
    overrides["hands.mirrored"] = args.mirrored
    if args.commands:
        try:
            overrides.update(read_commands(args.commands))
        except (OSError, ValueError, yaml.YAMLError) as error:
            parser.error(str(error))
    config = load_config(args.config, HandGesturesConfig, overrides)
    if args.source and config.page:
        for name in {"title", "note"} - {key.removeprefix("page.") for key in overrides}:
            setattr(config.page, name, "")  # both are about the sample

    hands = config.hands
    print(f"source    {config.source}")
    pipeline = HandGesturesPipeline(config)
    print(f"model     MediaPipe hand gesture (Qualcomm AI Hub ONNX) on {pipeline.model.device}")
    print(f"hands     mode {hands.mode}{' + tiles' if hands.tiles else ''}, palm >= "
          f"{hands.palm_score:g}, landmarks >= {hands.landmark_score:g}")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    print_result(result)
    commands = pipeline.analytics.command_rows()
    print(f"\n{len(pipeline.analytics.reported_hands())} hands, {len(commands)} commands")
    if commands:
        shown = commands[:12]
        print(format_table(shown))
        if len(commands) > len(shown):
            print(f"... {len(commands) - len(shown)} more in {result.extras['commands']}")
    if "page" in result.extras:
        print(f"open      {result.extras['page']}")


if __name__ == "__main__":
    main()
