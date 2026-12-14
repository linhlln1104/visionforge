"""Name what each person is doing with a 400-action video model (Kinetics-400 ResNet-3D).

    python projects/action-recognition/run.py                    # sample video, default config
    python projects/action-recognition/run.py --source my.mp4 --mode frame --smoothing 1
"""

from __future__ import annotations

from pathlib import Path

from pipeline import ActionRecognitionConfig, ActionRecognitionPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--mode", choices=["person", "frame"],
                        help="person: one clip per tracked person (default); frame: whole frame")
    parser.add_argument("--smoothing", type=int, metavar="N",
                        help="majority vote over N windows (1 = none; default 3)")
    parser.add_argument("--hop", type=int, metavar="FRAMES",
                        help="sampled frames (15 fps) between windows (default 8)")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["action.mode"] = args.mode
    overrides["action.smoothing"] = args.smoothing
    overrides["action.hop"] = args.hop
    config = load_config(args.config, ActionRecognitionConfig, overrides)

    action = config.action
    print(f"source    {config.source}")
    print(f"mode      {action.mode}, 16-frame windows at {action.sample_fps:g} fps every "
          f"{action.hop} frames, vote over {action.smoothing}")
    pipeline = ActionRecognitionPipeline(config)
    detector = (f"{config.model.weights} on {pipeline.segmenter.device}, "
                if pipeline.segmenter is not None else "")
    print(f"models    {detector}{pipeline.classifier.name}")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    print_result(result)
    classifier = result.summary["classifier"]
    print(f"action model: {classifier['clips_classified']} clips, "
          f"{classifier['ms_per_clip']} ms each")


if __name__ == "__main__":
    main()
