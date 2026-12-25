"""Count exercise repetitions per person from body pose.

    python projects/exercise-counter/run.py                      # sample video, default config
    python projects/exercise-counter/run.py --source my.mp4 --exercise squat --flexed 100
    python projects/exercise-counter/run.py --config projects/exercise-counter/config-workout.yaml

With ``config-workout.yaml`` it goes through a whole training: it finds the exercises and the
sets by itself (``session.py``).
"""

from __future__ import annotations

from pathlib import Path

import session_page
import yaml
from pipeline import ExerciseCounterConfig, ExerciseCounterPipeline
from session import WorkoutConfig, WorkoutPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def is_workout(path: Path) -> bool:
    """Whether a config describes a whole training (``exercises:``) or one exercise."""
    return "exercises" in (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})


def run_workout(args, overrides: dict) -> None:
    config = load_config(args.config, WorkoutConfig, overrides)
    if args.source:  # the note is about the sample
        config = config.model_copy(update={"page": session_page.for_own_video(config.page)})
    print(f"source    {config.source}")
    pipeline = WorkoutPipeline(config)
    print(f"model     {config.model.weights} on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    print_result(result)
    totals = result.summary["totals"]
    print(f"{totals['repetitions']} repetitions in {totals['sets']} sets, "
          f"{totals['to_check']} to check")
    if "training" in result.extras:
        print(f"open     {result.extras['training']}")


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--exercise", help="preset from the config's 'presets' "
                                           "(squat, push-up, pull-up, sit-up ...)")
    parser.add_argument("--extended", type=float, metavar="DEG",
                        help="angle above which the joint is extended (preset's extended_angle)")
    parser.add_argument("--flexed", type=float, metavar="DEG",
                        help="angle below which the joint is flexed (preset's flexed_angle)")
    parser.add_argument("--min-rep", type=float, metavar="SECONDS",
                        help="shortest cycle counted as a repetition (preset's min_rep_seconds)")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    if is_workout(args.config):
        if any(v is not None for v in (args.exercise, args.extended, args.flexed, args.min_rep)):
            parser.error("--exercise, --extended, --flexed and --min-rep are for a config with "
                         "one exercise; here the exercises are in the config")
        run_workout(args, overrides)
        return
    overrides["exercise"] = args.exercise
    config = load_config(args.config, ExerciseCounterConfig, overrides)
    config = config.with_preset(extended_angle=args.extended, flexed_angle=args.flexed,
                                min_rep_seconds=args.min_rep)
    if args.source and config.page is not None:  # the note is about the sample
        config = config.model_copy(
            update={"page": config.page.model_copy(update={"note": ""})})

    preset = config.preset
    print(f"source    {config.source}")
    print(f"exercise  {config.exercise}: {'-'.join(preset.joints)} angle, "
          f"{preset.extended_label} > {preset.extended_angle:g} deg, "
          f"{preset.flexed_label} < {preset.flexed_angle:g} deg")
    pipeline = ExerciseCounterPipeline(config)
    print(f"model     {config.model.weights} on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    print_result(result)
    if "logbook" in result.extras:
        print(f"open     {result.extras['logbook']}")


if __name__ == "__main__":
    main()
