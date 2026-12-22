"""Random search, then hill climbing, of the planner's parameters on development clips 001-100.

    python tune.py            # prints the best parameters; copy them into reframe.Params

The objective is mean IoU against the annotators. The search ranges keep the camera calm:
speed limit at most 0.6 frame widths per second, at least 0.2 s of easing, a real price per move.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from metrics import against_people, load_references
from reframe import Params, crop_boxes, load, plan

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
ASPECT = 1 / 3
RANGES = {
    "min_confidence": (0.2, 0.6),
    "animal": (0.5, 2.0),
    "vehicle": (0.2, 1.5),
    "other": (0.0, 1.0),
    "size_power": (0.0, 1.2),
    "moving_boost": (0.0, 3.0),
    "centre_pull": (0.0, 1.0),
    "face": (0.0, 1.5),
    "motion": (0.0, 1.5),
    "saliency": (0.0, 1.5),
    "centre": (0.0, 1.5),
    "move_cost": (1.0, 12.0),
    "max_speed": (0.15, 0.6),
    "ease_seconds": (0.2, 0.8),
    "still_range": (0.0, 0.1),
}
_clips: list = []


def load_development() -> None:
    for clip in range(1, 101):
        signals = load(CACHE / "signals" / f"{clip:03d}.npz")
        _clips.append((signals, load_references(CACHE / "retarget" / "ann", clip)))


def evaluate(params: Params) -> float:
    """Mean IoU over the development clips."""
    values = []
    for signals, references in _clips:
        boxes = crop_boxes(plan(signals, ASPECT, params), signals["size"], ASPECT)
        values.append(against_people(boxes, references).mean())
    return float(np.mean(values))


def draw(rng: np.random.Generator) -> Params:
    return replace(Params(), **{k: float(rng.uniform(*v)) for k, v in RANGES.items()})


def nudge(params: Params, rng: np.random.Generator) -> Params:
    """Move a few parameters by up to 15 % of their range."""
    changes = {}
    for key in rng.choice(list(RANGES), size=rng.integers(1, 5), replace=False):
        low, high = RANGES[key]
        value = getattr(params, key) + rng.normal(0, 0.15 * (high - low))
        changes[str(key)] = float(np.clip(value, low, high))
    return replace(params, **changes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--random", type=int, default=240)
    parser.add_argument("--rounds", type=int, default=30)
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    with Pool(args.workers, initializer=load_development) as pool:
        trials = [Params()] + [draw(rng) for _ in range(args.random)]
        scores = pool.map(evaluate, trials)
        best = int(np.argmax(scores))
        params, score = trials[best], scores[best]
        print(f"defaults {scores[0]:.4f}, best random {score:.4f}", flush=True)
        for step in range(args.rounds):
            trials = [nudge(params, rng) for _ in range(args.workers * 2)]
            scores = pool.map(evaluate, trials)
            best = int(np.argmax(scores))
            if scores[best] > score:
                params, score = trials[best], scores[best]
            print(f"round {step + 1}: {score:.4f}", flush=True)
    rounded = {k: round(v, 3) for k, v in asdict(params).items()}
    result = {"dev_iou": round(score, 4), "params": rounded}
    (HERE / "tuned.json").write_text(json.dumps(result, indent=1) + "\n", newline="\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
