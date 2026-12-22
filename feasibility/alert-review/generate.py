"""Run the event-emitting demos over every source clip; events and snapshots go to cache/runs
(round 1, now the development set) or cache/runs_fresh (``--fresh``, the test set of round 2).

The settings marked ``loose`` are deliberately more trigger-happy than the demos' defaults, to
get natural false alarms (README.md, "Tap su kien"); the fresh clips are run with them only.
Finished runs are skipped.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from fresh import clips as fresh_clips

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CACHE = HERE / "cache"
RUNS = {False: CACHE / "runs", True: CACHE / "runs_fresh"}
CAVIAR = sorted((CACHE / "caviar").glob("*.mpg"))
EXTRA = CACHE / "extra"
FALL_CLIPS = 20  # of each GMDCSA24 subject, in the shuffled order of fresh.py: about half

# demo -> setting name -> extra command-line flags
SETTINGS: dict[str, dict[str, list[str]]] = {
    "ppe-compliance": {
        "default": [],
        "loose": ["--vest-share", "0.2", "--set", "hat.min_confidence=0.5"],
    },
    "helmet-check": {
        "default": [],
        "loose": ["--no-helmet-share", "0.1", "--min-readings", "2", "--min-box", "60",
                  "--set", "judge.min_no_votes=1"],
    },
    "fall-detection": {
        "loose": ["--set", "detection.torso_down_deg=45", "--set", "detection.min_drop=0.0",
                  "--set", "detection.fall_max_seconds=2.0", "--alert", "2"],
    },
    "abandoned-object": {
        "loose": ["--unattended", "2", "--abandoned", "4", "--confidence", "0.35",
                  "--set", "objects.max_size=0.2", "--no-snapshots"],
    },
    "traffic-violations": {
        "loose": ["--no-test-rules"],
    },
}


def sources(demo: str, fresh: bool = False) -> dict[str, Path]:
    """Source clips of one demo: clip name -> file."""
    if fresh:
        return {name: CACHE / file for name, (file, _) in fresh_clips(demo).items()
                if demo != "fall-detection" or int(name.split("x")[1]) <= FALL_CLIPS}
    sample = ROOT / "assets" / demo / "sample.mp4"
    if demo == "ppe-compliance":
        return {"sample": sample, "solar23236": EXTRA / "mixkit23236.mp4"}
    if demo == "fall-detection":
        clips = {path.stem: path for path in CAVIAR}
        clips["aikido"] = EXTRA / "aikido_full.webm"
        return clips
    if demo == "abandoned-object":
        return {path.stem: path for path in CAVIAR}
    return {"sample": sample}


def settings(demo: str, fresh: bool = False) -> list[str]:
    return ["loose"] if fresh else list(SETTINGS[demo])


def run(demo: str, setting: str, clip: str, source: Path, device: str, fresh: bool) -> None:
    out = RUNS[fresh] / demo / f"{clip}__{setting}"
    done = out / "done.txt"
    if done.exists():
        return
    command = [sys.executable, str(ROOT / "projects" / demo / "run.py"), "--source", str(source),
               "--output-dir", str(out), "--device", device,
               "--set", "events.evidence.clips=false", *SETTINGS[demo][setting]]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "log.txt").open("w", encoding="utf-8") as log:
        code = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    if code:
        print(f"FAILED {demo} {clip} {setting} (see {out / 'log.txt'})", flush=True)
        return
    done.write_bytes((" ".join(command[2:]) + "\n").encode())
    print(f"done {demo} {clip} {setting}", flush=True)


def main() -> None:
    """``python generate.py [demo ...] [--fresh] [--device cpu|cuda:0]``."""
    args = sys.argv[1:]
    fresh = "--fresh" in args
    args = [a for a in args if a != "--fresh"]
    device = "cpu"
    if "--device" in args:
        at = args.index("--device")
        device = args[at + 1]
        del args[at:at + 2]
    for demo in args or list(SETTINGS):
        for setting in settings(demo, fresh):
            for clip, source in sources(demo, fresh).items():
                run(demo, setting, clip, source, device, fresh)


if __name__ == "__main__":
    main()
