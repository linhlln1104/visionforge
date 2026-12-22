"""Run the two demos on the footage of round 3 and write their alerts to ``alerts.csv``.

``python alerts.py run`` runs the demos on the CPU, three clips at a time, with the pilot's
``loose`` settings (finished clips are skipped); ``python alerts.py collect`` turns the events into
the table with the pilot's own reading, duplicate removal and limit per clip.
"""

# ruff: noqa: I001 - clips comes first: it adds the pilot's folder to the path
from __future__ import annotations

import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from clips import HERE, clips
import collect
import generate

CACHE = HERE / "cache"
DEMOS = ("fall-detection", "ppe-compliance")
SHORT = {"fall-detection": "fall", "ppe-compliance": "ppe"}

# the pilot's functions, pointed at this folder's footage and runs
collect.CACHE = CACHE
generate.RUNS = collect.RUNS = {True: CACHE / "runs"}


def sources(demo: str, fresh: bool = True) -> dict[str, Path]:
    return {name: CACHE / clip.file for name, clip in clips(demo).items()}


generate.sources = collect.sources = sources


def run() -> None:
    jobs = [(demo, name, path) for demo in DEMOS for name, path in sources(demo).items()]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda j: generate.run(j[0], "loose", j[1], j[2], "cpu", True), jobs))
    missing = [j[1] for j in jobs
               if not (CACHE / "runs" / j[0] / f"{j[1]}__loose" / "done.txt").exists()]
    print(f"{len(jobs)} clips, not finished: {missing or 'none'}", flush=True)


def table() -> None:
    alerts = []
    for demo in DEMOS:
        found = []
        for clip in sources(demo):
            folder = CACHE / "runs" / demo / f"{clip}__loose"
            for entry in collect.READERS[demo](clip, "loose", folder):
                if entry["snapshot"]:
                    entry["snapshot"] = (folder / entry["snapshot"]).relative_to(CACHE).as_posix()
                found.append(entry)
        kept = collect.cap(collect.dedupe(found))
        print(f"{demo}: {len(kept)} alerts kept of {len(found)}, "
              f"from {len({a['clip'] for a in kept})} of {len(sources(demo))} clips")
        alerts += kept
    collect.add_detector_numbers(alerts, True)
    counts: dict[str, int] = {}
    for entry in alerts:
        stem = f"{SHORT[entry['demo']]}-{entry['clip']}-{entry['frame']:05d}"
        counts[stem] = counts.get(stem, 0) + 1
        entry["id"] = f"{stem}-{counts[stem]}"
    with (HERE / "alerts.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, collect.FIELDS, extrasaction="ignore",
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(alerts)


if __name__ == "__main__":
    {"run": run, "collect": table}[sys.argv[1]]()
