"""Numbers of round 3 in the README, from the saved decisions (no model is run).

``python score_round3.py OUT``: OUT is what ``check_demo.py`` wrote for ``round3/alerts.csv``.
Intervals resample whole clips (10,000 times): alerts of one clip are not independent.
"""

from __future__ import annotations

import csv
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCES = {"ca": "CAUCAFall", "ur": "UR Fall", "gm": "GMDCSA24", "mix": "Mixkit"}
DOUBTFUL = ("fall-ca038-00018-1", "fall-gm3x25-00024-1")


def rows_of(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def source(clip: str) -> str:
    return next((name for start, name in SOURCES.items() if clip.startswith(start)), "NASA")


def rate(rows: list[dict[str, str]]) -> str:
    """Set aside / all, share, and the 95 % interval over clips."""
    if not rows:
        return "-"
    clips = sorted({r["clip"] for r in rows})
    total = np.array([sum(r["clip"] == c for r in rows) for c in clips])
    aside = np.array([sum(r["clip"] == c and r["decision"] == "set aside" for r in rows)
                      for c in clips])
    pick = np.random.default_rng(0).integers(0, len(clips), (10_000, len(clips)))
    low, high = np.percentile(aside[pick].sum(1) / total[pick].sum(1), (2.5, 97.5))
    return (f"{aside.sum()}/{total.sum()} = {aside.sum() / total.sum():.0%} "
            f"[{low:.0%}, {high:.0%}], {len(clips)} clips")


def main() -> None:
    alerts = {a["id"]: a for a in rows_of(HERE / "round3" / "alerts.csv")}
    rows = [r | {"clip": alerts[r["id"]]["clip"]} for r in rows_of(Path(sys.argv[1]))]
    groups: dict[str, Callable[[dict[str, str]], bool]] = {
        "all": lambda r: True,
        "fall": lambda r: r["kind"] == "fall",
        "hard hat": lambda r: r["kind"] == "hard_hat",
        "vest": lambda r: r["kind"] == "vest",
        "neighbour": lambda r: "neighbour" in r["note"],
        "bed": lambda r: "bed" in r["note"],
    }
    for name in (*SOURCES.values(), "NASA"):
        groups[name] = lambda r, name=name: source(r["clip"]) == name
    for name, keep in groups.items():
        part = [r for r in rows if keep(r)]
        for label in ("false", "real", "ambiguous"):
            print(f"{name:<10} {label:<9} {rate([r for r in part if r['label'] == label])}")
    print("\nKept without review:", sum(r["reviewed"] == "False" for r in rows))
    print("\nReal alerts set aside, and the doubtful labels:")
    for r in rows:
        if (r["label"] == "real" and r["decision"] == "set aside") or r["id"] in DOUBTFUL:
            print(f"  {r['id']} {r['label']} {r['decision']} | {r['note']} | {r['answers']}")


if __name__ == "__main__":
    main()
