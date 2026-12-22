"""Compare an exported event table against The Way Up hand annotations after inference."""

import argparse
import csv
import re
from pathlib import Path

import numpy as np
from logic import Cue
from scipy.optimize import linear_sum_assignment

from core.paths import ASSETS_DIR, REPO_ROOT
from core.runner import write_table

DEFAULT = REPO_ROOT / "outputs/climb-replay/sample_summary.csv"


def labelled_intervals(path):
    """Each usage entry can contain several inclusive occlusion ranges."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if not row or not row[0].strip():
                continue
            name = "".join(row[0].lower().split())
            if name[:2] not in ("lh", "rh") or name[2:] == "w":
                continue
            ref = Cue(name[0].upper(), int(name[2:]), int(row[1]), int(row[2]))
            hidden = set()
            for first, last in re.findall(r"(\d+)(?:\s*-\s*(\d+))?", ",".join(row[3:])):
                a, b = max(int(first), ref.first), min(int(last or first), ref.last)
                hidden.update(range(a, b + 1))
            yield ref, hidden


def read_labels(path):
    for ref, _ in labelled_intervals(path):
        yield ref


def overlap(a, b):
    if a.hand != b.hand or a.hold != b.hold:
        return 0.0
    intersection = min(a.last, b.last) - max(a.first, b.first) + 1
    return max(0, intersection) / (max(a.last, b.last) - min(a.first, b.first) + 1)


def audit(reference, proposed):
    """Maximise the number of matches above the threshold, then the temporal IoU."""
    weights = np.zeros((len(reference), len(proposed)))
    for i, ref in enumerate(reference):
        for j, pred in enumerate(proposed):
            weights[i, j] = overlap(ref, pred)
    cost = np.where(weights >= 0.5, weights + min(weights.shape) + 1, 0)
    r, c = linear_sum_assignment(cost, maximize=True)
    pairs = {i: j for i, j in zip(r, c, strict=True) if cost[i, j]}
    rows = []
    for i, ref in enumerate(reference):
        pred = proposed[pairs[i]] if i in pairs else None
        rows.append(
            dict(
                result="match" if pred else "miss",
                hold=ref.hold,
                hand=ref.hand,
                label_first=ref.first,
                label_last=ref.last,
                first=pred.first if pred else "",
                last=pred.last if pred else "",
                iou=round(overlap(ref, pred), 4) if pred else "",
            )
        )
    for j, pred in enumerate(proposed):
        if j not in pairs.values():
            rows.append(
                dict(
                    result="extra",
                    hold=pred.hold,
                    hand=pred.hand,
                    label_first="",
                    label_last="",
                    first=pred.first,
                    last=pred.last,
                    iou="",
                )
            )
    return rows


def audit_visibility(labelled, proposed):
    """Count hidden hand-frames independently of whole-event matching."""
    rows = audit([ref for ref, _ in labelled], proposed)
    for row, (ref, hidden) in zip(rows[: len(labelled)], labelled, strict=True):
        covered = set()
        for pred in proposed:
            if overlap(ref, pred):
                covered.update(hidden.intersection(range(pred.first, pred.last + 1)))
        row.update(
            fully_occluded=len(hidden) == ref.last - ref.first + 1,
            hidden_frames=len(hidden),
            hidden_covered=len(covered),
        )
    for row in rows[len(labelled) :]:
        row.update(fully_occluded="", hidden_frames="", hidden_covered="")
    return rows


def score(table, labelled):
    with table.open(encoding="utf-8-sig", newline="") as f:
        proposed = [
            Cue(r["hand"], int(r["hold"]), int(r["first"]), int(r["last"]))
            for r in csv.DictReader(f)
        ]
    rows = audit_visibility(labelled, proposed)
    n = sum(r["result"] == "match" for r in rows)
    full = [r for r in rows if r["fully_occluded"]]
    hits = sum(r["result"] == "match" for r in full)
    covered = sum(r["hidden_covered"] or 0 for r in rows)
    total = sum(r["hidden_frames"] or 0 for r in rows)
    print(
        f"{n} matches, {len(proposed) - n} extras, {len(labelled) - n} misses. "
        f"Fully occluded events matched {hits}/{len(full)}. "
        f"Occluded hand-frames covered {covered}/{total}."
    )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=DEFAULT)
    parser.add_argument("--labels", type=Path, default=ASSETS_DIR / "climb-replay/labels.csv")
    parser.add_argument("--baseline", type=Path, help="Previous event CSV for comparison only.")
    args = parser.parse_args()
    labelled = list(labelled_intervals(args.labels))
    if args.baseline:
        print("Baseline", end="  ")
        score(args.baseline, labelled)
        print("Current", end="   ")
    rows = score(args.table, labelled)
    path = write_table(args.table.with_name(args.table.stem + "_audit.csv"), rows)
    print(path)


if __name__ == "__main__":
    main()
