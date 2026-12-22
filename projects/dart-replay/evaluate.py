"""Compare machine suggestions with Dartscribe's detected labels on the exact sample."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from logic import MARKS

from core.paths import ASSETS_DIR, REPO_ROOT


def compare(rows, labels):
    if len(rows) != 45 or any(
        (int(row["frame"]), int(row["group"]), int(row["step"])) != (i, *divmod(i, 5))
        for i, row in enumerate(rows)
    ):
        raise ValueError("Expected all 45 frames in order")
    ref = {
        (int(r["group"]), int(r["step"])): int(r["label_points"])
        for r in labels
        if r["origin"] == "detected"
    }
    expected = {(g, i) for g in range(9) for i in (1, 2, 3)}
    if len(labels) != 27 or set(ref) != expected:
        raise ValueError("Expected the 27 original detected labels")
    results = {}
    for split, groups in [("development", range(3)), ("comparison", range(3, 9))]:
        for field, removal in [
            ("single", "removal_single_flag"),
            ("suggestion", "removal_multi_flag"),
        ]:
            counts = Counter(same=0, different=0, hold=0, removal_flags=0)
            for row in rows:
                g, step = int(row["group"]), int(row["step"])
                if g not in groups:
                    continue
                tag = row[field]
                if step in (0, 4):
                    if tag:
                        raise ValueError("Only throw rows may suggest a bed")
                    if step == 4 and str(row[removal]) == "True":
                        counts["removal_flags"] += 1
                    continue
                if not tag:
                    counts["hold"] += 1
                elif tag in MARKS[2:]:
                    points = 0 if tag == "OUT" else int(tag[1:]) * dict(S=1, T=3, D=2, B=1)[tag[0]]
                    counts["same" if points == ref[g, step] else "different"] += 1
                else:
                    raise ValueError("Unknown bed")
            results[f"{split}_{field}"] = dict(counts)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=REPO_ROOT / "outputs/dart-replay", type=Path)
    args = parser.parse_args()
    info = json.loads((args.output_dir / "sample_summary.json").read_text(encoding="utf-8"))
    if not info.get("sample"):
        parser.error("Evaluation requires the exact bundled recording.")
    with (
        (args.output_dir / "sample_summary.csv").open(encoding="utf-8") as data,
        (ASSETS_DIR / "dart-replay/reference.csv").open(encoding="utf-8") as reference,
    ):
        result = compare(list(csv.DictReader(data)), list(csv.DictReader(reference)))
    print("Agreement with detected labels from the training data. No independent accuracy.")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
