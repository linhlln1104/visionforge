"""Read the entire compressed sample against its independently supplied image labels."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from pipeline import DIGEST

from core.paths import ASSETS_DIR, REPO_ROOT
from core.review import matches_sample
from core.runner import write_table

ASSETS = ASSETS_DIR / "seed-germination"


def compare(rows, labels):
    if len(rows) != 97 or len(labels) != 97:
        raise ValueError("Run all 97 sample frames before scoring.")
    scored = []
    for i, (row, label) in enumerate(zip(rows, labels, strict=True)):
        if (
            int(row["frame"]) != i
            or int(label["frame"]) != i
            or float(row["hours"]) != float(label["elapsed_hours"])
        ):
            raise ValueError(f"Frame number or clock does not match the label at {i}.")
        actual = int(label["sprouted"])
        predicted = int(row["sprouted"])
        reference = 100 * actual / int(label["total"])
        reading = row["percent"]
        scored.append(
            dict(
                frame=i,
                image=label["source_image"],
                hours=row["hours"],
                actual=actual,
                predicted=predicted,
                error_pp=round(float(reading) - reference, 3)
                if reading not in ("", None)
                else None,
                count_flag=row.get("count_flag", row["review"]),
                possible_tips=int(row.get("possible_tips", 0)),
                review=row["review"],
            )
        )
    return scored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=REPO_ROOT / "outputs" / "seed-germination"
    )
    output = parser.parse_args().output_dir
    run = json.loads((output / "sample_summary.json").read_text(encoding="utf8"))
    if not run.get("sample") or not matches_sample(ASSETS / "sample.mp4", DIGEST):
        parser.error("These labels apply only to the bundled unmodified video.")
    with (
        (output / "sample_summary.csv").open(encoding="utf8") as f,
        (ASSETS / "labels.csv").open(encoding="utf8") as g,
    ):
        scored = compare(list(csv.DictReader(f)), list(csv.DictReader(g)))
    write_table(output / "sample_scored.csv", scored)
    errors = [abs(row["error_pp"]) for row in scored if row["error_pp"] is not None]
    print(
        f"{errors.count(0)} correct, {len(errors) - errors.count(0)} wrong, "
        f"{len(scored) - len(errors)} missing"
    )
    if errors:
        print(f"Mean absolute error {mean(errors):.2f} percentage points, worst {max(errors):g}")
    for key, name in [("count_flag", "Count changes and gaps"), ("review", "All review cues")]:
        flagged = [row for row in scored if row[key]]
        wrong = sum(row["error_pp"] not in (None, 0) for row in flagged)
        correct = sum(row["error_pp"] == 0 for row in flagged)
        print(
            f"{name} flag {len(flagged)} images with {wrong} incorrect, {correct} correct "
            f"and {len(flagged) - wrong - correct} missing readings"
        )
    print("Incorrect or missing frames (zero based)")
    print([r["frame"] for r in scored if r["error_pp"] != 0])


if __name__ == "__main__":
    main()
