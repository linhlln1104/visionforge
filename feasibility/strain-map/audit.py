"""Summarise saved traces, controls and the raw image region near separation."""

import csv
import json
import zipfile

import cv2 as cv
import numpy as np
from pilot import CACHE, HOME


def stats(code):
    meta = json.loads((CACHE / f"{code}.json").read_text(encoding="utf8"))
    with (HOME / f"{code}.csv").open(encoding="utf8") as stream:
        data = list(csv.DictReader(stream))
    use = [row for row in data if row["gauge_percent"]]
    differences = [abs(float(r["lk_percent"]) - float(r["ncc_percent"])) for r in use]
    summary = dict(
        test=code,
        images=len(data) + 1,
        reported=len(use),
        withheld=len(data) - len(use),
        valid_cells=sum(int(r["valid_cells"]) for r in data),
        total_cells=207 * len(data),
        mean_between_methods_pp=np.mean(differences),
        max_between_methods_pp=max(differences),
        raw_peak_index=meta["force_peak_index"],
        force_rows=meta["force_rows"],
    )
    for name, control in meta["control"].items():
        for k, v in control.items():
            summary[f"{name}_{k}"] = v
    return summary


if __name__ == "__main__":
    rows = [stats(code) for code in ["1e-1mac01", "1e-1mac02"]]
    with (HOME / "checks.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    photos = []
    with zipfile.ZipFile(CACHE / "1e-1mac02.zip") as z:
        for idx in [514, 515, 516]:
            data = z.read(f"1e-1mac02/1e-1mac02-{idx:04d}.png")
            raw = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_GRAYSCALE)
            annotated = cv.copyMakeBorder(
                raw[40:376, 690:1280], 46, 0, 0, 2, cv.BORDER_CONSTANT, value=23
            )
            cv.putText(
                annotated, f"1e-1mac02   /   PNG {idx}", (15, 31), 0, 0.78, 240, 1, cv.LINE_AA
            )
            photos.append(annotated)
    assert cv.imwrite(str(HOME / "transition.jpg"), np.hstack(photos))
