"""Feasibility only. Compare the frozen detector against manual readings after prediction."""

import csv
from statistics import median
from time import perf_counter

import numpy as np
from estimate import estimate, read_crop
from source import CACHE, HERE, REFERENCE, TRAIN, download, labels, test_names


def predict(names):
    ref = read_crop(CACHE / REFERENCE)
    start = perf_counter()
    rows = []
    for n in names:
        pred, dx, dy, score = estimate(ref, read_crop(CACHE / n))
        rows.append(dict(image=n, dx=dx, dy=dy, match=round(score, 3), pred_cm=pred))
    print("Read & measure, seconds", round(perf_counter() - start, 2))
    return rows


def score(rows):
    truth = dict(labels())
    prior = median(truth[n] for n in TRAIN)
    print("Baseline, cm", prior)
    for row in rows:
        y = row["ref_cm"] = truth[row["image"]]
        p = row["pred_cm"]
        row["error_cm"] = None if p is None else p - y
    for group, subset in [
        ("all", rows),
        ("night", [r for r in rows if r["image"][7:9] == "00"]),
        ("day", [r for r in rows if r["image"][7:9] != "00"]),
        (
            "time series",
            [r for r in rows if r["image"].startswith("P230610") and r["image"][7:9] != "00"],
        ),
    ]:
        refs = [r["ref_cm"] for r in subset]
        valid = [r for r in subset if r["pred_cm"] is not None]
        errs = np.abs([r["error_cm"] for r in valid])
        print(
            group,
            len(valid),
            "/",
            len(subset),
            "range",
            min(refs),
            max(refs),
            "MAE",
            errs.mean(),
            "max",
            errs.max(),
            "median",
            np.median(errs),
            "under 1,2 cm",
            np.sum(errs <= 1),
            np.sum(errs <= 2),
            "baseline MAE",
            np.mean([abs(prior - r["ref_cm"]) for r in valid]),
        )
        print(
            "ref>=160",
            sum(v >= 160 for v in refs),
            "TP",
            sum(r["pred_cm"] >= 160 and r["ref_cm"] >= 160 for r in valid),
            "FP",
            sum(r["pred_cm"] >= 160 and r["ref_cm"] < 160 for r in valid),
            "FN",
            sum(r["pred_cm"] < 160 and r["ref_cm"] >= 160 for r in valid),
        )
    with (HERE / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    download()
    names = test_names()
    assert not set(names) & set([*TRAIN, REFERENCE])
    rows = predict(names)
    score(rows)
