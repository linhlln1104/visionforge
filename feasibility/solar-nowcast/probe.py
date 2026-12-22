"""Compare persistence and two same-horizon ridge forecasts, by entire unseen dates."""

import csv
import json
import time

import cv2
import numpy as np
from review import gallery, review
from samples import DROP, HERE, HORIZON, MIN, TEST, TRAIN, meter, samples, stanford_test_days

PENALTIES = (0.001, 0.01, 0.1, 1.0, 10.0)
MODELS = ("current", "history", "sky")


def fit_predict(train, delta, x, penalty):
    """Ridge on change in output. Scale from training data only."""
    mean = train.mean(0)
    scale = np.maximum(train.std(0), 1e-6)
    z = (train - mean) / scale
    weights = np.linalg.solve(
        z.T @ z + len(z) * penalty * np.eye(z.shape[1]), z.T @ (delta - delta.mean())
    )
    return (x - mean) / scale @ weights + delta.mean()


def select(data, x):
    delta = (data.observed - data.current).to_numpy()
    stamps = data.origin.dt.date
    errors = []
    for day in TRAIN[2:]:
        early = (stamps < day).to_numpy()
        later = (stamps == day).to_numpy()
        errors.append(
            [
                np.abs(fit_predict(x[early], delta[early], x[later], reg) - delta[later]).mean()
                for reg in PENALTIES
            ]
        )
    cv_mae = np.mean(errors, axis=0)
    return PENALTIES[np.argmin(cv_mae)], dict(zip(PENALTIES, cv_mae.tolist(), strict=True))


def episodes(stamps, flag):
    """An episode is one contiguous run of qualifying *forecast origins*."""
    runs = []
    for t in stamps[flag]:
        if runs and runs[-1][1] + MIN == t:
            runs[-1][1] = t
        else:
            runs.append([t, t])
    return runs


def count_matches(predicted, observed):
    # Disjoint ordered runs. A prediction can explain at most one observed run.
    matches = 0
    index = 0
    for start, end in predicted:
        while index < len(observed) and observed[index][1] < start:
            index += 1
        if index < len(observed) and observed[index][0] <= end:
            matches += 1
            index += 1
    return dict(tp=matches, fp=len(predicted) - matches, fn=len(observed) - matches)


def score(data):
    true = data.current - data.observed >= DROP
    observed = episodes(data.origin, true)
    report = {"n": len(data), "positive_windows": int(true.sum()), "events": len(observed)}
    for method in MODELS:
        pred = data.current - data[method] >= DROP
        error = data[method] - data.observed
        report[method] = {
            "mae_kw": float(error.abs().mean()),
            "rmse_kw": float(np.sqrt(np.mean(error**2))),
            "episodes": count_matches(episodes(data.origin, pred), observed),
            "windows": {
                "tp": int((pred & true).sum()),
                "fp": int((pred & ~true).sum()),
                "fn": int((~pred & true).sum()),
            },
        }
    return report


def replay(data, images):
    """Index measured drops for retrospective review. Outside the forecasting model."""
    drop = data.current - data.observed
    with (HERE / "drops.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["start", "end", "max_drop_t", "loss_kw", "image_t", "image_t_plus_5"])
        for start, end in episodes(data.origin, drop >= DROP):
            i = drop[data.origin.between(start, end)].idxmax()
            t = data.origin[i]
            writer.writerow(
                [
                    start,
                    end,
                    t,
                    round(drop[i], 6),
                    *(
                        s.strftime("%Y%m%d%H%M%S.jpg") if s in images else ""
                        for s in (t, t + HORIZON * MIN)
                    ),
                ]
            )


def main():
    start = time.perf_counter()
    cv2.setNumThreads(1)
    assert max(TRAIN) < min(TEST)
    assert not set(TRAIN + TEST) & stanford_test_days()
    pv = meter()
    train, base, visual, previews, train_info = samples(TRAIN, pv)
    del previews
    history_reg, history_cv = select(train, base)
    combined = np.column_stack([base, visual])
    sky_reg, sky_cv = select(train, combined)
    print("Development only", train_info, history_cv, sky_cv, flush=True)
    observed_change = (train.observed - train.current).to_numpy()
    test, x0, x1, images, test_info = samples(TEST, pv)
    test["history"] = test.current + fit_predict(base, observed_change, x0, history_reg)
    test["sky"] = test.current + fit_predict(
        combined, observed_change, np.column_stack([x0, x1]), sky_reg
    )
    report = {
        "training": train_info,
        "ridge": {"history": history_reg, "sky": sky_reg},
        "validation_mae_kw": {"history": history_cv, "sky": sky_cv},
        "testing": test_info,
        "pooled": score(test),
        "days": {str(d): score(group) for d, group in test.groupby(test.origin.dt.date)},
        "elapsed_s": round(time.perf_counter() - start, 2),
    }
    (HERE / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    test.to_csv(HERE / "predictions.csv", index=False, float_format="%.9f")
    print(json.dumps(report["pooled"], indent=2), flush=True)

    replay(test, images)
    review(test, images, pv)
    gallery(images)


if __name__ == "__main__":
    main()
