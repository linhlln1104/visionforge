"""Evaluate dish-level curves and approximate per-seed onsets on held-out sequences."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
NMS_IOU = 0.5
MATCH_IOU = 0.5
DISTANCE = 0.10
CONFIRM = 0.98
INTERVAL_MIN = 30


def iou(a, b):
    ya, xa, yb, xb = a[:4]
    yc, xc, yd, xd = b[:4]
    h = max(0.0, min(yb, yd) - max(ya, yc))
    w = max(0.0, min(xb, xd) - max(xa, xc))
    return h * w / ((yb - ya) * (xb - xa) + (yd - yc) * (xd - xc) - h * w)


def clean(boxes):
    # The TF graph suppresses overlapping boxes separately for the two classes.
    out = []
    for b in sorted(boxes, key=lambda b: -b[5]):
        if all(iou(a, b) < NMS_IOU for a in out):
            out.append(b)
    return out


def centres(boxes):
    b = np.array([a[:4] for a in boxes]).reshape(-1, 4)
    return (b[:, :2] + b[:, 2:]) / 2


def assign(cost, limit):
    rows, cols = linear_sum_assignment(np.where(cost <= limit, cost, 1e6))
    return {int(i): int(j) for i, j in zip(rows, cols, strict=True) if cost[i, j] <= limit}


def match(truth, pred):
    distance = np.array([[1 - iou(a, b) for b in pred] for a in truth])
    return assign(distance, 1 - MATCH_IOU)


def tracks(sequence):
    """Slots fixed at the first frame, indices into each frame's own detections."""
    anchor = centres(sequence[0])
    out = []
    for boxes in sequence:
        xy = centres(boxes)
        links = assign(np.linalg.norm(anchor[:, None] - xy[None, :], axis=2), DISTANCE)
        for slot, j in links.items():
            anchor[slot] = xy[j]
        out.append(links)
    return out


def first(positive):
    return next((i * INTERVAL_MIN for i, v in enumerate(positive) if v), None)


def delta(pred, truth):
    return None if None in (pred, truth) else pred - truth


def evaluate(name, rows):
    truth = [r["truth"] for r in rows]
    pred = [clean(r["pred"]) for r in rows]
    ref, observed = tracks(truth), tracks(pred)
    n, m = len(truth[0]), len(pred[0])
    if not m or not n or any(len(frame) != n for frame in truth):
        raise ValueError("This pilot assumes a constant population and a nonempty first frame")
    pairs = [match(a, b) for a, b in zip(truth, pred, strict=True)]
    confirmed = np.zeros((len(rows), m), bool)
    for t, links in enumerate(observed):
        for slot, j in links.items():
            b = pred[t][j]
            confirmed[t, slot] = b[4] == 2 and b[5] >= CONFIRM
    # Offline estimate, first of two consecutive high-confidence positives.
    confirmed[:-1] = confirmed[:-1] & confirmed[1:]
    confirmed[-1] = False
    confirmed = np.maximum.accumulate(confirmed, axis=0)
    rate_ref = np.array([sum(b[4] == 2 for b in frame) / n for frame in truth])
    raw_count = np.array([sum(b[4] == 2 for b in frame) for frame in pred])
    rate_est = confirmed.mean(axis=1)
    dish = dict(
        dish=name,
        n_ref=n,
        n_pred=m,
        frames=len(rows),
        raw_boxes=sum(len(r["pred"]) for r in rows),
        pred_boxes=sum(map(len, pred)),
        ref_boxes=sum(map(len, truth)),
        box_matches=sum(map(len, pairs)),
        wrong_class=0,
        status_errors=0,
        status_compared=0,
        false_positive=0,
        false_negative=0,
        cancelled_frames=0,
        id_mismatch=0,
        id_comparisons=0,
        ref_unassigned=sum(n - len(x) for x in ref),
        pred_unassigned=sum(m - len(x) for x in observed),
        first_pair_count=len(pairs[0]),
        rate_exact=int(np.isclose(rate_est, rate_ref).sum()),
        rate_mae_pp=float(np.abs(rate_est - rate_ref).mean() * 100),
        max_err_pp=float(np.abs(rate_est - rate_ref).max() * 100),
        t50_ref_min=first(rate_ref >= 0.5),
        raw_t50_min=first(raw_count / m >= 0.5),
        raw_count_drops=int((np.diff(raw_count) < 0).sum()),
        raw_rate_mae_pp=float(np.abs(raw_count / m - rate_ref).mean() * 100),
        raw_end=int(raw_count[-1]),
        t50_pred_min=first(rate_est >= 0.5),
        end_ref=int(round(rate_ref[-1] * n)),
        end_pred=int(confirmed[-1].sum()),
    )
    dish["t50_error_min"] = delta(dish["t50_pred_min"], dish["t50_ref_min"])
    dish["raw_t50_error_min"] = delta(dish["raw_t50_min"], dish["t50_ref_min"])
    frames = []
    for t, row in enumerate(rows):
        inverses = {j: k for k, j in observed[t].items()}
        status_errors = 0
        compared = 0
        for i, j in pairs[t].items():
            dish["wrong_class"] += int(truth[t][i][4] != pred[t][j][4])
            if j in inverses:
                on = confirmed[t, inverses[j]]
                labelled = truth[t][i][4] == 2
                status_errors += int(on != labelled)
                compared += 1
                dish["false_positive"] += int(on and not labelled)
                dish["false_negative"] += int(not on and labelled)
        dish["status_errors"] += status_errors
        dish["status_compared"] += compared
        dish["cancelled_frames"] += int(
            status_errors > 0 and np.isclose(rate_ref[t], rate_est[t]) and compared == n == m
        )
        for slot, i in ref[t].items():
            if slot in pairs[0] and i in pairs[t] and pairs[t][i] in inverses:
                dish["id_comparisons"] += 1
                dish["id_mismatch"] += int(inverses[pairs[t][i]] != pairs[0][slot])
        frames.append(
            dict(
                file=row["name"],
                minutes=t * INTERVAL_MIN,
                ref=sum(b[4] == 2 for b in truth[t]),
                single_frame=sum(b[4] == 2 for b in pred[t]),
                confirmed=int(confirmed[t].sum()),
                wrong_seeds=status_errors,
                compared_seeds=compared,
                ref_total=n,
                pred_total=m,
                rate_error_pp=round(100 * (rate_est[t] - rate_ref[t]), 3),
            )
        )
    events = []
    for i, j in sorted(pairs[0].items()):
        onset_ref = first(i in links and truth[t][links[i]][4] == 2 for t, links in enumerate(ref))
        onset_est = first(confirmed[:, j])
        y, x = centres(truth[0])[i]
        events.append(
            dict(
                dish=name,
                ref_id=i + 1,
                pred_id=j + 1,
                x=round(624 * x),
                y=round(624 * y),
                ref_min=onset_ref,
                pred_min=onset_est,
                error_min=delta(onset_est, onset_ref),
            )
        )
    return dish, frames, events, (truth, pred, ref, observed, confirmed, pairs)


def load(split):
    summary = (CACHE / "summary_ZM.txt").read_text()
    prefixes = summary.split(("VAL" if split == "eval" else "TEST") + "_PREFIX,")[1].split("]")[0]
    samples = defaultdict(dict)
    for line in (CACHE / f"{split}.jsonl").read_text().splitlines():
        row = json.loads(line)
        name, no = row["name"].split("_img")
        if f"'{name}'" not in prefixes:
            raise ValueError(f"Invalid data split {name}")
        samples[name][int(no[:3])] = row
    expected = 1 if split == "eval" else 9
    if len(samples) != expected:
        raise ValueError("Missing dishes")
    return {dish: [s[i] for i in range(1, 98)] for dish, s in sorted(samples.items())}


def save(name, items):
    with (ROOT / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
        w = csv.DictWriter(file, fieldnames=items[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(items)


def score(split):
    samples = load(split)
    dishes, frames, events = [], [], []
    for name, rows in samples.items():
        dish, counts, onsets, _ = evaluate(name, rows)
        print(dish)
        dishes.append(dish)
        frames.extend(counts)
        events.extend(onsets)
    totals = {
        k: sum(d[k] for d in dishes)
        for k in [
            "n_ref",
            "n_pred",
            "frames",
            "raw_boxes",
            "pred_boxes",
            "ref_boxes",
            "box_matches",
            "wrong_class",
            "status_errors",
            "status_compared",
            "false_positive",
            "false_negative",
            "cancelled_frames",
            "id_mismatch",
            "id_comparisons",
            "ref_unassigned",
            "pred_unassigned",
            "first_pair_count",
            "rate_exact",
            "raw_count_drops",
            "raw_end",
            "end_ref",
            "end_pred",
        ]
    }
    totals.update(
        rate_mae_pp=float(np.mean([d["rate_mae_pp"] for d in dishes])),
        raw_rate_mae_pp=float(np.mean([d["raw_rate_mae_pp"] for d in dishes])),
        raw_t50_abs_error_min=[
            abs(d["raw_t50_error_min"]) for d in dishes if d["raw_t50_error_min"] is not None
        ],
        raw_count_mae=float(np.mean([abs(f["single_frame"] - f["ref"]) for f in frames])),
        confirmed_count_mae=float(np.mean([abs(f["confirmed"] - f["ref"]) for f in frames])),
        raw_count_exact=sum(f["single_frame"] == f["ref"] for f in frames),
        t50_abs_error_min=[
            abs(d["t50_error_min"]) for d in dishes if d["t50_error_min"] is not None
        ],
        seconds=sum(r["seconds"] for rows in samples.values() for r in rows),
    )
    errors = [abs(e["error_min"]) for e in events if e["error_min"] is not None]
    totals.update(
        timed=len(errors),
        onset_mae_min=float(np.mean(errors)),
        onset_median_min=float(np.median(errors)),
        onset_max_min=max(errors),
        onset_within_hour=sum(x <= 60 for x in errors),
        missed=sum(e["ref_min"] is not None and e["pred_min"] is None for e in events),
        false=sum(e["ref_min"] is None and e["pred_min"] is not None for e in events),
    )
    print(split, totals)
    if split == "test":
        save("dishes", dishes)
        save("frames", frames)
        save("events", events)
        (ROOT / "summary.json").write_text(json.dumps(totals, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    score("eval")
    score("test")
