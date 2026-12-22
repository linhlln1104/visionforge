"""Offline wrist-to-wall proximity pilot. Coordinates in 720 x 1280 source pixels."""

import argparse
import csv
import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fetch import CLIPS, DATA
from scipy.optimize import linear_sum_assignment

LABELS = ("L", "R")
OUT = Path(__file__).parent
RADIUS = 42.0
SWITCH = 3.5
SPREAD = 23.0
PROJECTION = 0.10


@dataclass
class Event:
    hand: str
    hold: int
    first: int
    last: int
    occluded: int = 0


def setup(person):
    prefix = DATA / person / CLIPS[person]
    meta = json.loads((prefix.parent / "pose.json").read_text())
    holds = json.loads(prefix.with_name(prefix.name + "_routeAnnotation.json").read_text())["holds"]
    centers = np.array(
        [[(h["topLeftCorner"][c] + h["bottomRightCorner"][c]) / 2 for c in "xy"] for h in holds]
    )
    enabled = np.array([not h["isFoothold"] for h in holds])
    body = np.zeros((meta["count"], 17, 3))
    # Focus on a full-size climber near the route, not small bystanders in the background.
    x0, x1 = centers[:, 0].min() - 90, centers[:, 0].max() + 90
    for i, dets in enumerate(meta["rows"]):

        def strength(p):
            left, t, r, b, c, _ = p["bbox"]
            return (b - t) * c if x0 < (left + r) * 0.5 < x1 else 0.0

        if dets and strength(p := max(dets, key=strength)) > 65:
            body[i] = p["joints"]
    return meta, centers, enabled, body


def decode(emission, ids):
    # Maximize accumulated evidence with a cost for entering or leaving a hold.
    n, k = emission.shape
    costs = np.full((k, k), SWITCH * 1.6)
    costs[0, :] = costs[:, 0] = SWITCH
    np.fill_diagonal(costs, 0)
    scores = np.zeros(k)
    best = np.empty((n, k), dtype=int)
    for i, e in enumerate(emission):
        paths = scores[:, None] - costs
        best[i] = np.argmax(paths, axis=0)
        scores = np.max(paths, axis=0) + e
    labels = np.empty(n, dtype=int)
    state = int(scores.argmax())
    for i in reversed(range(n)):
        labels[i] = ids[state]
        state = best[i, state]
    return labels


def infer(centers, enabled, body):
    ids = np.flatnonzero(enabled)
    wrist = body[:, 9:11, :2]
    conf = body[:, 9:11, 2]

    def distances(pts):
        return np.linalg.norm(pts[:, :, None, :] - centers[ids], axis=-1)

    base = distances(wrist)
    nearest = ids[base.argmin(axis=2)]
    nearest[(conf < 0.2) | (base.min(axis=2) > RADIUS)] = -1

    extension = wrist - body[:, 7:9, :2]
    norm = np.maximum(np.linalg.norm(extension, axis=-1), 1)
    reach = np.minimum(PROJECTION, 10 / norm) * (body[:, 7:9, 2] >= 0.2)
    estimated = wrist + extension * reach[:, :, None]
    dist = distances(estimated)
    reliability = np.clip(conf / 0.50, 0.12, 1)
    loss = np.minimum(0.92, dist**2 / (2 * SPREAD**2))
    evidence = reliability[:, :, None] * (0.65 - loss) - 0.02
    # Both hands can share the same hold. Test an extra vote from a close opposite wrist.
    shared = (
        (dist[:, ::-1, :] < 16)
        & (dist < 50)
        & (np.abs(estimated[:, :, 1, None] - centers[ids, 1]) < 20)
    )
    evidence += shared * 0.38
    evidence[conf < 0.05] = -0.05
    emission = np.concatenate((np.zeros_like(evidence[:, :, :1]), evidence), axis=2)
    result = np.stack([decode(emission[:, i], np.r_[-1, ids]) for i in range(2)], axis=1)
    # Comparator: accept the nearest hold when it wins a strict majority of 11 frames.
    wins = np.stack(
        [
            np.convolve((nearest == key)[:, side].astype(int), np.ones(11), "same")
            for key in ids
            for side in range(2)
        ]
    ).reshape(len(ids), 2, -1)
    majority = ids[wins.argmax(axis=0).T]
    majority[wins.max(axis=0).T < 6] = -1
    return {"nearest": nearest, "majority": majority, "sequence": result}


def segments(states):
    out = []
    for n, hand in enumerate(LABELS):
        arr = states[:, n]
        borders = np.r_[0, np.nonzero(np.diff(arr))[0] + 1, len(arr)]
        for i, j in zip(borders[:-1], borders[1:], strict=True):
            if arr[i] >= 0:
                out.append(Event(hand, int(arr[i]), int(i), int(j) - 1))
    return sorted(out, key=lambda e: e.first)


def truth(person, n):
    file = DATA / person / (CLIPS[person] + "_holdUsage.csv")
    events = []
    wall = 0
    with file.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        next(reader)
        for r in reader:
            if not r or not r[0].strip():
                continue
            item = "".join(r[0].lower().split())
            if item[:2] not in ("lh", "rh"):
                continue
            if item[2:] == "w":
                wall += 1
                continue
            a, b = int(r[1]), int(r[2])
            if not 0 <= a <= b < n:
                raise ValueError((r, n))
            occ = set()
            for left, h in re.findall(r"(\d+)(?:\s*-\s*(\d+))?", ",".join(r[3:])):
                occ.update(range(max(a, int(left)), min(b, int(h or left)) + 1))
            events.append(Event(item[0].upper(), int(item[2:]), a, b, len(occ)))
    return events, wall


def match(rows, preds, flipped=False):
    pairs = np.zeros((len(rows), len(preds)))
    for i, e in enumerate(rows):
        for j, p in enumerate(preds):
            if e.hold != p.hold or (e.hand != p.hand) != flipped:
                continue
            t = (min(e.last, p.last) - max(e.first, p.first) + 1) / (
                max(e.last, p.last) - min(e.first, p.first) + 1
            )
            if t >= 0.5:
                pairs[i, j] = t
    a, b = linear_sum_assignment((pairs > 0) * (min(pairs.shape) + 1) + pairs, maximize=True)
    return {int(i): int(j) for i, j in zip(a, b, strict=True) if pairs[i, j] > 0}


def save(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate(person):
    meta, centers, enabled, body = setup(person)
    t = time.perf_counter()
    results = infer(centers, enabled, body)
    elapsed = time.perf_counter() - t
    print(person, meta["count"], round(meta["seconds"], 3), round(elapsed, 3))
    refs, wall = truth(person, meta["count"])
    scores = []
    details = []
    for method, states in results.items():
        pred = segments(states)
        pairs = match(refs, pred)
        skipped = [r for i, r in enumerate(refs) if i not in pairs]
        extras = [p for j, p in enumerate(pred) if j not in pairs.values()]
        reversed_pairs = match(skipped, extras, True)
        stats = []
        for i, r in enumerate(refs):
            p = pred[pairs[i]] if i in pairs else None
            if p:
                stats.append((abs(r.first - p.first), abs(r.last - p.last)))
            details.append(
                dict(
                    person=person,
                    method=method,
                    state="hit" if p else "miss",
                    hand=r.hand,
                    hold=r.hold,
                    true_start=r.first,
                    true_end=r.last,
                    occluded_frames=r.occluded,
                    start=p.first if p else "",
                    end=p.last if p else "",
                )
            )
        for p in extras:
            details.append(
                dict(
                    person=person,
                    method=method,
                    state="extra",
                    hand=p.hand,
                    hold=p.hold,
                    true_start="",
                    true_end="",
                    occluded_frames="",
                    start=p.first,
                    end=p.last,
                )
            )
        error = np.mean(stats, axis=0).round(2) if stats else ("", "")
        scores.append(
            dict(
                person=person,
                route=CLIPS[person],
                method=method,
                frames=meta["count"],
                events=len(refs),
                tp=len(pairs),
                fp=len(extras),
                fn=len(skipped),
                wrong_hand=len(reversed_pairs),
                f1=round(2 * len(pairs) / (len(refs) + len(pred)), 4),
                start_mae=error[0],
                end_mae=error[1],
                wall_excluded=wall,
                unassigned_hand_frames=int((states == -1).sum()),
                on_hold_without_prediction=sum(
                    np.count_nonzero(states[e.first : e.last + 1, LABELS.index(e.hand)] == -1)
                    for e in refs
                ),
            )
        )
        if method == "sequence":
            print("truth/pred:", [(r.hand + str(r.hold), r.first, r.last) for r in refs])
            print([(p.hand + str(p.hold), p.first, p.last) for p in pred])
    print(*scores, sep="\n", flush=True)
    return scores, details


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("people", nargs="+", choices=list(CLIPS))
    args = parser.parse_args()
    print("scoring script", hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    summary, events = [], []
    for person in args.people:
        score, detail = evaluate(person)
        summary += score
        events += detail
    save("scores.csv", summary)
    save("events.csv", events)
