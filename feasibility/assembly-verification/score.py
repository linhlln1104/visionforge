"""Score independent PSR milestones after the frozen inference pass, never feed them back."""
import csv
import json
from collections import deque
from pathlib import Path

from fetch import CLIPS, ROOT

OUT = Path(__file__).resolve().parent
STEPS = {3: 'front chassis', 6: 'front pin', 9: 'rear chassis', 15: 'front rear pin',
         18: 'rear rear pin', 21: 'bracket', 24: 'bracket screw', 27: 'front wheels',
         30: 'rear wheels'}
COMPLETE = '11110111111'


def decisions(detections):
    recent = deque(maxlen=5)
    first, stable = {}, []
    for row in detections:
        state = row['state']
        recent.append(state)
        if recent.count(state) < 3 or state in ('-', 'background'):
            continue
        t = float(row['t'])
        stable.append((t, state))
        if state.isdigit():
            for step in STEPS:
                if state[step // 3] == '1':
                    first.setdefault(step, t)
    end = float(detections[-1]['t'])
    latest = stable[-1] if stable and end - stable[-1][0] <= 10 else None
    return first, latest, [(t, state) for j, (t, state) in enumerate(stable)
                           if not j or state != stable[j - 1][1]]


def truth(clip):
    first, final, errors = {}, set(), []
    with (ROOT / f"{clip}_PSR_labels_with_errors.csv").open(newline="") as f:
        for frame, code, description in csv.reader(f):
            t, code = int(Path(frame).stem) / 10, int(code)
            key = code - code % 3
            if code % 3 == 0:
                first.setdefault(key, t)
                final.add(key)
            else:
                final.discard(key)
                if code % 3 == 1:
                    errors.append([t, description])
    return first, set(STEPS) <= final, errors


def score(clip, rows, table):
    observed, latest, changes = decisions(rows)
    actual, complete, errors = truth(clip)
    counts = dict(on_time=0, early=0, late=0, missed=0, false=0, absent=0)
    for step, name in STEPS.items():
        x, y = actual.get(step), observed.get(step)
        delta = round(y - x, 1) if x is not None and y is not None else None
        if x is None:
            result = "absent" if y is None else "false"
        elif y is None:
            result = "missed"
        elif abs(delta) <= 5:
            result = "on_time"
        else:
            result = "early" if delta < 0 else "late"
        counts[result] += 1
        table.writerow([clip, name, x, y, delta, result])
    return dict(samples=len(rows), last_sample_s=float(rows[-1]['t']), true_steps=len(actual),
                predicted_steps=len(observed), counts=counts, labelled_complete=complete,
                final_candidate=bool(latest and latest[1] == COMPLETE), latest=latest,
                annotated_errors=errors, changes=changes)


if __name__ == "__main__":
    with (OUT / "detections.csv").open(newline="") as f:
        data = list(csv.DictReader(f))
    with (OUT / "steps.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip", "step", "target_s", "first_stable_s", "delay_s", "result"])
        result = {clip: score(clip, [r for r in data if r["clip"] == clip], writer)
                  for clip in CLIPS}
    report = json.dumps(result, indent=2)
    (OUT / "summary.json").write_text(report + "\n")
    print(report)
