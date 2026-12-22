"""Describe exposure to occlusion on frames labelled as using a numbered handhold."""

import numpy as np
from fetch import CLIPS
from trial import LABELS, infer, save, setup, truth


def run():
    results = []
    for name in CLIPS:
        meta, c, m, b = setup(name)
        predictions = infer(c, m, b)
        events, _ = truth(name, meta["count"])
        for method, states in predictions.items():
            for category in ("all", "fully_occluded", "partially_visible"):
                chosen = [
                    e
                    for e in events
                    if category == "all"
                    or (e.occluded == e.last - e.first + 1) == (category == "fully_occluded")
                ]
                correct = missing = other = opposite = 0
                for e in chosen:
                    part = states[e.first : e.last + 1]
                    side = LABELS.index(e.hand)
                    held = part[:, side]
                    correct += np.count_nonzero(held == e.hold)
                    missing += np.count_nonzero(held == -1)
                    other += np.count_nonzero((held >= 0) & (held != e.hold))
                    opposite += np.count_nonzero((held != e.hold) & (part[:, 1 - side] == e.hold))
                results.append(
                    dict(
                        person=name,
                        method=method,
                        category=category,
                        events=len(chosen),
                        hand_frames=correct + missing + other,
                        correct=correct,
                        missing=missing,
                        other_hold=other,
                        other_hand_only=opposite,
                    )
                )
    save("coverage.csv", results)


if __name__ == "__main__":
    run()
