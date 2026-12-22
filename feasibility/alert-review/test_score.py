"""Model-free checks of the scoring maths: ``python test_score.py``."""

from __future__ import annotations

from prompts import parse
from questions import OPTIONS, contradicted, dismiss, options
from score import allowed_real, applies, best_rule, split, tally, threshold, within
from score2 import interval


def main() -> None:
    labels = {"a": "false", "b": "false", "c": "real", "d": "real", "e": "ambiguous"}
    counts = tally(list(labels), {"a", "c", "e"}, labels)
    assert counts == {"false": 2, "false_dismissed": 1, "real": 2, "real_dismissed": 1,
                      "ambiguous": 1, "ambiguous_dismissed": 1}
    assert not within(counts)
    assert [allowed_real(n) for n in (0, 19, 20, 39, 40, 100)] == [0, 0, 1, 1, 2, 2]

    rows = [{"id": key, "conf": value} for key, value in
            zip("abcde", ("0.1", "0.2", "0.8", "0.9", "0.0"), strict=True)]
    rule = best_rule(rows, labels)
    assert rule == ("conf", "<", 0.5)
    assert [applies(rule, r) for r in rows] == [True, True, False, False, True]
    assert best_rule([{"id": "c", "conf": "0.1"}, {"id": "a", "conf": "0.9"}], labels) == (
        "conf", ">", 0.5)

    probability = {"a": 0.9, "b": 0.3, "c": 0.4, "d": 0.2, "e": 0.0}
    assert threshold(rows, probability, labels) == 0.4  # no real alert may sit above it

    alerts = [{"id": str(i), "demo": "fall-detection", "clip": clip, "frame": "0", "fps": "25"}
              for i, clip in enumerate(["x", "x", "y", "z"])]
    sides = split(alerts, {"0": "false", "1": "false", "2": "false", "3": "real"})
    assert sides == {"x": "test", "y": "dev", "z": "dev"}

    assert parse("False alarm. The worker has a helmet.") == "false"
    assert parse("**Real** - no vest") == "real"
    assert parse("Verdict: unsure\nToo small.") == "unsure"
    assert parse("The statement is real.") == "unparsed"

    shown = [text for text, _ in options("hard_hat", "reversed")]
    assert shown == [text for text, _ in OPTIONS["hard_hat"]][::-1]
    assert contradicted("hard_hat", "given", [0.9, 0.1, 0.0, 0.0]) == (True, 0.9)
    assert contradicted("hard_hat", "reversed", [0.9, 0.1, 0.0, 0.0]) == (False, 0.0)
    assert dismiss([(True, 0.95), (True, 0.86)], 0.9)
    assert not dismiss([(True, 0.95), (True, 0.8)], 0.9)
    assert not dismiss([(True, 1.0), (False, 0.99)], 0.0)  # one order disagrees: keep the alarm

    low, high = interval(2, 40)  # the values scipy.stats.binomtest gives
    assert abs(low - 0.0061) < 1e-3 and abs(high - 0.1692) < 1e-3
    assert interval(0, 30)[0] == 0.0 and abs(interval(0, 30)[1] - 0.1157) < 1e-3
    print("ok")


if __name__ == "__main__":
    main()
