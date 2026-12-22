"""Round 2: ``python score2.py`` picks a configuration on the development alerts and scores it on
the fresh ones, from cached answers. ``--dev`` stops after the choice. No model is loaded.

Reads alerts, labels and answers2 files; writes results2.csv (every configuration), choice.json
(the configuration chosen on development data) and decisions2.csv (every fresh alert).
"""

from __future__ import annotations

import json
import sys
from itertools import product
from math import comb
from pathlib import Path
from statistics import mean, median

from collect import read_csv
from questions import ONLY, ORDERS, STYLES, contradicted, dismiss
from score import FEATURES, allowed_real, applies, best_rule, read, tally, within, write

HERE = Path(__file__).resolve().parent
SIZES = ("2b", "4b")
LEAST = (0.0, 0.9, 0.99)
# input name -> the picture variants whose answers must all contradict the alert
INPUTS = {"full": ("full",), "crop": ("crop",), "both": ("both",), "frames": ("frames",),
          "full+late": ("full", "late")}


def labelled(suffix: str) -> tuple[list[dict], dict[str, str]]:
    alerts = read(f"alerts{suffix}.csv")
    labels = {r["id"]: r["label"] for r in read(f"labels{suffix}.csv")}
    if missing := [a["id"] for a in alerts if a["id"] not in labels]:
        raise SystemExit(f"{len(missing)} alerts have no label, e.g. {missing[:3]}")
    return alerts, labels


def answers(name: str, alerts: list[dict]) -> dict[tuple, dict[str, list[dict]]]:
    """(size, input, style) -> alert id -> its rows, one per picture variant and option order;
    complete runs only."""
    found: dict[tuple, list[dict]] = {}
    for size in SIZES:
        for row in read(f"answers2_{size}_{name}.csv"):
            found.setdefault((size, row["variant"], row["style"], row["id"]), []).append(row)
    out = {}
    for size, given, style in product(SIZES, INPUTS, STYLES):
        rows = {a["id"]: [r for v in INPUTS[given]
                          for r in found.get((size, v, style, a["id"]), [])]
                for a in alerts}
        wanted = {a["id"]: len(ORDERS) * sum(a["kind"] in ONLY.get(v, (a["kind"],))
                                             for v in INPUTS[given]) for a in alerts}
        if all(len(rows[i]) == wanted[i] for i in wanted):
            out[(size, given, style)] = rows
    return out


def verdicts(rows: list[dict], kind: str) -> list[tuple[bool, float]]:
    return [contradicted(kind, r["order"], [float(p) for p in r["probabilities"].split()])
            for r in rows]


def dismissed(rows: dict[str, list[dict]], alerts: list[dict], least: float) -> set[str]:
    return {a["id"] for a in alerts if dismiss(verdicts(rows[a["id"]], a["kind"]), least)}


def interval(hits: int, total: int, level: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) binomial interval, by bisection."""
    def at_most(k: int, p: float) -> float:
        return sum(comb(total, i) * p**i * (1 - p) ** (total - i) for i in range(k + 1))

    def solve(k: int, target: float) -> float:  # P(X <= k) falls as p grows
        low, high = 0.0, 1.0
        for _ in range(60):
            middle = (low + high) / 2
            low, high = (middle, high) if at_most(k, middle) > target else (low, middle)
        return (low + high) / 2

    tail = (1 - level) / 2
    return (0.0 if hits == 0 else solve(hits - 1, 1 - tail),
            1.0 if hits == total else solve(hits, tail))


def row_of(name: str, side: str, alerts: list[dict], gone: set[str],
           labels: dict[str, str]) -> dict:
    t = tally([a["id"] for a in alerts], gone, labels)
    return {"config": name, "set": side, **t, "within_limit": within(t)}


def show(row: dict) -> str:
    return (f"{row['config']:<30} {row['set']:<6} false {row['false_dismissed']:>3}/"
            f"{row['false']:<3} real {row['real_dismissed']:>2}/{row['real']:<3} "
            f"ambiguous {row['ambiguous_dismissed']}/{row['ambiguous']}  "
            f"{'ok' if row['within_limit'] else 'OVER'}")


def preference(row: dict) -> tuple:
    """Most false alerts dismissed; then fewer real ones, smaller model, simpler question and
    input, more cautious threshold."""
    size, given, style, least = row["key"]
    return (row["false_dismissed"], -row["real_dismissed"], -SIZES.index(size),
            -STYLES.index(style), -list(INPUTS).index(given), least)


def baseline(alerts: list[dict], labels: dict[str, str]) -> dict[str, tuple | None]:
    """One threshold on one detector number per demo, tuned on these alerts."""
    return {demo: best_rule([a for a in alerts if a["demo"] == demo], labels)
            for demo in sorted({a["demo"] for a in alerts})}


def by_rule(rules: dict[str, tuple | None], alerts: list[dict]) -> set[str]:
    return {a["id"] for a in alerts if applies(rules.get(a["demo"]), a)}


def configurations(name: str, alerts: list[dict], labels: dict[str, str]) -> list[dict]:
    rows = []
    for (size, given, style), got in answers(name, alerts).items():
        flips = sum(len({r["choice"] for r in got[a["id"]][:len(ORDERS)]}) > 1 for a in alerts)
        for least in LEAST:
            gone = dismissed(got, alerts, least)
            row = row_of(f"{size} {given} {style} p>={least}", name, alerts, gone, labels)
            row.update(key=(size, given, style, least), order_changes_choice=flips,
                       least_letter_mass=min(float(r["letter_mass"])
                                             for a in alerts for r in got[a["id"]]),
                       median_s=round(median(sum(float(r["seconds"]) for r in got[a["id"]])
                                             for a in alerts), 2))
            rows.append(row)
    return rows


def main() -> None:
    dev, dev_labels = labelled("")
    rules = baseline(dev, dev_labels)
    results = [row_of("baseline", "dev", dev, by_rule(rules, dev), dev_labels)]
    results += configurations("dev", dev, dev_labels)
    candidates = [r for r in results[1:] if r["within_limit"]]
    if not candidates:
        raise SystemExit("no configuration stays within the limit on real alerts")
    chosen = max(candidates, key=preference)
    print("baseline rules:", rules, "out of", FEATURES)
    for row in sorted(results, key=lambda r: (-r["within_limit"], -r["false_dismissed"])):
        print(show(row))
    print("CHOSEN on dev:", chosen["config"])
    if "--dev" not in sys.argv[1:]:
        fixed = json.loads((HERE / "choice.json").read_text(encoding="utf-8"))
        if fixed["config"] != chosen["config"]:
            raise SystemExit(f"choice.json says {fixed['config']}")
        results += score_fresh(chosen, rules)
    else:
        (HERE / "choice.json").write_bytes(
            (json.dumps({"config": chosen["config"], "key": chosen["key"],
                         "baseline": rules}, indent=1) + "\n").encode())
    keys = [k for k in dict.fromkeys(k for r in results for k in r) if k != "key"]
    write("results2.csv", [{k: r.get(k, "") for k in keys} for r in results])


def score_fresh(chosen: dict, rules: dict) -> list[dict]:
    """The verdict on the fresh alerts, per kind of alert, and one row per alert."""
    fresh, labels = labelled("_fresh")
    size, given, style, least = chosen["key"]
    gone_base = by_rule(rules, fresh)
    base = row_of("baseline", "fresh", fresh, gone_base, labels)
    rows = [base, *configurations("fresh", fresh, labels)]
    test = next(r for r in rows if r["config"] == chosen["config"])
    got = answers("fresh", fresh)[(size, given, style)]
    gone = dismissed(got, fresh, least)
    print("\nFRESH TEST")
    for row in rows:
        print(show(row), "<- chosen" if row is test else "")
    for kind in sorted({a["kind"] for a in fresh}):
        mine = [a for a in fresh if a["kind"] == kind]
        print(show(row_of(f"  chosen, {kind}", "fresh", mine, gone, labels)))
        print(show(row_of(f"  baseline, {kind}", "fresh", mine, gone_base, labels)))
    for what in ("false", "real"):
        low, high = interval(test[f"{what}_dismissed"], test[what])
        print(f"{what} dismissed {test[f'{what}_dismissed']}/{test[what]}: "
              f"95 % interval {low:.1%} to {high:.1%}")
    # looked at after the verdict, for context only
    first = list({(a["clip"], a["kind"], labels[a["id"]]): a for a in reversed(fresh)}.values())
    print(show(row_of("  one alert per clip, kind, label", "fresh", first, gone, labels)))
    beds = {r["id"]: "real" for r in read_csv(HERE / "labels_fresh.csv") if "bed" in r["note"]}
    print(show(row_of("  collapse onto a bed counted real", "fresh", fresh, gone,
                      labels | beds)))
    hindsight = by_rule(baseline(fresh, labels), fresh)
    print("for context, thresholds tuned on the test itself:",
          show(row_of("hindsight", "fresh", fresh, hindsight, labels)))
    passed = (2 * test["false_dismissed"] >= test["false"] and test["within_limit"]
              and (not base["within_limit"]
                   or test["false_dismissed"] > base["false_dismissed"]))
    print(f"allowed real dismissals: {allowed_real(test['real'])}")
    print("PASS" if passed else "FAIL")
    write("decisions2.csv", [
        {"id": a["id"], "label": labels[a["id"]],
         "decision": "dismiss" if a["id"] in gone else "keep",
         "baseline": "dismiss" if a["id"] in gone_base else "keep",
         "p_contradiction": round(mean(p for _, p in verdicts(got[a["id"]], a["kind"])), 4),
         "choices": " | ".join(f"{r['variant']}: {r['choice']}" for r in got[a["id"]]),
         "descriptions": " | ".join(dict.fromkeys(r["description"] for r in got[a["id"]]))}
        for a in fresh])
    return rows


if __name__ == "__main__":
    main()
