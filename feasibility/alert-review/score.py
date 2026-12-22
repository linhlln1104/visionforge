"""Score the cached answers against the hand labels: ``python score.py``. No model is loaded.

Reads alerts.csv, labels.csv and answers_{2b,4b}.csv; applies the rules of README.md (split,
baseline, choice of configuration on the development scenes) and writes results.csv (per
configuration), split.csv (per scene) and decisions.csv (per alert).
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
SIZES = ("2b", "4b")
VARIANTS = ("full", "crop", "frames", "overlay")
SELECTABLE = ("full", "crop", "frames")
WORDINGS = ("base", "swapped", "reworded")
FEATURES = ("conf", "duration_s", "box_h", "share")
HELMET_CUTS_S = (10.2, 22.68)
PPE_CUT_S = 20.0


def read(name: str) -> list[dict]:
    path = HERE / name
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write(name: str, rows: list[dict]) -> None:
    with (HERE / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def scene(alert: dict) -> str:
    """The stretch of video an alert belongs to: the unit of the split."""
    seconds = int(alert["frame"]) / float(alert["fps"])
    if alert["demo"] == "helmet-check":
        return f"helmet-shot{1 + sum(seconds >= cut for cut in HELMET_CUTS_S)}"
    if alert["demo"] == "ppe-compliance" and alert["clip"] == "sample":
        return f"ppe-shot{1 + (seconds >= PPE_CUT_S)}"
    return alert["clip"]


def split(alerts: list[dict], labels: dict[str, str]) -> dict[str, str]:
    """``dev`` or ``test`` for every scene, balancing the false alerts of each demo."""
    members: dict[str, list[dict]] = {}
    for alert in alerts:
        members.setdefault(scene(alert), []).append(alert)
    false = {s: sum(labels[a["id"]] == "false" for a in m) for s, m in members.items()}
    sides: dict[str, str] = {}
    held = {side: Counter() for side in ("test", "dev")}
    for name in sorted(members, key=lambda s: (-false[s], -len(members[s]), s)):
        demos = {a["demo"] for a in members[name]}
        side = min(("test", "dev"), key=lambda s: (sum(held[s][d] for d in demos),
                                                   held[s]["false"], held[s]["all"]))
        sides[name] = side
        for alert in members[name]:
            if labels[alert["id"]] == "false":
                held[side][alert["demo"]] += 1
                held[side]["false"] += 1
            held[side]["all"] += 1
    return sides


def tally(ids: list[str], dismissed: set[str], labels: dict[str, str]) -> dict[str, int]:
    """False and real alerts among ``ids``, and how many of each were dismissed."""
    out = {f"{kind}{suffix}": 0 for kind in ("false", "real", "ambiguous")
           for suffix in ("", "_dismissed")}
    for key in ids:
        out[labels[key]] += 1
        out[f"{labels[key]}_dismissed"] += key in dismissed
    return out


def allowed_real(real: int) -> int:
    """Real alerts that may be dismissed: at most 5 % and never more than 2."""
    return min(2, int(0.05 * real + 1e-9))


def within(t: dict[str, int]) -> bool:
    return t["real_dismissed"] <= allowed_real(t["real"])


def best_rule(rows: list[dict], labels: dict[str, str]) -> tuple | None:
    """The threshold on one feature that dismisses most false alerts within the real limit."""
    decided = [r for r in rows if labels[r["id"]] != "ambiguous"]
    real = sum(labels[r["id"]] == "real" for r in decided)
    best, score = None, (0, 0)
    for feature in FEATURES:
        values = sorted({float(r[feature]) for r in decided if r.get(feature)})
        cuts = [(a + b) / 2 for a, b in zip(values, values[1:], strict=False)]
        for cut in cuts:
            for below in (True, False):
                rule = (feature, "<" if below else ">", round(cut, 4))
                got = [labels[r["id"]] for r in decided if applies(rule, r)]
                candidate = (got.count("false"), -got.count("real"))
                if got.count("real") <= allowed_real(real) and candidate > score:
                    best, score = rule, candidate
    return best


def applies(rule: tuple | None, row: dict) -> bool:
    """True when the baseline rule would dismiss this alert."""
    if rule is None or not row.get(rule[0]):
        return False
    value = float(row[rule[0]])
    return value < rule[2] if rule[1] == "<" else value > rule[2]


def threshold(rows: list[dict], probability: dict[str, float], labels: dict[str, str]) -> float:
    """Lowest cut on P(false) that keeps the development real alerts within the limit."""
    real = sorted((probability[r["id"]] for r in rows if labels[r["id"]] == "real"),
                  reverse=True)
    spare = allowed_real(len(real))
    return real[spare] if len(real) > spare else 1.0


def row_of(name: str, side: str, ids: list[str], dismissed: set[str],
           labels: dict[str, str]) -> dict:
    t = tally(ids, dismissed, labels)
    return {"config": name, "split": side, **t, "within_limit": within(t)}


def show(row: dict) -> str:
    return (f"{row['config']:<30} {row['split']:<5} false {row['false_dismissed']:>2}/"
            f"{row['false']:<2}  real {row['real_dismissed']:>2}/{row['real']:<2}  "
            f"ambiguous {row['ambiguous_dismissed']}/{row['ambiguous']}  "
            f"{'ok' if row['within_limit'] else 'OVER'}")


def partial(alerts: list[dict], labels: dict[str, str], sides: dict[str, str],
            baseline: set[str], answers: dict[tuple, dict]) -> None:
    """Counts over the alerts answered so far, beside the baseline on the same alerts.

    Not a result: the answered alerts are whichever came first in alerts.csv.
    """
    rows = []
    for size, variant, wording in dict.fromkeys(key[:3] for key in answers):
        got = {a["id"]: answers[(size, variant, wording, a["id"])] for a in alerts
               if (size, variant, wording, a["id"]) in answers}
        name = f"{size} {variant} {wording}"
        for side in ("dev", "test", "both"):
            ids = [a["id"] for a in alerts
                   if a["id"] in got and side in ("both", sides[scene(a)])]
            dismissed = {i for i in ids if got[i]["verdict"] == "false"}
            verdicts = Counter(got[i]["verdict"] for i in ids)
            for config, gone in ((name, dismissed), (f"baseline for {name}", baseline)):
                row = row_of(config, side, ids, gone, labels)
                row.update(answered=len(ids),
                           unsure=verdicts["unsure"] if config == name else "",
                           unparsed=verdicts["unparsed"] if config == name else "")
                rows.append(row)
    write("partial.csv", rows)
    print("PARTIAL: only the answered alerts are counted. No choice, no verdict.")
    for row in rows:
        print(f"{show(row)}  answered {row['answered']}  unsure {row['unsure']}  "
              f"unparsed {row['unparsed']}")
    for size in SIZES:
        for variant in VARIANTS:
            for wording in WORDINGS:
                left = [a for a in alerts if (size, variant, wording, a["id"]) not in answers]
                if not left:
                    continue
                by = Counter(f"{sides[scene(a)]} {labels[a['id']]}" for a in left)
                print(f"missing {size} {variant} {wording}: {len(left)}/{len(alerts)} "
                      f"{dict(sorted(by.items()))}")


def main() -> None:
    """``python score.py`` for the results; ``--partial`` while answers are still missing."""
    alerts = read("alerts.csv")
    labels = {r["id"]: r["label"] for r in read("labels.csv")}
    if missing := [a["id"] for a in alerts if a["id"] not in labels]:
        raise SystemExit(f"{len(missing)} alerts have no label, e.g. {missing[:3]}")
    sides = split(alerts, labels)
    ids = {side: [a["id"] for a in alerts if sides[scene(a)] == side] for side in ("dev", "test")}
    by_id = {a["id"]: a for a in alerts}
    results, decisions = [], {a["id"]: {"id": a["id"], "scene": scene(a),
                                        "split": sides[scene(a)], "label": labels[a["id"]]}
                              for a in alerts}

    rules = {demo: best_rule([by_id[i] for i in ids["dev"] if by_id[i]["demo"] == demo], labels)
             for demo in sorted({a["demo"] for a in alerts})}
    baseline = {a["id"] for a in alerts if applies(rules[a["demo"]], a)}
    for side in ids:
        results.append(row_of("baseline", side, ids[side], baseline, labels))
    for key, entry in decisions.items():
        entry["baseline"] = "false" if key in baseline else "keep"

    answers = {}
    for size in SIZES:
        for r in read(f"answers_{size}.csv"):
            answers[(size, r["variant"], r["wording"], r["id"])] = r
    if "--partial" in sys.argv[1:]:
        partial(alerts, labels, sides, baseline, answers)
        return
    complete = [(s, v, w) for s in SIZES for v in VARIANTS for w in WORDINGS
                if all((s, v, w, a["id"]) in answers for a in alerts)]
    for size, variant, wording in complete:
        name = f"{size} {variant} {wording}"
        got = {a["id"]: answers[(size, variant, wording, a["id"])] for a in alerts}
        dismissed = {i for i, r in got.items() if r["verdict"] == "false"}
        probability = {i: float(r["p_false"]) for i, r in got.items()}
        tau = threshold([by_id[i] for i in ids["dev"]], probability, labels)
        above = {i for i, p in probability.items() if p > tau}
        for side in ids:
            row = row_of(name, side, ids[side], dismissed, labels)
            verdicts = Counter(got[i]["verdict"] for i in ids[side])
            row.update(unsure=verdicts["unsure"], unparsed=verdicts["unparsed"],
                       median_s=round(median(float(got[i]["seconds"]) for i in ids[side]), 2))
            if wording != "base":
                row["same_as_base"] = sum(
                    got[i]["verdict"] == answers[(size, variant, "base", i)]["verdict"]
                    for i in ids[side])
            results.append(row)
            extra = row_of(f"{name} p_false>{tau:.3f}", side, ids[side], above, labels)
            results.append(extra)
        for key, entry in decisions.items():
            entry[name.replace(" ", "_")] = got[key]["verdict"]

    eligible = [r for r in results if r["split"] == "dev" and r["within_limit"]
                and r["config"].split()[-1] == "base" and r["config"].split()[1] in SELECTABLE]
    keys = list(dict.fromkeys(k for r in results for k in r))
    write("results.csv", [{k: r.get(k, "") for k in keys} for r in results])
    write("decisions.csv", list(decisions.values()))
    write("split.csv", [
        {"scene": s, "split": side,
         **{kind: sum(scene(a) == s and labels[a["id"]] == kind for a in alerts)
            for kind in ("real", "false", "ambiguous")}}
        for s, side in sorted(sides.items(), key=lambda item: (item[1], item[0]))])

    for side in ids:
        t = tally(ids[side], set(), labels)
        print(f"{side}: {len(ids[side])} alerts, {t['real']} real, {t['false']} false, "
              f"{t['ambiguous']} ambiguous")
    print("baseline rules:", rules)
    for row in results:
        print(show(row))
    candidates = {(s, v, "base") for s in SIZES for v in SELECTABLE}
    if missing_runs := candidates - set(complete):
        print(f"{len(missing_runs)} of {len(candidates)} candidate configurations are incomplete: "
              "no verdict (see --partial)")
    elif eligible:
        order = {v: i for i, v in enumerate(SELECTABLE)}
        chosen = max(eligible, key=lambda r: (r["false_dismissed"], -r["real_dismissed"],
                                              r["config"].startswith("2b"),
                                              -order[r["config"].split()[1]]))["config"]
        test = next(r for r in results if r["config"] == chosen and r["split"] == "test")
        base = next(r for r in results if r["config"] == "baseline" and r["split"] == "test")
        passed = (2 * test["false_dismissed"] >= test["false"] and test["within_limit"]
                  and test["false_dismissed"] > base["false_dismissed"])
        print(f"chosen on dev: {chosen}\non test: {show(test)}\nbaseline:  {show(base)}")
        print("PASS" if passed else "FAIL")
    else:
        print("no configuration stays within the real-alert limit on dev: FAIL")


if __name__ == "__main__":
    main()
