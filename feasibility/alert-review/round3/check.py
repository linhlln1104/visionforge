"""Check the finished files and print the numbers of the README: counts, agreement, publisher.

The publisher's fall / no-fall label is only used here, after ``labels.csv`` was finished.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter

import clips
from clips import HERE


def read(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def published() -> dict[str, str]:
    """Clip name -> what its publisher calls it (same shuffle as clips.cauca)."""
    rows = sorted(json.loads((HERE / "caucafall.json").read_text(encoding="utf-8")),
                  key=lambda r: (r["subject"], r["activity"]))
    random.Random(3).shuffle(rows)
    return ({f"ca{n:03d}": row["activity"] for n, row in enumerate(rows, 1)}
            | {name: o.url.rsplit("/", 1)[1] for name, o in clips.ur_fall().items()}
            | clips.gmdcsa_names())


def main() -> None:
    alerts, labels = read("alerts.csv"), {row["id"]: row for row in read("labels.csv")}
    if len(labels) != len(alerts) or {a["id"] for a in alerts} != set(labels):
        raise SystemExit("labels.csv and alerts.csv do not name the same alerts")
    kind = {a["id"]: a["kind"] for a in alerts}
    print("alerts:", len(alerts), "clips:", len({a["clip"] for a in alerts}))
    for (k, label), n in sorted(Counter((kind[i], r["label"]) for i, r in labels.items()).items()):
        of_clips = {a["clip"] for a in alerts
                    if a["kind"] == k and labels[a["id"]]["label"] == label}
        print(f"  {k:9} {label:10} {n:4} from {len(of_clips)} clips")
    for word in ("neighbour", "opposite", "bed", "sofa", "two people"):
        found = Counter((kind[i], r["label"]) for i, r in labels.items() if word in r["note"])
        print(f"  note {word!r}: {sum(found.values())}", dict(sorted(found.items())))

    again = read("relabel.csv")
    for row in again:
        if labels[row["id"]]["label"] != row["first"]:
            raise SystemExit(f"{row['id']}: labels.csv changed after the second pass")
    for k in ("fall", "hard_hat", "vest"):
        rows = [row for row in again if kind[row["id"]] == k]
        print(f"second pass {k}: {sum(r['first'] == r['second'] for r in rows)}/{len(rows)} equal")
    print("  differ:", [tuple(r.values()) for r in again if r["first"] != r["second"]])

    names, table = published(), Counter()
    for a in alerts:
        if a["kind"] == "fall" and a["clip"] in names:
            name = names[a["clip"]]
            fall = "fall" in name.lower()
            label = labels[a["id"]]
            table[a["clip"][:2], "fall" if fall else "no fall", label["label"]] += 1
            if fall != (label["label"] == "real"):
                print("  publisher:", a["id"], repr(name), "| here:", label["label"], label["note"])
    print("publisher against labels:", dict(sorted(table.items())))


if __name__ == "__main__":
    main()
