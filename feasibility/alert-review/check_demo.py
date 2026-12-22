"""Score the finished demo's own review code (projects/alert-review) on labelled alerts.

``python check_demo.py ALERTS LABELS CLIPS OUT``: CLIPS is a CSV with columns demo, clip, path.
Every alert is shown to the code exactly as in a run: the frame of the alert, two seconds later
for a fall, the person alone when others are in the box. Run with the repository's .venv.
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(HERE), str(ROOT)]

from collect import frames_of, read_csv  # noqa: E402

from core.config import load_config  # noqa: E402
from core.models import build_segmenter  # noqa: E402
from core.projects import load_project_module  # noqa: E402

FIELDS = ("id", "kind", "label", "note", "decision", "seen", "reviewed", "answers")


def last_frame(path: Path) -> np.ndarray:
    capture, last = cv2.VideoCapture(str(path)), None
    while (got := capture.read())[0]:
        last = got[1]
    capture.release()
    return last


def main() -> None:
    alerts, labels, clips, out = (Path(a) for a in sys.argv[1:5])
    demo = load_project_module("alert-review", "pipeline")
    logic = load_project_module("alert-review", "logic")
    config = load_config(ROOT / "projects/alert-review/config.yaml", demo.AlertReviewConfig)
    review = demo.Reviewer(demo.QwenLooker(config.review.device), build_segmenter(config.model),
                           config.review)
    wanted = [a for a in read_csv(alerts) if a["kind"] in logic.KINDS]
    label = {r["id"]: r for r in read_csv(labels)}
    paths = {(r["demo"], r["clip"]): Path(r["path"]) for r in read_csv(clips)}
    rows, started = [], perf_counter()
    for key in sorted({(a["demo"], a["clip"]) for a in wanted}):
        mine = [a for a in wanted if (a["demo"], a["clip"]) == key]
        later = {a["id"]: int(a["frame"]) + round(config.review.later_s * float(a["fps"]))
                 for a in mine if a["kind"] == logic.FALL}
        frames = frames_of(paths[key], {int(a["frame"]) for a in mine} | set(later.values()))
        for alert in mine:
            box = tuple(float(alert[k]) for k in ("x0", "y0", "x1", "y1"))
            fall = alert["kind"] == logic.FALL
            case = logic.Case(1, alert["kind"], int(alert["frame"]), box)
            try:
                case.add(review.first(alert["kind"], frames[case.frame], box), final=not fall,
                         limits=config.review.limits())
                if case.verdict is None:  # the clip may end before the later look
                    picture = frames.get(later[alert["id"]])
                    if picture is None:  # as the demo does: the last frame of the clip
                        picture = last_frame(paths[key])
                    case.add(review.look(alert["kind"], demo.LATER, picture, box), final=True,
                             limits=config.review.limits())
            except demo.TwoPeople:
                case.give_up("two people in the box")
            rows.append(dict(zip(FIELDS, (
                alert["id"], alert["kind"], label[alert["id"]]["label"],
                label[alert["id"]]["note"], case.verdict.decision, case.verdict.reason,
                case.verdict.reviewed,
                " | ".join(f"{a.view} {a.order}: {a.option.short} {a.cleared:.3f}"
                           for a in case.answers)), strict=True)))
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} alerts, {review.questions} questions, {perf_counter() - started:.0f} s")
    for kind in (*logic.KINDS, None):
        part = [r for r in rows if kind in (None, r["kind"])]
        count = Counter((r["label"], r["decision"]) for r in part)
        print(f"{kind or 'all':<9}", "  ".join(
            f"{name}: {count[name, logic.SET_ASIDE]}/"
            f"{count[name, logic.SET_ASIDE] + count[name, logic.KEPT]} set aside"
            for name in ("false", "real", "ambiguous")))


if __name__ == "__main__":
    main()
