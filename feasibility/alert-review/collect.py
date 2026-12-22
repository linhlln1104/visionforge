"""Turn the runs' events into one table of alerts with the detector's own numbers.

An alert is one claim a guard would have to check. Duplicates (the same claim from two settings,
or repeated on one person or object) are dropped. Writes ``alerts.csv``, or ``alerts_fresh.csv``
with ``--fresh``; labels are added by hand in ``labels.csv`` / ``labels_fresh.csv`` afterwards.
"""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from generate import CACHE, RUNS, SETTINGS, settings, sources

HERE = Path(__file__).resolve().parent
CLAIMS = {
    "hard_hat": "The person in the marked box is not wearing a hard hat (safety helmet).",
    "vest": "The person in the marked box is not wearing a high-visibility safety vest.",
    "helmet": "At least one person riding the marked motorbike is not wearing a helmet.",
    "fall": "The person in the marked box has fallen and is on the floor or ground.",
    "object": "An object (such as a bag, box or suitcase) has been left unattended in the marked "
              "box, with nobody next to it.",
}
FALL_TYPES = ("fall", "found_down", "down_too_long")
PER_CLIP = 8
AIKIDO_CAP = 20
FIELDS = ("id", "demo", "clip", "setting", "kind", "frame", "fps", "x0", "y0", "x1", "y1",
          "conf", "duration_s", "box_h", "share", "snapshot")


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def events(folder: Path) -> list[dict]:
    path = next(folder.glob("*_events.jsonl"), None)
    if path is None:
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def alert(demo: str, clip: str, setting: str, kind: str, event: dict, frame: int,
          **numbers: float) -> dict:
    fps = event["frame"] / event["video_s"] if event["video_s"] else 25.0
    box = [round(v, 1) for v in event["box"]]
    snapshot = (event["evidence"] or {}).get("snapshot", "")
    return {"demo": demo, "clip": clip, "setting": setting, "kind": kind, "frame": frame,
            "fps": round(fps, 3), "x0": box[0], "y0": box[1], "x1": box[2], "y1": box[3],
            "snapshot": snapshot,
            "key": (kind, clip), **numbers}


def ppe(clip: str, setting: str, folder: Path) -> list[dict]:
    """One alert per missing item of a violation; numbers from the readings before it."""
    path = next(folder.glob("*_readings.csv"), None)  # missing when nobody was seen
    readings = read_csv(path) if path else []
    table = read_csv(next(folder.glob("*_violations.csv")))
    found = []
    for event in events(folder):
        if event["type"] != "ppe_violation":
            continue
        number = int(event["episode"].split("-")[1])
        person, until = event["track_id"], event["video_s"]
        row = next(r for r in table if int(r["violation"]) == number)
        mine = [r for r in readings
                if int(r["person"]) == person and until - 1.5 <= float(r["t_s"]) <= until]
        for item in event["values"]["missing"]:
            if item == "vest":
                share = sum(r["vest_reading"] == "no" for r in mine) / len(mine)
                conf = 1.0 - float(np.median([float(r["hivis_share"]) for r in mine]))
            else:
                share = sum(r["hat_reading"] == "no" for r in mine) / len(mine)
                conf = float(np.median([float(r["head_confidence"] or 0) for r in mine]))
            entry = alert("ppe-compliance", clip, setting, item, event, event["frame"],
                          conf=round(conf, 3), share=round(share, 3),
                          duration_s=float(row["duration_s"]))
            entry["key"] = (item, clip, person)
            found.append(entry)
    return found


def helmet(clip: str, setting: str, folder: Path) -> list[dict]:
    """One alert per bike, at the frame the demo's snapshot was taken from."""
    found = []
    for event in events(folder):
        values = event["values"]
        frame = round(values["seen_s"] * event["frame"] / event["video_s"])
        votes = max(values["no_votes"]) / values["readings"]
        entry = alert("helmet-check", clip, setting, "helmet", event, frame,
                      share=round(votes, 3),
                      duration_s=round(values["judged_s"] - values["first_s"], 2))
        entry["key"] = ("helmet", clip, event["track_id"])
        found.append(entry)
    return found


def fall(clip: str, setting: str, folder: Path) -> list[dict]:
    """One alert per time on the ground: its first warning or alarm."""
    table = read_csv(next(folder.glob("*_events.csv")))
    found, seen = [], set()
    for event in events(folder):
        if event["type"] not in FALL_TYPES or event["episode"] in seen:
            continue
        seen.add(event["episode"])
        row = next(r for r in table if r["event"] == event["episode"].split("-")[1])
        entry = alert("fall-detection", clip, setting, "fall", event, event["frame"],
                      duration_s=float(row["time_down_s"] or 0),
                      share=float(row["drop"] or 0))
        entry["key"] = ("fall", clip, event["episode"])
        found.append(entry)
    return found


def left_object(clip: str, setting: str, folder: Path) -> list[dict]:
    """One alert per object: the first time it is reported unattended."""
    all_events = events(folder)
    found, seen = [], set()
    for event in all_events:
        if event["type"] not in ("unattended", "abandoned") or event["episode"] in seen:
            continue
        seen.add(event["episode"])
        end = max(e["video_s"] for e in all_events if e["episode"] == event["episode"])
        entry = alert("abandoned-object", clip, setting, "object", event, event["frame"],
                      duration_s=round(end - event["video_s"], 2))
        entry["key"] = ("object", clip, event["episode"])
        found.append(entry)
    return found


READERS = {"ppe-compliance": ppe, "helmet-check": helmet, "fall-detection": fall,
           "abandoned-object": left_object}


def iou(a: dict, b: dict) -> float:
    w = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
    h = min(a["y1"], b["y1"]) - max(a["y0"], b["y0"])
    inter = max(0.0, w) * max(0.0, h)
    areas = sum((d["x1"] - d["x0"]) * (d["y1"] - d["y0"]) for d in (a, b))
    return inter / (areas - inter) if inter else 0.0


def dedupe(found: list[dict]) -> list[dict]:
    """Keep the first alert per key, and count the same claim at the same place once: a left
    object for the whole clip, a fall within 15 s (the CAVIAR camera is fixed; on the hand-held
    aikido video only within 2 s)."""
    window_s = {"object": float("inf"), "fall": 15.0}
    kept: dict[tuple, dict] = {}
    for entry in found:
        kind = entry["kind"]
        if kind in window_s:
            limit = (2.0 if entry["clip"] == "aikido" else window_s[kind]) * entry["fps"]
            if any(other["clip"] == entry["clip"] and iou(other, entry) > 0.3
                   and abs(other["frame"] - entry["frame"]) <= limit for other in kept.values()):
                continue
        kept.setdefault(entry["key"], entry)
    return list(kept.values())


def cap(found: list[dict]) -> list[dict]:
    """At most a fixed number of alerts per clip (seeded draw), so no clip dominates."""
    out = []
    for clip in sorted({e["clip"] for e in found}):
        mine = [e for e in found if e["clip"] == clip]
        limit = AIKIDO_CAP if clip == "aikido" else PER_CLIP
        if len(mine) > limit:
            mine = sorted(random.Random(0).sample(mine, limit), key=lambda e: e["frame"])
        out += mine
    return out


def frames_of(path: Path, wanted: set[int]) -> dict[int, np.ndarray]:
    """The requested frames, read in order (seeking is not exact on the MPEG files)."""
    capture = cv2.VideoCapture(str(path))
    found, index = {}, 0
    while index <= max(wanted):
        if not capture.grab():
            break
        if index in wanted:
            found[index] = capture.retrieve()[1]
        index += 1
    capture.release()
    return found


def add_detector_numbers(alerts: list[dict], fresh: bool) -> None:
    """Person or motorbike confidence at the alert's box (yolo26n-seg), and the box height."""
    from ultralytics import YOLO

    model = YOLO(str(HERE.parent.parent / "weights" / "yolo26n-seg.pt"))
    for demo in SETTINGS:
        for clip, source in sources(demo, fresh).items():
            mine = [a for a in alerts if a["demo"] == demo and a["clip"] == clip]
            if not mine:
                continue
            pictures = frames_of(source, {a["frame"] for a in mine})
            for entry in mine:
                image = pictures[entry["frame"]]
                entry["box_h"] = round((entry["y1"] - entry["y0"]) / image.shape[0], 3)
                if entry["kind"] not in ("fall", "helmet", "object"):
                    continue
                wanted = 3 if entry["kind"] == "helmet" else 0
                result = model.predict(image, imgsz=960, conf=0.01, classes=[wanted],
                                       verbose=False, device="cpu")[0]
                scores = [float(c) for b, c in zip(result.boxes.xyxy.tolist(),
                                                   result.boxes.conf.tolist(), strict=True)
                          if iou(entry, dict(zip(("x0", "y0", "x1", "y1"), b, strict=True))) > 0.3]
                entry["conf"] = round(max(scores, default=0.0), 3)


def main() -> None:
    fresh = "--fresh" in sys.argv[1:]
    alerts = []
    for demo, read in READERS.items():
        found = []
        for clip in sources(demo, fresh):
            for setting in settings(demo, fresh):
                folder = RUNS[fresh] / demo / f"{clip}__{setting}"
                if (folder / "done.txt").exists():
                    new = read(clip, setting, folder)
                    for entry in new:
                        entry["snapshot"] = (folder / entry["snapshot"]).relative_to(
                            CACHE).as_posix() if entry["snapshot"] else ""
                    found += new
                else:
                    print(f"missing run: {demo} {clip} {setting}")
        alerts += cap(dedupe(found))
    add_detector_numbers(alerts, fresh)
    short = {"ppe-compliance": "ppe", "helmet-check": "helmet", "fall-detection": "fall",
             "abandoned-object": "object"}
    counts: dict[tuple, int] = {}
    for entry in alerts:
        stem = f"{short[entry['demo']]}-{entry['clip']}-{entry['frame']:05d}"
        counts[stem] = counts.get(stem, 0) + 1
        entry["id"] = f"{stem}-{counts[stem]}"
    name = "alerts_fresh.csv" if fresh else "alerts.csv"
    with (HERE / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(alerts)
    for demo in READERS:
        mine = [a for a in alerts if a["demo"] == demo]
        print(demo, len(mine), "alerts from", len({a["clip"] for a in mine}), "clips")


if __name__ == "__main__":
    main()
