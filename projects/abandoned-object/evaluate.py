"""Check a run against the CAVIAR hand labels, frame by frame.

The CAVIAR pages publish a ground-truth XML file per clip (people and the left object, with a
box on every frame). Download the one for the clip you ran, then:

    python projects/abandoned-object/evaluate.py --gt lb1gt.xml --offset 745
    python projects/abandoned-object/evaluate.py --gt lbpugt.xml --offset 245 \\
        --run outputs/abandoned-object-pickedup/pickedup_summary.json

``--offset`` is the frame of the original clip where the processed video starts (745 for the
bundled ``sample.mp4``, 245 for ``pickedup.mp4``; 0 for a whole original clip).

It reports, on the frames where the labelled object is in the picture: on how many the run
had it as an object; on how many the run and the labels agree on whether anybody is within
the radius; and the unattended / abandoned times the run's own rules give when they are fed
the hand-labelled positions instead of the detector's.
"""

from __future__ import annotations

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from logic import ATTENDED, Attendance, Rules, attendance_step

HERE = Path(__file__).resolve().parent
OBJECT_ROLE = "leaving object"


def parse_caviar(path: str | Path) -> dict[int, list[tuple[str, tuple[float, float, float, float],
                                                          str]]]:
    """``frame -> [(object id, (x0, y0, x1, y1), role), ...]`` from a CAVIAR ground-truth XML."""
    frames: dict[int, list] = {}
    for frame in ET.parse(path).getroot().iter("frame"):
        number = int(frame.get("number"))
        objects = []
        for item in frame.iter("object"):
            box = item.find("box")
            xc, yc = float(box.get("xc")), float(box.get("yc"))
            w, h = float(box.get("w")), float(box.get("h"))
            role = item.findtext(".//hypothesis/role") or ""
            objects.append((item.get("id"), (xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2),
                            role.strip()))
        frames[number] = objects
    return frames


def centre(box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def distance(a, b) -> float:
    (ax, ay), (bx, by) = centre(a), centre(b)
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def replay(near: list[tuple[int, bool]], fps: float, settings: dict) -> dict[str, list[int]]:
    """Run the attendance rules of ``logic.py`` on a list of ``(frame, someone near)``."""
    rules = Rules(radius=0, owner_frames=0,
                  unattended_frames=round(settings["unattended_seconds"] * fps),
                  abandoned_frames=round(settings["abandoned_seconds"] * fps),
                  attend_frames=max(1, round(settings.get("attend_seconds", 0.4) * fps)))
    item, changes, previous = Attendance(state=ATTENDED), {}, None
    for frame, is_near in near:
        step = 1 if previous is None else frame - previous
        previous = frame
        change = attendance_step(item, is_near, frame, step, rules)
        if change:
            changes.setdefault(change, []).append(frame)
    return changes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gt", required=True, type=Path, help="CAVIAR ground-truth XML")
    parser.add_argument("--offset", type=int, default=745,
                        help="frame of the original clip where the run's video starts")
    parser.add_argument("--run", type=Path,
                        default=HERE.parent.parent / "outputs/abandoned-object/sample_summary.json",
                        help="the run's _summary.json (its _timeline.csv must sit next to it)")
    args = parser.parse_args()

    summary = json.loads(args.run.read_text(encoding="utf-8"))
    fps = summary["video"]["fps"]
    settings = summary["settings"]
    radius = settings["radius_px"]
    frames = summary["frames_processed"]
    timeline_path = args.run.with_name(args.run.name.replace("_summary.json", "_timeline.csv"))
    with timeline_path.open(encoding="utf-8", newline="") as handle:
        timeline = {int(row["frame"]): row for row in csv.DictReader(handle)}

    labels = {n - args.offset: objects for n, objects in parse_caviar(args.gt).items()
              if 0 <= n - args.offset < frames}
    bag = {n: box for n, objects in labels.items() for _, box, role in objects
           if role == OBJECT_ROLE}
    if not bag:
        raise SystemExit("no labelled left object in the processed frames - check --offset")
    first, last = min(bag), max(bag)
    gt_box = bag[last]
    print(f"labelled object: frames {first}-{last} ({first / fps:.2f}-{(last + 1) / fps:.2f} s) "
          f"of the run, box {[round(v) for v in gt_box]}")

    found = [obj for obj in summary["objects"]
             if distance(obj["box"], gt_box) <= max(gt_box[2] - gt_box[0], gt_box[3] - gt_box[1],
                                                    10)]
    others = [obj for obj in summary["objects"] if obj not in found]
    if not found:
        print("the run reported no object at the labelled place")
    run_frames: set[int] = set()
    for obj in found:
        start = round(obj["found_s"] * fps)
        end = round(obj["removed_s"] * fps) if obj["removed_s"] != "" else frames
        run_frames |= set(range(start, end))
        print(f"run object {obj['object']}: found {obj['found_s']} s "
              f"({(start - first) / fps:+.2f} s after the label starts), removed "
              f"{obj['removed_s'] or 'never'} s"
              + (f" ({(end - last - 1) / fps:+.2f} s after the label ends)"
                 if obj["removed_s"] != "" else ""))
    label_frames = set(range(first, last + 1))
    both = len(label_frames & run_frames)
    print(f"frames with the labelled object: {len(label_frames)}; the run has it as an object "
          f"on {both} ({both / len(label_frames):.0%}); object frames outside the label: "
          f"{len(run_frames - label_frames)}")
    print(f"other reported objects: {len(others)}"
          + "".join(f"\n  object {o['object']} at {o['box']} from {o['found_s']} s"
                    for o in others))

    # Who is near: the labels against the run, on the frames where both have the object.
    near_label: list[tuple[int, bool]] = []
    agree = compared = 0
    for n in range(first, last + 1):
        people = [box for oid, box, role in labels.get(n, []) if role != OBJECT_ROLE]
        nearest = min((distance(box, bag[n]) for box in people), default=float("inf"))
        is_near = nearest <= radius
        near_label.append((n, is_near))
        if n in run_frames and n in timeline:
            value = timeline[n]["nearest_person_px"]
            run_near = value != "" and float(value) <= radius
            compared += 1
            agree += run_near == is_near
    if compared:
        print(f"someone within {radius:g} px: run and labels agree on {agree} of {compared} "
              f"frames ({agree / compared:.0%})")

    print("the run's rules on the labelled positions (from the first labelled frame):")
    changes = replay(near_label, fps, settings)
    for kind in ("unattended", "attended", "abandoned", "person_near"):
        for frame in changes.get(kind, []):
            print(f"  {kind:<11} {frame / fps:6.2f} s")
    if not changes:
        print("  no change: somebody stays within the radius")
    print("the run itself:")
    for event in summary["events"]:
        if any(event["object"] == obj["object"] for obj in found):
            print(f"  {event['event']:<11} {event['time_s']:6.2f} s")


if __name__ == "__main__":
    main()
