"""Score the bundled MP4 or six additional SmartDoc documents on each of five desks."""

import argparse
import csv
import hashlib
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from logic import decide, observe, rectify

from core.paths import ASSETS_DIR
from core.review import matches_sample, save_image
from core.runner import write_table
from core.video import read_frame, read_frames

ASSETS = ASSETS_DIR / "document-capture"
ORDER = ("tl", "tr", "br", "bl")
DOCS = ("datasheet", "letter", "magazine", "paper", "patent", "tax")


def sample():
    video = ASSETS / "sample.mp4"
    digest = "39cdc7da45aa08c04448b00cb70051bcf52062a696db847c9fdcc842005ea9bb"
    if not matches_sample(video, digest):
        raise ValueError("corners.csv only matches the bundled MP4")
    with (ASSETS / "corners.csv").open(encoding="utf8") as f:
        truth = {
            int(row["frame"]): np.float32([[row[name + "_x"], row[name + "_y"]] for name in ORDER])
            for row in csv.DictReader(f)
        }
    return "sample", video, truth


def held_out(archive: Path, folder: Path, document_id: str):
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, lambda: hashlib.md5(usedforsecurity=False))
    if digest.hexdigest() != "4b4c2e94fb1b8d9180d7ad07c4acffa5":
        raise ValueError("Expected the original SmartDoc 2015 testDataset.tar.gz")
    names = [f"background0{bg}/{doc}{document_id}" for bg in range(1, 6) for doc in DOCS]
    wanted = {name + ext for name in names for ext in (".avi", ".gt.xml")}
    with tarfile.open(archive, "r|gz") as source:
        for item in source:
            if not item.isfile():
                continue
            directory, leaf = Path(item.name).parts[-2:]
            path = directory.removesuffix("_gt") + "/" + leaf
            if path in wanted:
                target = folder / path
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_bytes(source.extractfile(item).read())
    for name in names:
        tree = ET.parse(folder / (name + ".gt.xml"))
        truth = {}
        for frame in tree.findall(".//frame"):
            points = {pt.get("name"): [pt.get("x"), pt.get("y")] for pt in frame}
            truth[int(frame.get("index")) - 1] = np.float32([points[k] for k in ORDER])
        yield name, folder / (name + ".avi"), truth


def metrics(quad, gt):
    if quad is None:
        return {
            "iou": None,
            "coverage": None,
            "mean_px": None,
            "max_px": None,
            "meets_geometry": False,
        }
    inter = cv2.intersectConvexConvex(quad, gt)[0]
    area = cv2.contourArea(gt)
    iou = inter / (cv2.contourArea(quad) + area - inter)
    coverage = inter / area
    errors = np.linalg.norm(quad - gt, axis=1)
    return {
        "iou": round(iou, 5),
        "coverage": round(coverage, 5),
        "mean_px": round(float(errors.mean()), 2),
        "max_px": round(float(errors.max()), 2),
        "meets_geometry": bool(iou >= 0.95 and coverage >= 0.98 and errors.max() <= 20),
    }


def check(name, video, truth, folder):
    observations = [observe(frame) for frame in read_frames(video)]
    if not observations or sorted(truth) != list(range(len(observations))):
        raise ValueError(f"Label mismatch for {name}")
    scored = [metrics(obs.quad, truth[i]) for i, obs in enumerate(observations)]
    results = []
    for baseline in (True, False):
        result = decide(observations, baseline=baseline)
        destination = folder / "baseline" if baseline else folder
        results.append(report(name, video, truth, destination, observations, scored, result))
    return results


def report(name, video, truth, folder, observations, scored, result):
    chosen = result.chosen
    # Diagnostic examples for declined videos must never be counted as selected pages.
    index = chosen if chosen is not None else len(observations) // 2
    frame = read_frame(video, index)
    outline = observations[index].quad
    evidence = np.full((594, 1492, 3), 23, np.uint8)
    if chosen is not None:
        evidence[:, 1072:] = rectify(frame, outline)
    for q, color, t in [(truth[index], (80, 235, 70), 13), (outline, (40, 130, 255), 5)]:
        if q is not None:
            cv2.polylines(frame, [np.rint(q).astype(np.int32)], True, color, t, cv2.LINE_AA)
    evidence[:, :1056] = cv2.resize(frame, (1056, 594), interpolation=cv2.INTER_AREA)
    cv2.rectangle(evidence, (0, 0), (1055, 45), (16, 25, 32), -1)
    tag = f"{name}   #{index}   {result.status}     green = label   orange = prediction"
    cv2.putText(evidence, tag, (14, 31), 0, 0.7, (245, 245, 245), 1, cv2.LINE_AA)
    save_image(folder / (name.replace("/", "_") + ".jpg"), evidence)
    return {
        "clip": name,
        "frames": len(observations),
        "located": sum(o.quad is not None for o in observations),
        "good_frames": sum(row["meets_geometry"] for row in scored),
        "decision": result.status,
        "frame": chosen,
        **(scored[chosen] if chosen is not None else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="SmartDoc testDataset.tar.gz, optional")
    parser.add_argument(
        "--document-id",
        choices=("002", "003", "005"),
        default="003",
        help="002 development, 003 prior evaluation or 005 fresh evaluation",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/document-capture/evaluation")
    )
    args = parser.parse_args()
    cv2.setNumThreads(2)
    out = args.output_dir
    previous, row = check(*sample(), out)
    print(row, flush=True)
    write_table(out / "sample.csv", [row])
    write_table(out / "baseline" / "sample.csv", [previous])
    if args.archive:
        before, rows = [], []
        for case in held_out(args.archive, out / "source", args.document_id):
            previous, row = check(*case, out)
            print(row, flush=True)
            before.append(previous)
            rows.append(row)
        name = (
            "development.csv" if args.document_id == "002" else f"held_out_{args.document_id}.csv"
        )
        write_table(out / "baseline" / name, before)
        write_table(out / name, rows)


if __name__ == "__main__":
    main()
