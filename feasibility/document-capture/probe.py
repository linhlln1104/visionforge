"""Small, label-blind A4 capture experiment on SmartDoc 2015 Challenge 1."""

import argparse
import csv
import hashlib
import tarfile
import time
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
FILES = {
    "sampleDataset.tar.gz": "1ee5b7c290d707bd51c59f0b1c1a36f5",
    "testDataset.tar.gz": "4b4c2e94fb1b8d9180d7ad07c4acffa5",
}
DEV = ["background00/datasheet001"]
SAMPLE = ["background00/letter001", "background00/magazine001"]
TEST = [
    f"background0{bg}/{doc}004"
    for bg in range(1, 6)
    for doc in ["datasheet", "letter", "magazine", "paper", "patent", "tax"]
]
SIZE = (420, 594)
ORDER = ("tl", "tr", "br", "bl")


def fetch(archive, names):
    """Fetch only a published archive, verify it, read only whitelisted media/labels."""
    CACHE.mkdir(exist_ok=True)
    path = CACHE / archive
    if not path.exists():
        url = "https://zenodo.org/records/1230218/files/" + archive
        print(f"Fetching {url}...", flush=True)
        part = path.with_suffix(".partial")
        with urllib.request.urlopen(url, timeout=90) as response, part.open("wb") as out:
            while block := response.read(1024 * 1024):
                out.write(block)
        part.replace(path)
    with path.open("rb") as f:
        if (
            hashlib.file_digest(f, lambda: hashlib.md5(usedforsecurity=False)).hexdigest()
            != FILES[archive]
        ):
            raise ValueError(f"Unexpected SmartDoc checksum for {path}")
    wanted = {name + ext for name in names for ext in (".gt.xml", ".avi")}
    with tarfile.open(path, "r|gz") as bundle:
        for entry in bundle:
            if not entry.isfile():
                continue
            folder, leaf = Path(entry.name).parts[-2:]
            key = folder.removesuffix("_gt") + "/" + leaf
            if key in wanted:
                target = CACHE / key
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(bundle.extractfile(entry).read())
                wanted.remove(key)
    if wanted:
        raise ValueError(f"Missing files {wanted}")


def labels(clip):
    tree = ET.parse(CACHE / (clip + ".gt.xml"))
    result = {}
    for row in tree.findall(".//frame"):
        points = {pt.get("name"): [float(pt.get("x")), float(pt.get("y"))] for pt in row}
        result[int(row.get("index"))] = (
            None if row.get("rejected") == "true" else np.float32([points[name] for name in ORDER])
        )
    return result


def rectify(bgr, quad):
    w, h = SIZE
    destination = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    matrix = cv2.getPerspectiveTransform(quad, destination)
    return cv2.warpPerspective(bgr, matrix, SIZE)


def order_corners(quad):
    # Upright sheets: preserve the two upper and two lower corners separately.
    y_sorted = quad[np.argsort(quad[:, 1])]
    tl, tr = sorted(y_sorted[:2], key=lambda p: p[0])
    bl, br = sorted(y_sorted[2:], key=lambda p: p[0])
    return np.float32([tl, tr, br, bl])


def find_page(frame):
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (5, 5), 1.25)
    edges = cv2.Canny(smooth, 20, 55)
    kernel = np.ones((5, 5), np.uint8)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    h, w = gray.shape

    def contours(image):
        found, _ = cv2.findContours(image, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for poly in found:
            area = cv2.contourArea(poly) / (h * w)
            if not 0.065 < area < 0.70:
                continue
            approx = cv2.approxPolyDP(poly, 0.025 * cv2.arcLength(poly, True), True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            quad = order_corners(approx[:, 0, :])
            if np.min(quad) < 4 or np.max(quad[:, 0]) >= w - 4 or np.max(quad[:, 1]) >= h - 4:
                continue
            sides = np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1)
            ratio = (sides[1] + sides[3]) / (sides[0] + sides[2])
            if not 0.44 < ratio < 1.15 or sides.min() / sides.max() < 0.36:
                continue
            fit = cv2.contourArea(quad) / (area * h * w)
            if not 0.86 < fit < 1.16:
                continue
            # Look for paper brighter than the surrounding band.
            mask = cv2.fillConvexPoly(np.zeros_like(gray), quad.astype(np.int32), 255)
            ring = np.ones((15, 15), np.uint8)
            inside = mask - cv2.erode(mask, ring)
            outside = cv2.dilate(mask, ring) - mask
            contrast = cv2.mean(gray, inside)[0] - cv2.mean(gray, outside)[0]
            if contrast > 10:
                yield area * (1 - abs(ratio - 0.71)), quad

    candidates = list(contours(edges))
    if not candidates:
        _, binary = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        candidates = list(contours(cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)))
    if not candidates:
        return None
    _, quad = max(candidates, key=lambda x: x[0])
    corners = quad * 2 + 0.5
    refined = cv2.cornerSubPix(
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), corners.copy(), (11, 11), (-1, -1), (3, 20, 0.01)
    )
    if np.linalg.norm(refined - corners, axis=1).max() <= 12:
        return refined
    return corners


@dataclass
class Observation:
    index: int
    quad: np.ndarray | None
    sharpness: float = 0
    score: float = 0


def observe(frame, index):
    quad = find_page(frame)
    if quad is None:
        return Observation(index, None)
    page = cv2.cvtColor(rectify(frame, quad), cv2.COLOR_BGR2GRAY)[15:-15, 15:-15]
    # Reblur ratio compensates for varying printed area and exposure.
    detail = cv2.Laplacian(page, cv2.CV_32F).var().item()
    softened = cv2.GaussianBlur(page, (3, 3), 1)
    sharpness = detail / max(1, cv2.Laplacian(softened, cv2.CV_32F).var().item())
    clipped = (page >= 252).mean()
    if detail < 90 or (clipped > 0.03 and page.mean() < 226):
        return Observation(index, quad)
    area = cv2.contourArea(quad) / (frame.shape[0] * frame.shape[1])
    return Observation(index, quad, sharpness, sharpness * area**0.5)


def choose(obs):
    stable = []
    for prev, item, nxt in zip(obs, obs[1:], obs[2:], strict=False):
        if prev.quad is None or item.quad is None or nxt.quad is None:
            continue
        jump = max(np.linalg.norm(other.quad - item.quad, axis=1).max() for other in [prev, nxt])
        if jump < 55 and item.sharpness >= 3.9:
            stable.append(item)
    return max(stable, key=lambda item: item.score, default=None)


def detect(clip):
    cap = cv2.VideoCapture(str(CACHE / (clip + ".avi")))
    if not cap.isOpened():
        raise OSError(clip)
    obs = []
    start = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            obs.append(observe(frame, len(obs) + 1))
        best = choose(obs)
    finally:
        cap.release()
    return obs, best, time.perf_counter() - start


def compare(quad, gt):
    if gt is None or quad is None:
        return {"iou": 0.0, "coverage": 0.0, "mean_px": None, "max_px": None, "ok": False}
    inter = cv2.intersectConvexConvex(quad, gt)[0]
    truth = cv2.contourArea(gt)
    iou = inter / (truth + cv2.contourArea(quad) - inter)
    coverage = inter / truth
    err = np.linalg.norm(quad - gt, axis=1)
    return {
        "iou": round(iou, 5),
        "coverage": round(coverage, 5),
        "mean_px": round(float(err.mean()), 2),
        "max_px": round(float(err.max()), 2),
        "ok": bool(iou >= 0.95 and coverage >= 0.98 and err.max() <= 20),
    }


def render_case(clip, obs, gt, tag):
    # Illustration only. Ground truth never enters observe() or choose().
    cap = cv2.VideoCapture(str(CACHE / (clip + ".avi")))
    cap.set(cv2.CAP_PROP_POS_FRAMES, obs.index - 1)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise OSError(clip)
    preview = np.zeros((594, 1492, 3), np.uint8)
    if obs.quad is not None:
        preview[:, 1072:] = rectify(frame, obs.quad)
    for quad, color, t in ((gt, (70, 235, 72), 13), (obs.quad, (35, 117, 255), 5)):
        if quad is not None:
            cv2.polylines(frame, [np.rint(quad).astype(np.int32)], True, color, t, cv2.LINE_AA)
    preview[:594, :1056] = cv2.resize(frame, (1056, 594), interpolation=cv2.INTER_AREA)
    cv2.rectangle(preview, (0, 0), (1055, 40), (16, 25, 32), -1)
    cv2.putText(
        preview,
        f"{clip}   #{obs.index}   {tag}",
        (12, 29),
        0,
        0.77,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(preview, "GT", (813, 29), 0, 0.77, (70, 235, 72), 2, cv2.LINE_AA)
    cv2.putText(preview, "Prediction", (884, 29), 0, 0.77, (35, 117, 255), 2, cv2.LINE_AA)
    return preview


def evaluate(clip, subset):
    observations, best, elapsed = detect(clip)
    gt = labels(clip)
    if [item.index for item in observations] != sorted(gt):
        raise ValueError(f"{clip} has mismatched labels and frames")
    records = []
    for item in observations:
        truth = gt[item.index]
        records.append(
            {
                "clip": clip,
                "frame": item.index,
                "visible": truth is not None,
                "detected": item.quad is not None,
                "chosen": item is best,
                "sharpness": round(item.sharpness, 4),
                **compare(item.quad, truth),
            }
        )
    matched = [r for r in records if r["detected"] and r["visible"]]
    selected = next((r for r in records if r["chosen"]), {})
    row = {
        "split": subset,
        "clip": clip,
        "frames": len(records),
        "visible": sum(r["visible"] for r in records),
        "detected": sum(r["detected"] for r in records),
        "ok_frames": sum(r["ok"] for r in records),
        "mean_iou": round(np.mean([r["iou"] for r in matched]).item(), 5) if matched else None,
        "chosen": selected.get("frame"),
        "chosen_iou": selected.get("iou"),
        "chosen_coverage": selected.get("coverage"),
        "chosen_mean_px": selected.get("mean_px"),
        "chosen_max_px": selected.get("max_px"),
        "decision": ("pass" if selected.get("ok") else "fail") if best else "retake",
        "seconds": round(elapsed, 3),
    }
    # If no output was chosen, show a diagnostic frame, never a supposed accepted scan.
    review = best or max(observations, key=lambda o: o.score)
    tag = row["decision"] if best else "retake - example only"
    panel = render_case(clip, review, gt[review.index], tag)
    folder = CACHE / "review"
    folder.mkdir(exist_ok=True)
    write_image(folder / (clip.replace("/", "_") + ".jpg"), panel)
    bad = [(r, o) for r, o in zip(records, observations, strict=True) if not r["ok"]]
    if bad:
        _, counter = min(bad, key=lambda pair: pair[0]["iou"])
        image = render_case(clip, counter, gt[counter.index], "geometry miss")
        write_image(folder / (clip.replace("/", "_") + "_miss.jpg"), image)
    return row, records


def write_image(path, frame):
    if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError(path)


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--test", action="store_true", help="Also download the 1.52 GB test archive")
    full = args.parse_args().test
    cv2.setNumThreads(2)
    fetch("sampleDataset.tar.gz", DEV + SAMPLE)
    cases = {"dev": DEV, "sample": SAMPLE}
    if full:
        fetch("testDataset.tar.gz", TEST)
        cases["test"] = TEST
    rows, frames = [], []
    for group, clips in cases.items():
        for clip in clips:
            row, records = evaluate(clip, group)
            rows.append(row)
            frames.extend(records)
            print(clip, row["decision"], row["chosen"], row["chosen_iou"], flush=True)
    tag = "full" if full else "sample"
    write_csv(CACHE / f"{tag}_frames.csv", frames)
    write_csv(CACHE / f"{tag}_clips.csv", rows)
    print("Results and review images:", CACHE)


if __name__ == "__main__":
    main()
