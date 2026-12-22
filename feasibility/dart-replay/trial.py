"""Pilot for three-camera dart replay. Operates only on images and ONNX models."""

import csv
import math
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2] / "outputs/pilot-53/dart-replay"
HERE = Path(__file__).resolve().parent
GROUPS = (HERE / "groups.txt").read_text(encoding="utf-8").splitlines()
RINGS = (170.0, 160.0, 107.0, 97.0)
SECTORS = (20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5)
CANON = np.array([[160 / 170, 0.0, 256.0], [0.0, 160 / 170, 256.0], [0.0, 0.0, 1.0]])


def start(model):
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 4
    cfg.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(ROOT / "model" / f"{model}.onnx"), sess_options=cfg, providers=["CPUExecutionProvider"]
    )


def infer(net, frame):
    data = (
        np.ascontiguousarray(frame[None, :, :, ::-1].transpose(0, 3, 1, 2), dtype=np.float32) / 255
    )
    return net.run(None, {net.get_inputs()[0].name: data})[0][0]


def select(pred, i):
    boxes = pred[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] * 0.5
    ids = cv2.dnn.NMSBoxes(boxes.tolist(), pred[:, i].tolist(), 0.20, 0.4)
    return pred[list(ids), :2].astype(float)


def mapped(H, points):
    return cv2.perspectiveTransform(points[None, :, :], H)[0]


def calibrate(candidates, frame, orientation):
    # Sort the outer crossings clockwise, then fit all rings in the same order.
    bull = select(candidates, 4)
    outer = select(candidates, 5)
    if len(bull) != 1 or len(outer) != 20:
        return None
    x, y = (outer - bull).T
    rays = outer[np.argsort(np.arctan2(x, -y))]
    angles = np.deg2rad(9 + 18 * np.arange(20))
    unit = np.column_stack([np.sin(angles), -np.cos(angles)])
    H, _ = cv2.findHomography(rays, unit * RINGS[0])
    src = [bull, rays]
    dst = [np.zeros((1, 2)), unit * RINGS[0]]
    for i, r in enumerate(RINGS[1:], 6):
        raw = select(candidates, i)
        if len(raw):
            world = mapped(H, raw)
            nearest = np.argmax(world @ unit.T, axis=1)
            src.append(raw)
            dst.append(r * unit[nearest])
    H, _ = cv2.findHomography(np.vstack(src), np.vstack(dst))
    warped = cv2.warpPerspective(frame, CANON @ H, (512, 512))
    prob = infer(orientation, warped)
    k = np.argmax(prob)
    rotate = np.eye(3)
    rotate[:2] = cv2.getRotationMatrix2D((0, 0), float(k * 18), 1.0)
    if prob[k] < 0.5:
        return None
    return rotate @ H


def score(pos):
    x, y = pos
    r = math.hypot(x, y)
    angle = math.degrees(math.atan2(x, -y))
    seg = SECTORS[math.floor((angle + 9) / 18) % 20]
    dist = min(abs(r - r0) for r0 in (*RINGS, 17, 7))
    if r <= 17:
        return ("B50" if r <= 7 else "B25", dist)
    if r > 170:
        return ("OUT", dist)
    dist = min(dist, abs(r * math.sin(math.radians((angle % 18) - 9))))
    return (("D" if r >= 160 else "T" if 97 <= r <= 107 else "S") + str(seg), dist)


def new_tip(previous, current):
    # Expect one addition. Require it to be distinct from the previous positions.
    valid = [pt for pt in current if all(np.linalg.norm(pt - old) > 5 for old in previous)]
    return valid[0] if len(valid) == 1 else None


def decide(tips):
    pts = [pt for pt in tips if pt is not None]
    if len(pts) < (2 if len(tips) > 1 else 1):
        return "", None, "views"
    center = np.median(pts, axis=0)
    label, d = score(center)
    if max(np.linalg.norm(pt - other) for pt in pts for other in pts) > 6:
        state = "spread"
    elif any(score(pt)[0] != label for pt in pts):
        state = "disagree"
    elif d <= 2:
        state = "wire"
    else:
        state = "accept"
    return label, center, state


def predict(g, orient):
    group = ROOT / GROUPS[g]

    def load(name, stem):
        return np.load(ROOT / "candidates" / f"{name}-{g}-{stem}.npy")

    maps = []
    for i in range(3):
        stem = f"throw-0-device-{i}"
        maps.append(
            calibrate(load("crossings", stem), cv2.imread(str(group / (stem + ".jpg"))), orient)
        )

    def positions(step, camera):
        H = maps[camera]
        raw = select(load("darts", f"{step}-device-{camera}"), 4)
        return mapped(H, raw) if H is not None and len(raw) else []

    previous = [positions("throw-0", i) for i in range(3)]
    takeout = next(group.glob("takeout-*-device-0.jpg")).stem.split("-device")[0]
    for step in ("throw-1", "throw-2", "throw-3", takeout):
        current = [positions(step, i) for i in range(3)]
        tips = [new_tip(old, cur) for old, cur in zip(previous, current, strict=True)]
        yield step, maps, tips, decide(tips[:1]), decide(tips)
        previous = current


def trials(ids):
    orient = start("orientation")
    for group in ids:
        for step, maps, tips, single, multi in predict(group, orient):
            row = {"group": group, "step": step, "calibrated": sum(h is not None for h in maps)}
            for i, pt in enumerate(tips):
                row[f"cam{i}"] = score(pt)[0] if pt is not None else ""
            for name, (label, _center, state) in [("single", single), ("multi", multi)]:
                row[name] = label
                row[name + "_state"] = state
            row["wire_mm"] = round(score(multi[1])[1], 2) if multi[1] is not None else ""
            yield row


def output(rows, path):
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    t = time.monotonic()
    rows = list(trials(range(len(GROUPS))))
    output(rows, ROOT / "predictions.csv")
    print(len(rows), "steps,", round(time.monotonic() - t, 2), "s after cached detection")
