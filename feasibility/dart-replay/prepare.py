"""Fetch locked artifacts and cache ONNX candidates. CPU, no labels used."""

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import requests
from trial import GROUPS, HERE, ROOT, infer, start

BANK = "5d34cb7ee64501d13192faa24b49db791c3f5ac5"
REV = "9e1ca72df0c1bfe1ecdc79903ec302b47482a1f2"


def fetch(line):
    digest, short = line.split()
    prefix, base = short.split("/")
    if prefix == "model":
        path = ROOT / short
        url = f"https://huggingface.co/geforcefan/dartscribe/resolve/{REV}/{base}"
    else:
        name = f"{GROUPS[int(prefix)]}/{base}"
        path = ROOT / name
        url = f"https://huggingface.co/datasets/geforcefan/dartscribe/resolve/{BANK}/{name}"
    if path.exists():
        body = path.read_bytes()
    else:
        reply = requests.get(url, timeout=60)
        reply.raise_for_status()
        body = reply.content
    if hashlib.sha256(body).hexdigest() != digest:
        raise ValueError(f"SHA256 mismatch {path}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    return path


def detect(net, path, size):
    image = cv2.imread(str(path))
    h, w = image.shape[:2]
    scale = min(size / h, size / w)
    rw, rh = round(w * scale), round(h * scale)
    x = (size - rw) // 2
    y = (size - rh) // 2
    frame = np.full((size, size, 3), 114, dtype=np.uint8)
    frame[y : y + rh, x : x + rw] = cv2.resize(image, (rw, rh))
    det = infer(net, frame).T
    det = det[det[:, 4:].max(axis=1) >= 0.01].copy()
    det[:, 0] -= x
    det[:, 1] -= y
    det[:, :4] /= scale
    return det


if __name__ == "__main__":
    cv2.setNumThreads(1)
    manifest = (HERE / "sources.sha256").read_text().splitlines()
    with ThreadPoolExecutor(max_workers=4) as pool:
        sources = list(pool.map(fetch, manifest))
    print(len(sources), "files verified", flush=True)
    store = ROOT / "candidates"
    store.mkdir(exist_ok=True)
    for model, size in [("crossings", 960), ("darts", 1280)]:
        net = start(model)
        t = time.monotonic()
        count = 0
        for path in sources:
            if (
                path.suffix != ".jpg"
                or model == "crossings"
                and not path.name.startswith("throw-0")
            ):
                continue
            gid = GROUPS.index(path.parent.relative_to(ROOT).as_posix())
            np.save(store / f"{model}-{gid}-{path.stem}.npy", detect(net, path, size))
            count += 1
        print(model, count, round(time.monotonic() - t, 2), flush=True)
