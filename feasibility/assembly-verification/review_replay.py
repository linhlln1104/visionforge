"""Read just the final candidate frames from 4TU's original image archives."""
import csv
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from fetch import LABELS, ROOT, archive_index, extract
from replay import P3
from score import OUT


def keyframe(job):
    key, entry, clip = job
    return extract(key, entry, clip + "_evidence.jpg")


def get_evidence(rows):
    for key, size, tail in [*LABELS, P3]:
        expected = {r["clip"] + "/rgb/" + f'{round(float(r["last_s"])*10):06d}.jpg': r["clip"]
                    for r in rows if r["last_s"]}
        jobs = [(key, x, expected[x.filename]) for x in archive_index(key, size, tail)
                if x.filename in expected]
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(keyframe, jobs))


if __name__ == "__main__":
    with (OUT / "replay.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    get_evidence(rows)
    tiles = []
    for r in rows:
        clip = r["clip"]
        data = np.full((275, 400, 3), (38, 30, 23), np.uint8)
        im = cv2.imread(str(ROOT / (clip + "_evidence.jpg")))
        data[:225] = cv2.resize(im, (400, 225), interpolation=cv2.INTER_AREA)
        truth = "complete" if r["complete_label"] == "True" else "incomplete"
        candidate = "complete" if r["candidate"] == "True" else "review"
        wrong = candidate == "complete" and truth == "incomplete"
        ink = (73, 115, 255) if wrong else (226, 219, 212)
        for j, s in enumerate((f"{clip}    {r['last_s']} s    {r['last_class']}",
                               f"Label: {truth}    Model: {candidate}")):
            cv2.putText(data, s, (8, 245 + 20 * j), cv2.FONT_HERSHEY_SIMPLEX,
                        .48, ink, 1, cv2.LINE_AA)
        tiles.append(data)
    sheet = np.vstack([np.hstack(tiles[i:i+3]) for i in range(0, len(tiles), 3)])
    cv2.imwrite(str(OUT / "replay.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
