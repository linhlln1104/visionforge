"""Secondary check on 15 *other* recordings. Only replays the authors' saved predictions."""
import csv
import hashlib
import io
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from fetch import CLIPS, LABELS, archive_index, extract, part
from score import OUT, decisions, truth

PRED = '2b348dfc-cecd-4856-9de8-6d948d2e5547'
P3 = ('31f88cb6-a2e7-44df-ac51-5aaa0a148fc3', 10236464186, 23214000)


def get_records():
    for key, size, tail in [*LABELS, P3]:
        entries = archive_index(key, size, tail)
        counts = Counter(x.filename.split("/")[0] for x in entries
                         if "/rgb/" in x.filename and x.filename.endswith(".jpg"))
        annotations = [e for e in entries if "_assy_" in e.filename
                       and e.filename.endswith("/PSR_labels_with_errors.csv")
                       and e.filename.split("/")[0] not in CLIPS]
        with ThreadPoolExecutor(3) as pool:
            jobs = [pool.submit(extract, key, x, x.filename.replace("/", "_")) for x in annotations]
            for job, item in zip(jobs, annotations, strict=True):
                job.result()
                clip = item.filename.split("/")[0]
                yield clip, counts[clip]


def replay(archive, clip, frames):
    name = f"ASD_IndustRealplusSynthetic_test/{clip}_results_pred.csv"
    with archive.open(name) as raw:
        best = {}
        for r in csv.DictReader(io.TextIOWrapper(raw)):
            i = int(r["framenr"])
            assert i < frames
            conf = float(r["bb_conf"])
            if conf >= 0.35 and (i not in best or best[i][0] < conf):
                best[i] = (conf, "class_" + r['bb_class'])
    samples = [{"t": i / 10, "state": best.get(i, (0, "-"))[1]} for i in range(0, frames, 5)]
    # For final state only: class 13 is the complete STEMFIE car in this checkpoint.
    _, latest, _ = decisions(samples)
    _, label, _ = truth(clip)
    return [clip, frames, label, bool(latest and latest[1] == 'class_13'), *(latest or ("", ""))]


if __name__ == "__main__":
    buf = part(PRED, 0, 733682)
    if hashlib.md5(buf, usedforsecurity=False).hexdigest() != "fd37671516f15d52c8bf8d77964b4b18":
        raise ValueError("Not the published archive")
    with zipfile.ZipFile(io.BytesIO(buf)) as archive:
        with (OUT / "replay.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["clip", "n", "complete_label", "candidate", "last_s", "last_class"])
            for clip, frames in get_records():
                writer.writerow(replay(archive, clip, frames))
