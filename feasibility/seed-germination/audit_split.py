"""Optional independent check of all published maize partitions, including training."""

import hashlib
import json
import os
import re
from itertools import combinations

import fetch
import requests

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_HOME", str(fetch.CACHE / "keras"))

import tensorflow as tf  # noqa: E402

TRAIN_HASH = "42b30ba92ce94f611646104e6cf52fe874c55f3f90129bc6bd5234b4a5b28d8f"


def verified(name):
    with (fetch.CACHE / name).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != fetch.SHA256[name]:
            raise ValueError(f"Unexpected digest for {name}")
    return fetch.CACHE / name


def inspect(split, expected):
    path = verified(f"{split}_zm.record")
    dishes, images, names = set(), set(), set()
    for record in tf.data.TFRecordDataset(str(path)):
        fields = tf.train.Example.FromString(record.numpy()).features.feature
        name = fields["image/filename"].bytes_list.value[0].decode()
        frame = fields["image/encoded"].bytes_list.value[0]
        if name in names or not frame:
            raise ValueError(f"Duplicate filename or empty image in {split}")
        names.add(name)
        dishes.add(name.split("_img")[0])
        images.add(hashlib.sha256(frame).digest())
    if expected != dishes:
        raise ValueError(f"Dish IDs do not match the published split for {split}")
    return {
        "images": len(names),
        "distinct_jpegs": len(images),
        "dishes": len(dishes),
    }, (dishes, images)


def main():
    fetch.SHA256["train_zm.record"] = TRAIN_HASH
    if not (fetch.CACHE / "train_zm.record").is_file():
        r = requests.get(fetch.API, timeout=30)
        r.raise_for_status()
        meta = next(x for x in r.json() if x["filename"] == "GermPredRecords.zip")
        fetch.extract(meta["content_details"], ["train_zm.record"])
    labels = verified("summary_ZM.txt").read_text(encoding="utf-8")
    ids, report = {}, {}
    for split, key in [("train", "TRAIN"), ("eval", "VAL"), ("test", "TEST")]:
        section = labels.split(f"{key}_PREFIX,")[1].split("]")[0]
        expected = set(re.findall(r"zm\d+_\d+", section))
        report[split], ids[split] = inspect(split, expected)
    for a, b in combinations(ids, 2):
        report[f"{a}_{b}"] = {
            "shared_dishes": len(ids[a][0] & ids[b][0]),
            "identical_jpegs": len(ids[a][1] & ids[b][1]),
        }
    path = fetch.ROOT / "split.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
