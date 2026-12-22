"""Run Genze et al.'s published detector on unmodified JPEGs in the official splits."""

import io
import json
import os
import re
import time
from contextlib import closing
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_HOME", str(Path(__file__).resolve().parent / "cache" / "keras"))

import numpy as np
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
SCORE = 0.5
DEV = "zm3_10"
KEYS = ("ymin", "xmin", "ymax", "xmax")


def data(split):
    """Decode metadata for all test dishes or one validation dish."""
    items = {}
    source = str(CACHE / f"{split}_zm.record")
    for record in tf.data.TFRecordDataset(source):
        features = tf.train.Example.FromString(record.numpy()).features.feature
        name = features["image/filename"].bytes_list.value[0].decode()
        if split == "eval" and not name.startswith(DEV + "_"):
            continue
        if not re.fullmatch(r"zm\d+_\d+_img\d{3}\.jpg", name) or name in items:
            raise ValueError(f"Unexpected file name {name}")
        rows = [features[f"image/object/bbox/{k}"].float_list.value for k in KEYS]
        labels = features["image/object/class/label"].int64_list.value
        boxes = list(zip(*rows, labels, strict=True))
        items[name] = features["image/encoded"].bytes_list.value[0], boxes
    expected = 97 if split == "eval" else 873
    if len(items) != expected:
        raise ValueError(f"Expected {expected} images")
    return items


def session():
    graph = tf.Graph()
    with graph.as_default():
        raw = tf.compat.v1.GraphDef()
        raw.ParseFromString((CACHE / "frozen_inference_graph.pb").read_bytes())
        tf.import_graph_def(raw, name="")
    conf = tf.compat.v1.ConfigProto(intra_op_parallelism_threads=8, inter_op_parallelism_threads=2)
    return tf.compat.v1.Session(graph=graph, config=conf)


def detect(sess, jpeg):
    rgb = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))
    (boxes,), (labels,), (scores,) = sess.run(
        ["detection_boxes:0", "detection_classes:0", "detection_scores:0"],
        {"image_tensor:0": rgb[None]},
    )
    return [
        [*box.tolist(), int(label), float(score)]
        for box, label, score in zip(boxes, labels, scores, strict=True)
        if score >= SCORE
    ]


def run(sess, split):
    images = data(split)
    results = CACHE / f"{split}.jsonl"
    done = set()
    if results.exists():
        done = {json.loads(row)["name"] for row in results.read_text().splitlines()}
    with results.open("a", encoding="utf8") as out:
        for i, name in enumerate(sorted(images)):
            if name in done:
                continue
            jpeg, truth = images[name]
            (CACHE / name).write_bytes(jpeg)
            start = time.perf_counter()
            predictions = detect(sess, jpeg)
            sec = time.perf_counter() - start
            row = dict(name=name, truth=truth, pred=predictions, seconds=sec)
            print(json.dumps(row), file=out, flush=True)
            if i % 25 == 0 or i < 3:
                print(name, i + 1, len(images), round(sec, 3), len(predictions), flush=True)


if __name__ == "__main__":
    with closing(session()) as detector:
        run(detector, "eval")
        run(detector, "test")
