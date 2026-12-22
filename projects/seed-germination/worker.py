"""One isolated TensorFlow process per video. Input is raw RGB. Output is JSON."""

import json
import os
import struct
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

HEADER = struct.Struct("<II")


def _serve():
    graph_path, device = sys.argv[1:]
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import tensorflow as tf

    gpu = device == "cuda:0"
    if gpu and not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("This TensorFlow worker has no GPU. Use --device cpu.")
    graph = tf.Graph()
    with graph.as_default():
        raw = tf.compat.v1.GraphDef()
        raw.ParseFromString(Path(graph_path).read_bytes())
        tf.import_graph_def(raw, name="")
        del raw
    config = tf.compat.v1.ConfigProto(
        allow_soft_placement=True, intra_op_parallelism_threads=8, inter_op_parallelism_threads=2
    )
    config.gpu_options.allow_growth = True
    config.gpu_options.visible_device_list = "0"
    check_device = gpu
    with tf.compat.v1.Session(graph=graph, config=config) as session:
        stream = sys.stdin.buffer
        print(json.dumps({"tensorflow": tf.__version__, "device": device}), flush=True)
        while header := stream.read(HEADER.size):
            h, w = HEADER.unpack(header)
            image = np.frombuffer(stream.read(h * w * 3), dtype=np.uint8).reshape((1, h, w, 3))
            options = tf.compat.v1.RunOptions(trace_level=3) if check_device else None
            stats = tf.compat.v1.RunMetadata() if check_device else None
            (boxes,), (labels,), (scores,) = session.run(
                ["detection_boxes:0", "detection_classes:0", "detection_scores:0"],
                {"image_tensor:0": image},
                options=options,
                run_metadata=stats,
            )
            if check_device:
                if not any(
                    "GPU:0" in d.device and d.node_stats for d in stats.step_stats.dev_stats
                ):
                    raise RuntimeError("No GPU execution recorded. Use --device cpu.")
                check_device = False
            print(
                json.dumps(
                    [
                        [*b.tolist(), int(c), float(s)]
                        for b, c, s in zip(boxes, labels, scores, strict=True)
                        if s >= 0.50
                    ]
                ),
                flush=True,
            )


def _read(proc):
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("The TensorFlow worker stopped. Check the worker log and device.")
    return json.loads(line)


@contextmanager
def detector(runtime, device):
    python, graph_path = runtime
    command = [str(python), "-I", "-u", str(Path(__file__).resolve()), str(graph_path), device]
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def detect(bgr):
        h, w, _ = bgr.shape
        proc.stdin.write(HEADER.pack(h, w))
        proc.stdin.write(bgr[:, :, ::-1].tobytes())
        proc.stdin.flush()
        return _read(proc)

    try:
        yield detect, _read(proc)
    finally:
        proc.stdin.close()
        proc.stdout.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


if __name__ == "__main__":
    _serve()
