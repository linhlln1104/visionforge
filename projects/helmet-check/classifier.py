"""The third-party helmet classifier: one ONNX network that reads a crop of a motorbike and its
riders and says, for each of five seats, whether it is empty, a rider with a helmet or a rider
without one.

It is ``yomaestro/motorcycle-helmet-classifier`` on Hugging Face (ConvNeXt-Tiny, CC BY 4.0,
trained on the HELMET dataset of Myanmar roadside CCTV). The file is fetched once, from a URL
pinned to one commit, into ``weights/helmet-check/``; its SHA-256 is checked before it is used
(the pattern of ``core/qaihub.py``: temp file, hash check, atomic rename). It runs on the CPU
with the ``onnxruntime`` package the repository already depends on.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from core.paths import weights_dir

REPO_ID = "yomaestro/motorcycle-helmet-classifier"
REVISION = "f51c956b014881833eba57478a81051bd8074669"
FILE_NAME = "helmet_classifier.onnx"
URL = f"https://huggingface.co/{REPO_ID}/resolve/{REVISION}/{FILE_NAME}"
SHA256 = "95603b5f8445a56a75aebb95534e411ff20bdcca103a9238634e4017bcb33a2d"
SIZE_BYTES = 111_866_917
USER_AGENT = "visionforge-model-download/1.0"
INPUT_SIZE = 224


def default_path() -> Path:
    return weights_dir() / "helmet-check" / FILE_NAME


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(url: str, target: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response, open(target, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done, shown = 0, -1
        while block := response.read(1 << 20):
            out.write(block)
            done += len(block)
            if total and (done * 10 // total) != shown:
                shown = done * 10 // total
                print(f"  {done / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)


def fetch(path: Path | None = None, url: str = URL, expected_sha256: str = SHA256) -> Path:
    """The classifier file, downloaded on first use and checked against its SHA-256.

    A file already at ``path`` is checked too (a partial or replaced file is refused, not
    used). The download goes to a temporary file next to the target and is renamed only after
    its hash matched, so an interrupted download never leaves a broken model behind.
    """
    path = path or default_path()
    if path.exists():
        if sha256_of(path) != expected_sha256:
            raise ValueError(
                f"{path} is not the pinned helmet classifier (SHA-256 mismatch). Delete it to "
                f"download it again, or point classifier.weights at another file and set "
                f"classifier.sha256 to its hash.")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading the helmet classifier ({SIZE_BYTES / 1e6:.0f} MB, CC BY 4.0) once, "
          f"from Hugging Face {REPO_ID} into {path.parent}")
    handle, temp_name = tempfile.mkstemp(prefix=".download-", suffix=".onnx", dir=path.parent)
    os.close(handle)
    temp = Path(temp_name)
    try:
        try:
            _download(url, temp)
        except (urllib.error.URLError, OSError) as error:
            gone = isinstance(error, urllib.error.HTTPError) and error.code in (401, 403, 404)
            raise FileNotFoundError(
                f"Could not download the helmet classifier from {url}: {error}. "
                + ("The file is published by one personal Hugging Face account and may have "
                   "been removed or made private. " if gone else "")
                + f"If you have a copy with SHA-256 {expected_sha256}, put it at {path}."
            ) from error
        if sha256_of(temp) != expected_sha256:
            raise ValueError(f"Checksum mismatch for {url}: the download was discarded. The "
                             "file at the pinned commit should never change; do not use it.")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return path


class HelmetClassifier:
    """``predict(crop)`` -> ``(seats, classes)`` probabilities for one BGR crop.

    The crop is resized to 224 × 224 with ``cv2.INTER_AREA`` without keeping the aspect ratio
    and passed as BGR ``uint8``, as the model card describes; the network converts to RGB and
    normalises inside. Seat and class names come from the file's metadata.
    """

    def __init__(self, path: Path, threads: int | None = None) -> None:
        import onnxruntime

        options = onnxruntime.SessionOptions()
        threads = int(os.environ.get("VISIONFORGE_ORT_THREADS", threads or 0))
        if threads > 0:
            options.intra_op_num_threads = threads
        self.path = path
        self.session = onnxruntime.InferenceSession(str(path), sess_options=options,
                                                    providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        self.positions = tuple(meta.get("positions", "P0,D,P1,P2,P3").split(","))
        self.classes = tuple(meta.get("classes", "absent,helmet,no_helmet").split(","))
        self.input_name = self.session.get_inputs()[0].name
        self.device = "cpu (onnxruntime)"

    def predict(self, crop: np.ndarray) -> np.ndarray:
        image = cv2.resize(crop, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
        output = self.session.run(None, {self.input_name: image[None].astype(np.uint8)})[0]
        return np.asarray(output[0], dtype=float)


def load(weights: str | None = None, sha256: str | None = SHA256,
         threads: int | None = None) -> HelmetClassifier:
    """The default pinned file (downloaded once), or ``weights`` - a path to another copy,
    checked against ``sha256`` unless that is ``None``."""
    if weights is None:
        return HelmetClassifier(fetch(), threads)
    path = Path(weights).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"classifier.weights: {path} does not exist")
    if sha256 is not None and sha256_of(path) != sha256:
        raise ValueError(f"{path}: SHA-256 differs from classifier.sha256 ({sha256}); set "
                         "classifier.sha256 to null to use a different model on purpose")
    return HelmetClassifier(path, threads)
