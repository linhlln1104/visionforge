"""Provision a pinned, private TensorFlow worker and the maize graph on CLI request."""

import hashlib
import os
import struct
import subprocess
import sys
import tempfile
import time
import venv
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from core.paths import weights_dir

SHA256 = "2432d730de1cd59c3dfa4cb9791f7acceb9be4aec9c68cfa3ade54097a760948"
URL = (
    "https://data.mendeley.com/public-files/datasets/4wkt6thgp6/files/"
    "85cd934a-cbc7-4a01-ac09-f5e4591a05e5/file_downloaded"
)
MEMBER = b"GermPredModels/ZeaMays/exported_graphs/frozen_inference_graph.pb"
# ZIP layout pinned to 10.17632/4wkt6thgp6.1 (version 1).
OFFSET, PACKED, SIZE = 4_108_830_547, 221_463_429, 239_054_546
STEP = 10_000_000
INSTALL = "Run python projects/seed-germination/run.py --prepare-only first."


def _chunk(start):
    end = min(start + STEP, OFFSET + PACKED + 1024) - 1
    for attempt in range(3):
        try:
            with requests.get(
                URL, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=(15, 65)
            ) as r:
                expected = f"bytes {start}-{end}/4773262484"
                if r.status_code == 206 and r.headers.get("Content-Range") == expected:
                    data = r.raw.read(end - start + 1)
                    if len(data) == end - start + 1:
                        return data
        except (requests.RequestException, OSError):
            pass
        time.sleep(attempt + 1)
    raise RuntimeError(
        "Cannot read the published model from Mendeley. See the README for "
        "manual placement of the original frozen_inference_graph.pb."
    )


def _download(target):
    print("Downloading maize detector from Mendeley Data (222 MB)...", flush=True)
    # Verify each range and the final graph. Never extract archive-provided paths.
    with ThreadPoolExecutor(3) as pool:
        chunks = pool.map(_chunk, range(OFFSET, OFFSET + PACKED + 1024, STEP))
        first = next(chunks)
        n, extra = struct.unpack_from("<HH", first, 26)
        if first[:4] != b"PK\x03\x04" or first[30 : 30 + n] != MEMBER:
            raise ValueError("Unexpected model archive layout.")
        decoder = zlib.decompressobj(-15)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            part = Path(tmp) / "download"
            with part.open("wb") as out:
                out.write(decoder.decompress(first[30 + n + extra :], SIZE + 1))
                for chunk in chunks:
                    if out.tell() > SIZE:
                        raise ValueError("Oversized graph in archive.")
                    out.write(decoder.decompress(chunk, SIZE + 1 - out.tell()))
            if not decoder.eof or not verified(part):
                raise ValueError("The downloaded graph failed verification.")
            part.replace(target)


def verified(path):
    if not path.is_file() or path.stat().st_size != SIZE:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == SHA256


def runtime(install=False):
    root = (weights_dir() / "seed-germination").resolve()
    model = root / "frozen_inference_graph.pb"
    env = root / "runtime"
    custom = os.environ.get("VISIONFORGE_SEED_PYTHON")
    python = (
        Path(custom).expanduser().absolute()
        if custom
        else env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    )
    tf, np = ("2.21.0", "2.2.6") if sys.version_info[:2] == (3, 13) else ("2.18.1", "2.0.2")
    ready = env / f".seed-tf-{tf}"
    if custom and not python.is_file():
        raise ValueError("VISIONFORGE_SEED_PYTHON must point to a Python interpreter.")
    if not custom and (not python.is_file() or not any(env.glob(".seed-tf-*"))):
        if not install:
            raise RuntimeError(INSTALL)
        if sys.version_info[:2] not in ((3, 11), (3, 12), (3, 13)):
            raise RuntimeError("Use Python 3.11 to 3.13 for setup or set VISIONFORGE_SEED_PYTHON.")
        print(f"Preparing a private TensorFlow {tf} worker...", flush=True)
        venv.create(env, with_pip=True)
        subprocess.run(
            [
                str(python),
                "-I",
                "-m",
                "pip",
                "install",
                "--only-binary=:all:",
                f"tensorflow=={tf}",
                f"numpy=={np}",
            ],
            check=True,
        )
        ready.touch()
    if not model.exists():
        if not install:
            raise RuntimeError(INSTALL)
        root.mkdir(parents=True, exist_ok=True)
        _download(model)
    if not verified(model):
        raise ValueError(f"Expected original, verified maize graph at {model}.")
    return python, model
