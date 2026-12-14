"""ONNX models published by Qualcomm AI Hub, downloaded on first use and run on ONNX Runtime.

Qualcomm AI Hub (https://aihub.qualcomm.com/models) exports open models to ONNX and publishes
each release as a zip: ``<slug>-onnx-float/<part>_onnx/<part>.onnx`` plus the weights in an
external ``<part>.data`` file, sometimes with ``labels.txt`` and ``metadata.json``. The zips
hold the network only; pre- and post-processing live in each project, rewritten from
``github.com/quic/ai-hub-models``.

:func:`fetch` downloads a release once into ``weights/qaihub/<slug>-<version>/`` (never
committed), checks its SHA-256 when the slug is in :data:`KNOWN_SHA256`, unpacks it and returns
the folder. :func:`find_part` locates one network in it and :func:`session` opens it on the CPU.
Only the ``onnxruntime`` package the repository already depends on is used: nothing is installed
at run time, and the CUDA provider is used only if that package happens to offer it.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from core.paths import weights_dir

DEFAULT_VERSION = "v0.68.0"
BASE_URL = "https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models"
USER_AGENT = "visionforge-model-download/1.0"
COMPLETE_MARKER = ".complete"

#: SHA-256 of release zips checked when they were first downloaded, keyed by (slug, version).
KNOWN_SHA256: dict[tuple[str, str], str] = {
    ("resnet_3d", "v0.68.0"):
        "f01c9f1412a35127e5be0d23e9044338a306086b9547333cc9bee5bb6e6e39b5",
    ("mediapipe_hand_gesture", "v0.68.0"):
        "37585ce9dd4f0bbe441d951f5a2c6d9fa8fab9a1f6a8b4d5ff069b2e4c202266",
    ("ddcolor", "v0.68.0"):
        "06ab462799d8b572ce8888a45d8e7145383c28c493a61e3ef550fb266bd518f9",
    ("real_esrgan_general_x4v3", "v0.68.0"):
        "b9201fd659b77335fcd746bde63d30a989c86a6f479744127a7678df806682c5",
    ("superpoint", "v0.68.0"):
        "7b951ffd17844e601a28eb3ac5baa67c2fc564eb34c1d4bd633516102304a881",
}


def release_url(slug: str, version: str = DEFAULT_VERSION) -> str:
    """URL of the float ONNX zip of ``slug`` at ``version``."""
    return f"{BASE_URL}/{slug}/releases/{version}/{slug}-onnx-float.zip"


def model_dir(slug: str, version: str = DEFAULT_VERSION) -> Path:
    """Folder the release is unpacked into (it may not exist yet)."""
    return weights_dir() / "qaihub" / f"{slug}-{version}"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_extract(archive: Path, destination: Path) -> None:
    """Unpack ``archive`` into ``destination``, refusing members that would land outside it."""
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            target = (destination / member.filename).resolve()
            if target != destination and destination not in target.parents:
                raise ValueError(f"Refusing to unpack {member.filename!r}: outside {destination}")
        bundle.extractall(destination)


def _download(url: str, target: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response, open(target, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done, shown = 0, -1
        while block := response.read(1 << 20):
            out.write(block)
            done += len(block)
            if total:
                percent = done * 100 // total
                if percent // 10 != shown:
                    shown = percent // 10
                    print(f"  {done / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)


def fetch(slug: str, version: str = DEFAULT_VERSION, expected_sha256: str | None = None) -> Path:
    """Folder holding the unpacked release of ``slug``, downloading it on first use.

    ``expected_sha256`` defaults to the entry in :data:`KNOWN_SHA256`; a mismatch deletes the
    download and raises. Set ``VISIONFORGE_WEIGHTS_DIR`` to keep weights elsewhere.
    """
    folder = model_dir(slug, version)
    if (folder / COMPLETE_MARKER).exists():
        return folder
    expected = expected_sha256 or KNOWN_SHA256.get((slug, version))
    url = release_url(slug, version)
    folder.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {slug} ({version}) from Qualcomm AI Hub, once, into {folder}")
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        archive = Path(tmp) / f"{slug}.zip"
        try:
            _download(url, archive)
        except OSError as error:
            raise FileNotFoundError(
                f"Could not download {url}: {error}. Download it by hand and unpack it into "
                f"{folder}, then create an empty file named {COMPLETE_MARKER} there.") from error
        if expected and sha256_of(archive) != expected:
            raise ValueError(f"Checksum mismatch for {url}; the download was discarded.")
        staging = Path(tmp) / "unpacked"
        safe_extract(archive, staging)
        if folder.exists():
            shutil.rmtree(folder)
        shutil.move(str(staging), str(folder))
    (folder / COMPLETE_MARKER).write_bytes(b"")
    return folder


def find_part(folder: Path, part: str) -> Path:
    """Path of ``<part>.onnx`` anywhere under ``folder`` (exactly one must exist)."""
    matches = sorted(folder.rglob(f"{part}.onnx"))
    if len(matches) != 1:
        found = sorted(p.stem for p in folder.rglob("*.onnx"))
        raise FileNotFoundError(f"Expected one {part}.onnx under {folder}; found {found}")
    return matches[0]


def find_file(folder: Path, name: str) -> Path:
    """Path of a file such as ``labels.txt`` anywhere under ``folder``."""
    matches = sorted(folder.rglob(name))
    if not matches:
        raise FileNotFoundError(f"No {name} under {folder}")
    return matches[0]


def onnx_providers(device: str = "cpu") -> list[str]:
    """Execution providers for ``device``: CUDA only if asked for and actually available."""
    import onnxruntime

    available = onnxruntime.get_available_providers()
    if device.startswith("cuda") and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def session(path: Path, device: str = "cpu", threads: int | None = None):
    """An ``onnxruntime.InferenceSession`` for ``path``.

    ``threads`` sets intra-op threads (``VISIONFORGE_ORT_THREADS`` overrides; default: ONNX
    Runtime's own choice).
    """
    import onnxruntime

    options = onnxruntime.SessionOptions()
    threads = int(os.environ.get("VISIONFORGE_ORT_THREADS", threads or 0))
    if threads > 0:
        options.intra_op_num_threads = threads
    return onnxruntime.InferenceSession(str(path), sess_options=options,
                                        providers=onnx_providers(device))


def load(slug: str, part: str | None = None, device: str = "cpu",
         version: str = DEFAULT_VERSION, threads: int | None = None):
    """Fetch ``slug`` and open its network ``part`` (default: the slug itself)."""
    return session(find_part(fetch(slug, version), part or slug), device=device, threads=threads)
