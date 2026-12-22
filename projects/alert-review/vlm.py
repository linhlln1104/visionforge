"""The vision-language model of the second look: Qwen3-VL-4B-Instruct (Apache-2.0).

8.9 GB, downloaded once into ``weights/alert-review/`` from one pinned revision; the two weight
files are checked against their SHA-256 after the download. The answer is not generated text: it
is read from the probabilities of the option letters as the next word, so it is one forward pass
and always one of the options.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Protocol

import numpy as np

from core.device import select_device
from core.paths import weights_dir

REPO_ID = "Qwen/Qwen3-VL-4B-Instruct"
REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
SHA256 = {
    "model-00001-of-00002.safetensors":
        "30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9",
    "model-00002-of-00002.safetensors":
        "046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6",
}
FILES = ["*.json", "merges.txt", "*.safetensors"]
SIZE_GB = 8.9
MARKER = ".verified.json"
FREE_VRAM_GB = 10.0
LETTERS = "ABCDEFGH"


class Looker(Protocol):
    """What the pipeline needs: one picture, one question, the probability of each option."""

    device: str

    def choose(self, image_bgr: np.ndarray, text: str, count: int) -> tuple[list[float], float]:
        """Probabilities of the first ``count`` letters (summing to 1) and their total mass."""


def default_folder() -> Path:
    return weights_dir() / "alert-review" / "qwen3-vl-4b-instruct"


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def is_ready(folder: Path) -> bool:
    """The files were verified before and have not changed size since."""
    try:
        sizes = json.loads((folder / MARKER).read_text(encoding="utf-8"))
        return sizes["revision"] == REVISION and all(
            (folder / name).stat().st_size == size for name, size in sizes["files"].items())
    except (OSError, ValueError, KeyError):
        return False


def verify(folder: Path, expected: dict[str, str] = SHA256) -> None:
    """Check the weight files and remember that they are right (hashing 9 GB takes a while)."""
    for name, digest in expected.items():
        path = folder / name
        if not path.is_file():
            raise ValueError(f"{path} is missing")
        if _sha256(path) != digest:
            raise ValueError(f"{path} is not the pinned file (SHA-256 mismatch). Delete it and "
                             "run again to download it.")
    marker = {"revision": REVISION,
              "files": {name: (folder / name).stat().st_size for name in expected}}
    (folder / MARKER).write_text(json.dumps(marker, indent=1), encoding="utf-8")


def fetch(folder: Path | None = None) -> Path:
    """The model folder, downloaded and verified on first use; a broken download resumes."""
    folder = folder or default_folder()
    if is_ready(folder):
        return folder
    from huggingface_hub import snapshot_download

    print(f"Fetching {REPO_ID} ({SIZE_GB} GB, Apache-2.0) into {folder} - once", flush=True)
    snapshot_download(REPO_ID, revision=REVISION, local_dir=folder, allow_patterns=FILES)
    verify(folder)
    return folder


def pick_device(prefer: str) -> str:
    """The GPU when it has room for the model. A GPU that is merely full is an error, not a
    silent switch to the CPU, where one question takes minutes."""
    device = select_device(prefer)
    if device.startswith("cuda"):
        import torch

        free = torch.cuda.mem_get_info(torch.device(device))[0] / 2**30
        if free < FREE_VRAM_GB:
            raise RuntimeError(
                f"The second look needs about {FREE_VRAM_GB:g} GB of free GPU memory, {device} "
                f"has {free:.1f} GB. Close other GPU programs, use --review-device cpu (1-3 "
                "minutes per question, 18 GB of RAM), or --no-review.")
    elif device == "cpu":
        print("The second look runs on the CPU: expect 1-3 minutes per question and 18 GB of RAM",
              flush=True)
    return device


class QwenLooker:
    """Qwen3-VL behind :class:`Looker`."""

    def __init__(self, prefer: str = "auto", folder: Path | None = None) -> None:
        try:
            import torch
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        except ImportError as error:
            raise RuntimeError("alert-review needs transformers 5: run `pip install -e .` "
                               "again in the repository") from error
        self.device = pick_device(prefer)
        folder = fetch(folder)
        self.processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            folder, dtype=torch.float32 if self.device == "cpu" else torch.bfloat16,
            local_files_only=True, attn_implementation="sdpa").to(self.device).eval()
        encode = self.processor.tokenizer.encode
        self.letters = [encode(letter, add_special_tokens=False)[0] for letter in LETTERS]

    def choose(self, image_bgr: np.ndarray, text: str, count: int) -> tuple[list[float], float]:
        import torch
        from PIL import Image

        image = Image.fromarray(np.ascontiguousarray(image_bgr[..., ::-1]))
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                 {"type": "text", "text": text}]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt", processor_kwargs={"device": self.device}).to(self.device)
        with torch.inference_mode():
            logits = self.model(**inputs, logits_to_keep=1).logits[0, -1].float()
        mass = logits.softmax(-1)[self.letters[:count]]
        total = float(mass.sum())
        return [float(p) / total for p in mass], total
