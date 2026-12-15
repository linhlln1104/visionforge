"""PatchCore (Roth et al., CVPR 2022) with torch and torchvision only: learn "good" from good parts.

Teaching: every good image goes through an ImageNet ResNet up to ``layer3``; the ``layer2``
and ``layer3`` feature maps, each averaged over its 3 x 3 neighbourhood and brought to the
``layer2`` grid (stride 8), give one 384-number descriptor per patch (resnet18). All patches
of all good images form the memory bank, thinned to ``coreset_ratio`` of them by greedy
k-centre selection (the patches that cover the variety of the good parts best).

Inspecting: each patch of a new part gets the distance to its nearest neighbour in the bank.
A large distance means "nothing like this was in any good part". The part's score is the
largest distance inside the product mask (see :func:`logic.product_mask`): the candles, not
the cloth around them.

The ImageNet weights are torchvision's, downloaded once into ``weights/torchvision/`` from
``download.pytorch.org`` and checked against a pinned SHA-256 (:func:`backbone_weights`).
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812 - the usual torch alias
from logic import PartScore, heat_map, masked_peak, product_mask

from core.device import select_device
from core.paths import weights_dir

USER_AGENT = "visionforge-model-download/1.0"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@dataclass(frozen=True)
class WeightsFile:
    file: str
    sha256: str
    mb: float

    @property
    def url(self) -> str:
        return f"https://download.pytorch.org/models/{self.file}"


#: torchvision's ImageNet checkpoints (``IMAGENET1K_V1``); the hash was checked when first
#: downloaded and matches the prefix torchvision puts in the file name.
BACKBONES: dict[str, WeightsFile] = {
    "resnet18": WeightsFile(
        "resnet18-f37072fd.pth",
        "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec", 46.8),
    "wide_resnet50_2": WeightsFile(
        "wide_resnet50_2-95faca4d.pth",
        "95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8", 138.2),
}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def backbone_weights(name: str) -> Path:
    """Path of the checked ImageNet checkpoint of ``name``, downloading it on first use.

    The download goes to a temporary file next to the target, is checked against the pinned
    SHA-256 and only then renamed into place, so a broken download never becomes a file that
    later runs trust.
    """
    if name not in BACKBONES:
        raise ValueError(f"unknown backbone {name!r}: choose from {sorted(BACKBONES)}")
    spec = BACKBONES[name]
    folder = weights_dir() / "torchvision"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / spec.file
    if target.exists():
        return target
    print(f"Downloading {spec.file} ({spec.mb:.0f} MB, ImageNet weights of torchvision), "
          f"once, into {folder}")
    handle, temp = tempfile.mkstemp(dir=folder, suffix=".part")
    os.close(handle)
    temp_path = Path(temp)
    try:
        request = urllib.request.Request(spec.url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as response, \
                open(temp_path, "wb") as out:
            while block := response.read(1 << 20):
                out.write(block)
        if sha256_of(temp_path) != spec.sha256:
            raise ValueError(f"Checksum mismatch for {spec.url}; the download was discarded.")
        os.replace(temp_path, target)
    except OSError as error:
        raise FileNotFoundError(
            f"Could not download {spec.url}: {error}. Download it by hand and save it as "
            f"{target} (SHA-256 {spec.sha256}).") from error
    finally:
        temp_path.unlink(missing_ok=True)
    return target


class Backbone(torch.nn.Module):
    """An ImageNet ResNet cut after ``layer3``; returns the ``layer2`` and ``layer3`` maps."""

    def __init__(self, name: str) -> None:
        super().__init__()
        import torchvision

        net = getattr(torchvision.models, name)(weights=None)
        state = torch.load(backbone_weights(name), map_location="cpu", weights_only=True)
        net.load_state_dict(state)
        self.stem = torch.nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2, self.layer3 = net.layer2, net.layer3

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f2 = self.layer2(self.stem(x))
        return f2, self.layer3(f2)


def greedy_coreset(features: torch.Tensor, n: int, *, projection: int = 128,
                   seed: int = 0) -> torch.Tensor:
    """Indices of ``n`` rows chosen by greedy k-centre selection (on a random projection to
    ``projection`` dimensions, as in the paper): each pick is the row farthest from all
    rows picked so far."""
    if n >= len(features):
        return torch.arange(len(features), device=features.device)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    matrix = torch.randn(features.shape[1], projection, generator=generator)
    z = features @ matrix.to(features.device, features.dtype)
    squared = (z * z).sum(1)

    def distance2(index: int) -> torch.Tensor:  # squared distance of every row to one row
        return (squared - 2 * (z @ z[index]) + squared[index]).clamp_min_(0)

    first = int(torch.randint(len(z), (1,), generator=generator))
    picked = torch.empty(n, dtype=torch.long)
    picked[0] = first
    nearest = distance2(first)
    for i in range(1, n):
        index = int(torch.argmax(nearest))
        picked[i] = index
        nearest = torch.minimum(nearest, distance2(index))
    return picked.to(features.device)


class PatchCore:
    """Memory bank of good patches and the nearest-neighbour distance of new ones.

    Args:
        backbone: ``resnet18`` (default) or ``wide_resnet50_2``.
        input_size: ``(width, height)`` every image is resized to before the network.
        device: ``auto``, ``cpu``, ``cuda:0`` ...
        coreset_ratio: fraction of the good patches kept in the bank.
        mask_gray, mask_grow, mask_min_blob: product mask (see :func:`logic.product_mask`);
            ``mask_gray`` 0 = no mask.
        blur_sigma: smoothing of the heat map, in pixels of ``input_size``.
    """

    def __init__(self, backbone: str = "resnet18", input_size: tuple[int, int] = (512, 464),
                 device: str = "auto", coreset_ratio: float = 0.01, seed: int = 0,
                 mask_gray: int = 120, mask_grow: int = 0, mask_min_blob: float = 0.005,
                 blur_sigma: float = 4.0) -> None:
        self.backbone = backbone
        self.device = select_device(device)
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.coreset_ratio = coreset_ratio
        self.seed = seed
        self.mask_gray, self.mask_grow, self.mask_min_blob = mask_gray, mask_grow, mask_min_blob
        self.blur_sigma = blur_sigma
        self.net = Backbone(backbone).eval().to(self.device)
        self.bank: torch.Tensor | None = None
        self.patches_seen = 0

    # -- features -------------------------------------------------------------------------

    def _resize(self, image: np.ndarray) -> np.ndarray:
        return cv2.resize(image, self.input_size, interpolation=cv2.INTER_AREA)

    @torch.no_grad()
    def embed(self, images: list[np.ndarray]) -> torch.Tensor:
        """``(B, h, w, C)`` patch descriptors of BGR images (any size) at stride 8."""
        batch = np.stack([self._resize(image)[:, :, ::-1] for image in images])
        x = torch.from_numpy(batch.copy()).permute(0, 3, 1, 2).float() / 255.0
        x = ((x - MEAN) / STD).to(self.device)
        f2, f3 = self.net(x)
        f2 = F.avg_pool2d(f2, 3, 1, 1)
        f3 = F.avg_pool2d(f3, 3, 1, 1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f2, f3], 1).permute(0, 2, 3, 1).contiguous()

    # -- teaching -------------------------------------------------------------------------

    def teach(self, good: list[np.ndarray], batch: int = 8) -> PatchCore:
        """Build the memory bank from good images."""
        if not good:
            raise ValueError("teaching needs at least one good image")
        chunks = []
        for i in range(0, len(good), batch):
            features = self.embed(good[i:i + batch])
            chunks.append(features.reshape(-1, features.shape[-1]))
        features = torch.cat(chunks)
        keep = max(1, round(len(features) * self.coreset_ratio))
        self.bank = features[greedy_coreset(features, keep, seed=self.seed)].contiguous()
        self.patches_seen = len(features)
        return self

    def load_bank(self, bank: torch.Tensor, patches_seen: int = 0) -> PatchCore:
        self.bank = bank.to(self.device).contiguous()
        self.patches_seen = patches_seen
        return self

    # -- inspecting -----------------------------------------------------------------------

    @torch.no_grad()
    def patch_maps(self, images: list[np.ndarray], chunk: int = 8192) -> np.ndarray:
        """``(B, h, w)`` nearest-neighbour distance of every patch to the memory bank."""
        if self.bank is None:
            raise RuntimeError("teach() or load_bank() first")
        features = self.embed(images)
        b, h, w, c = features.shape
        flat = features.reshape(-1, c)
        out = torch.empty(len(flat), device=self.device)
        for i in range(0, len(flat), chunk):
            out[i:i + chunk] = torch.cdist(flat[i:i + chunk], self.bank).min(1).values
        return out.reshape(b, h, w).cpu().numpy()

    def masks(self, images: list[np.ndarray], grid: tuple[int, int]) -> list[np.ndarray]:
        return [product_mask(self._resize(image), grid, self.mask_gray, self.mask_grow,
                             self.mask_min_blob) for image in images]

    def score(self, images: list[np.ndarray]) -> list[PartScore]:
        """Score, heat map (at the image's size) and peak position of each image."""
        maps = self.patch_maps(images)
        results = []
        for image, patch_map, mask in zip(images, maps, self.masks(images, maps.shape[1:]),
                                          strict=True):
            height, width = image.shape[:2]
            heat = heat_map(patch_map, (width, height),
                            self.blur_sigma * width / self.input_size[0])
            score, peak = masked_peak(patch_map, mask, heat)
            results.append(PartScore(score, heat, peak))
        return results

    def scores(self, images: list[np.ndarray], batch: int = 8) -> np.ndarray:
        """Only the scores, in batches (calibration, evaluation)."""
        out = []
        for i in range(0, len(images), batch):
            out += [result.score for result in self.score(images[i:i + batch])]
        return np.asarray(out, dtype=float)
