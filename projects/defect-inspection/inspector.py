"""The taught inspector: a PatchCore memory bank, the part size it was taught at and the
threshold set on held-out good parts. Taught banks are cached on disk.

Calibration is cross-validated: the good images are dealt into ``folds`` groups; for each
group a bank taught on the others scores it. Every good image so gets one score from a bank
that never saw it, and the threshold (the highest of them x margin) rests on all the good
images, not on a few set aside. The bank used for inspecting is then taught on all of them.

Anything with ``part_size``, ``trim``, ``threshold``, ``device``, ``info`` and
``score(crop) -> logic.PartScore`` can stand in for :class:`Inspector` (the tests use a fake).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from logic import PartScore, calibrated_threshold, calibration_folds, calibration_outlier, trimmed
from patchcore import PatchCore

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CACHE_VERSION = 2


@dataclass(frozen=True)
class TeachSettings:
    backbone: str = "resnet18"
    input_size: tuple[int, int] = (512, 464)
    coreset_ratio: float = 0.01
    seed: int = 0
    mask_gray: int = 120
    mask_grow: int = 0
    mask_min_blob: float = 0.005
    blur_sigma: float = 4.0
    folds: int = 5
    trim: int = 6
    part_size: tuple[int, int] | None = None


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def read_images(paths: Sequence[Path]) -> list[tuple[str, np.ndarray]]:
    out = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot read the image {Path(path).name}")
        out.append((Path(path).name, image))
    return out


def cache_key(named: Sequence[tuple[str, np.ndarray]], settings: TeachSettings) -> str:
    """Hash of the good images (pixels, in name order) and every setting that changes the
    bank or the calibration scores."""
    digest = hashlib.sha256(f"v{CACHE_VERSION}".encode())
    fields = {k: v for k, v in settings.__dict__.items() if k != "blur_sigma"}
    digest.update(json.dumps(fields, sort_keys=True, default=list).encode())
    for name, image in sorted(named, key=lambda item: item[0]):
        digest.update(name.encode())
        digest.update(str(image.shape).encode())
        digest.update(np.ascontiguousarray(image).tobytes())
    return digest.hexdigest()[:16]


class Inspector:
    """Scores cropped parts against what good parts look like."""

    def __init__(self, model, part_size: tuple[int, int], trim: int,
                 calibration_scores: Sequence[float], info: dict) -> None:
        self.model = model
        self.part_size = (int(part_size[0]), int(part_size[1]))
        self.trim = int(trim)
        self.calibration_scores = [float(s) for s in calibration_scores]
        self.threshold = calibrated_threshold(self.calibration_scores)
        self.info = info

    @property
    def device(self) -> str:
        return self.model.device

    def set_threshold(self, margin: float = 1.0, fixed: float | None = None) -> float:
        self.threshold = calibrated_threshold(self.calibration_scores, margin, fixed)
        self.info["threshold"] = round(self.threshold, 4)
        self.info["threshold_rule"] = f"fixed {fixed:g}" if fixed is not None else \
            f"highest of {len(self.calibration_scores)} good parts, each held out once, " \
            f"x {margin:g}"
        return self.threshold

    def score(self, crop: np.ndarray) -> PartScore:
        return self.model.score([crop])[0]

    @classmethod
    def teach(cls, named: Sequence[tuple[str, np.ndarray]], settings: TeachSettings, *,
              device: str = "auto", cache_dir: Path | None = None,
              log=print) -> Inspector:
        """Teach from good images (``(name, BGR image)``), or load the cached bank.

        The images are scaled to ``settings.part_size`` (default: the first image's size),
        trimmed like the crops, and dealt into ``settings.folds`` groups for the threshold
        (:func:`logic.calibration_folds`); the bank is then taught on all of them.
        """
        if not named:
            raise ValueError("no good images to teach from")
        part_size = settings.part_size or (named[0][1].shape[1], named[0][1].shape[0])
        part_size = (int(part_size[0]), int(part_size[1]))
        settings = TeachSettings(**{**settings.__dict__, "part_size": part_size})
        images = {name: trimmed(_fit(image, part_size), settings.trim) for name, image in named}
        if len(images) != len(named):
            raise ValueError("two good images have the same file name")
        folds = calibration_folds(list(images), settings.folds)
        model = PatchCore(settings.backbone, settings.input_size, device,
                          settings.coreset_ratio, settings.seed, settings.mask_gray,
                          settings.mask_grow, settings.mask_min_blob, settings.blur_sigma)
        key = cache_key(named, settings)
        cache = Path(cache_dir) / f"bank_{key}.pt" if cache_dir is not None else None
        started = time.perf_counter()
        if cache is not None and cache.exists():
            stored = torch.load(cache, map_location="cpu", weights_only=True)
            model.load_bank(stored["bank"], int(stored["patches_seen"]))
            scored = dict(zip(stored["calibration"], stored["calibration_scores"], strict=True))
            source = f"cached ({cache.name})"
        else:
            scored = {}
            for held_out in folds:     # a bank without this fold, only to score the fold
                skip = set(held_out)
                model.teach([images[n] for n in sorted(images) if n not in skip])
                scored.update(zip(held_out, model.scores([images[n] for n in held_out])
                                  .tolist(), strict=True))
            model.teach([images[n] for n in sorted(images)])    # the bank that inspects
            source = "taught now"
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                temp = cache.with_suffix(".tmp")
                torch.save({"bank": model.bank.cpu(), "patches_seen": model.patches_seen,
                            "calibration": sorted(scored),
                            "calibration_scores": [scored[n] for n in sorted(scored)]}, temp)
                os.replace(temp, cache)
        seconds = time.perf_counter() - started
        names = sorted(scored)
        calibration = [float(scored[n]) for n in names]
        info = {
            "backbone": settings.backbone, "input_size": list(settings.input_size),
            "device": model.device, "part_size": list(part_size), "trim_px": settings.trim,
            "teach_images": len(images), "calibration_folds": len(folds),
            "calibration_images": len(names),
            "bank_patches": int(model.bank.shape[0]), "bank_dim": int(model.bank.shape[1]),
            "patches_seen": int(model.patches_seen), "coreset_ratio": settings.coreset_ratio,
            "memory_bank": source, "teach_s": round(seconds, 2),
            "calibration_scores": dict(zip(names, [round(s, 4) for s in calibration],
                                           strict=True)),
            "product_mask": {"min_gray": settings.mask_gray, "grow_px": settings.mask_grow,
                             "min_blob": settings.mask_min_blob},
        }
        outlier = calibration_outlier(calibration)
        info["calibration_outlier"] = None if outlier is None else names[outlier]
        log(f"teach   {len(images)} good images, each scored once by a bank taught without it "
            f"({len(folds)} folds); bank {info['bank_patches']} x {info['bank_dim']} {source} "
            f"in {seconds:.1f}s")
        if outlier is not None:
            ranked = sorted(calibration)
            log(f"note    the threshold is set by one good image, {names[outlier]} "
                f"({ranked[-1]:.2f}; the next is {ranked[-2]:.2f}): check that it is a good "
                "part, or lower the threshold with --margin / --threshold")
        return cls(model, part_size, settings.trim, calibration, info)


def _fit(image: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    if (image.shape[1], image.shape[0]) == tuple(size_wh):
        return image
    return cv2.resize(image, size_wh, interpolation=cv2.INTER_AREA)
