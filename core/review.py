"""Helpers for pairing a recording with its measurements and saving review stills."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from core.video import LiveSource


def matches_sample(source: Path | LiveSource, digest: str, *, size: int | None = None) -> bool:
    """Recognise an exact copy even if an upload renamed it.

    Calibration, capture clocks and meter readings belong to one particular recording.
    Size can rule out large uploads cheaply but never establishes a match by itself.
    """
    if not isinstance(source, Path) or not source.is_file():
        return False
    if size is not None and source.stat().st_size != size:
        return False
    with source.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def save_image(path: Path, frame: np.ndarray) -> Path:
    """Write an OpenCV still, including to Unicode paths, or fail before reporting success."""
    try:
        ok, encoded = cv2.imencode(path.suffix, frame)
    except cv2.error as exc:
        raise OSError(f"Could not encode {path}") from exc
    if not ok:
        raise OSError(f"Could not encode {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())
    return path
