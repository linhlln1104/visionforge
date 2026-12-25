"""What a person looks like, as numbers: crops in, unit vectors out.

The encoder is ``yolo26n-reid.onnx``, Ultralytics' nano re-identification model, downloaded on
first use into ``weights/`` and run on ONNX Runtime. It was trained on MSMT17, a dataset for
academic research only: see the licence notes in README.md.

``reid-linking`` owns the full story (why not Ultralytics' own wrapper, which input size, how
well it separates people); this is the part of its ``reid_model.py`` the queue manager needs,
copied because projects do not import each other.
"""

from __future__ import annotations

from typing import Protocol

import cv2
import numpy as np

from core.paths import resolve_weights

FILL = 114  # grey painted over whatever is not the person


class Encoder(Protocol):
    def __call__(self, crops: list[np.ndarray]) -> np.ndarray:
        """BGR crops -> ``(n, d)`` vectors of any length."""


def window(box: np.ndarray, frame: np.ndarray) -> tuple[slice, slice]:
    """Rows and columns of a box widened by 2 % and 10 pixels, inside the frame."""
    x0, y0, x1, y1 = (float(v) for v in box)
    grow_x, grow_y = (x1 - x0) * 0.01 + 5, (y1 - y0) * 0.01 + 5
    height, width = frame.shape[:2]
    return (slice(int(max(0, y0 - grow_y)), int(min(height, y1 + grow_y))),
            slice(int(max(0, x0 - grow_x)), int(min(width, x1 + grow_x))))


def person_crop(frame: np.ndarray, box: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """The person on a grey ground: their mask keeps the neighbours out of the picture."""
    part = window(box, frame)
    crop = frame[part].copy()
    if mask is not None:
        crop[~mask[part]] = FILL
    return crop


class ReidEncoder:
    """The ONNX model on the CPU, 224 x 224, a batch at a time."""

    size = 224

    def __init__(self, weights: str) -> None:
        import onnxruntime

        path = resolve_weights(weights)
        if not path.exists():
            from ultralytics.utils.downloads import attempt_download_asset

            attempt_download_asset(path)
        if not path.is_file():
            raise FileNotFoundError(f"Appearance model {weights!r} not found and could not be "
                                    f"downloaded to {path}.")
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 4
        # Idle threads sleep: by default they spin between two calls and keep every core busy.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = onnxruntime.InferenceSession(str(path), options,
                                                    providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, crops: list[np.ndarray]) -> np.ndarray:
        batch = [cv2.resize(crop[..., ::-1].astype(np.float32) / 255, (self.size, self.size))
                 for crop in crops]
        return self.session.run(None, {self.input_name: np.stack(batch).transpose(0, 3, 1, 2)})[0]
