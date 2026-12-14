"""ResNet-3D (Kinetics-400) from Qualcomm AI Hub, run with ONNX Runtime on the CPU.

The release zip (``core.qaihub.fetch("resnet_3d")``) holds ``resnet_3d.onnx`` with its
weights and ``labels.txt``. The network takes ``video``, shaped ``(1, 3, 16, 112, 112)``, RGB
in 0-1, and returns ``class_probs`` ``(1, 400)``: the mean/std normalisation and the softmax
are inside the graph (``KineticsClassifier`` in ``src/qai_hub_models/models/templates/
video_classifier/model.py`` of ``github.com/qualcomm/ai-hub-models``; ``metadata.json`` in the
zip says the same). The pipeline only needs :class:`ActionClassifier`'s two members, so tests
pass a fake instead.
"""

from __future__ import annotations

import time

import numpy as np
from logic import to_model_input

from core import qaihub

SLUG = "resnet_3d"
FRAMES = 16
SIZE = 112


class ActionClassifier:
    """Kinetics-400 probabilities for a ``(16, 112, 112, 3)`` uint8 BGR clip."""

    name = f"{SLUG} ({qaihub.DEFAULT_VERSION}, Qualcomm AI Hub, ONNX Runtime CPU)"

    def __init__(self, threads: int | None = None) -> None:
        folder = qaihub.fetch(SLUG)
        self.session = qaihub.session(qaihub.find_part(folder, SLUG), device="cpu",
                                      threads=threads)
        with open(qaihub.find_file(folder, "labels.txt"), encoding="utf-8") as handle:
            self.labels = [line.strip() for line in handle if line.strip()]
        if len(self.labels) != 400:
            raise ValueError(f"expected 400 Kinetics labels, found {len(self.labels)}")
        self.input_name = self.session.get_inputs()[0].name
        self.seconds = 0.0
        self.calls = 0

    def predict(self, clip_bgr: np.ndarray) -> np.ndarray:
        if clip_bgr.shape != (FRAMES, SIZE, SIZE, 3):
            raise ValueError(f"expected a ({FRAMES}, {SIZE}, {SIZE}, 3) clip, "
                             f"got {clip_bgr.shape}")
        started = time.perf_counter()
        probabilities = self.session.run(None, {self.input_name: to_model_input(clip_bgr)})[0][0]
        self.seconds += time.perf_counter() - started
        self.calls += 1
        return probabilities
