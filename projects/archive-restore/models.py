"""The two ONNX networks of archive-restore, from Qualcomm AI Hub through ``core.qaihub``.

* ``ddcolor`` - DDColor (tiny, ``ddcolor_paper_tiny``): a grey 256 x 256 picture in, the
  chroma ``a, b`` of CIE Lab out. Pre- and post-processing from
  ``qai_hub_models/models/ddcolor/app.py`` (see :mod:`logic` ``model_input`` / ``compose``).
* ``real_esrgan_general_x4v3`` - Real-ESRGAN general x4v3: 128 x 128 RGB in [0, 1] in,
  512 x 512 out. Pre- and post-processing from
  ``qai_hub_models/models/templates/super_resolution/app.py`` (``SuperResolutionApp``: RGB,
  scale to [0, 1], run, clip and scale back); tiling from :func:`logic.tile_upscale`.

Both run on the CPU with ONNX Runtime. The pipeline takes any object with the same methods,
so the tests pass in fakes and never load a network.
"""

from __future__ import annotations

import cv2
import numpy as np
from logic import model_input, tile_upscale

from core import qaihub

COLOUR_SLUG = "ddcolor"
UPSCALE_SLUG = "real_esrgan_general_x4v3"


class Colouriser:
    """DDColor: ``predict(bgr) -> ab`` (256 x 256 x 2, float32, Lab units)."""

    def __init__(self, slug: str = COLOUR_SLUG, session=None) -> None:
        self.slug = slug
        self.session = session or qaihub.load(slug, device="cpu")
        self.input_name = self.session.get_inputs()[0].name
        self.calls = 0

    def predict(self, bgr: np.ndarray) -> np.ndarray:
        self.calls += 1
        out = self.session.run(None, {self.input_name: model_input(bgr)})[0]
        return np.ascontiguousarray(out[0].transpose(1, 2, 0), dtype=np.float32)


class Upscaler:
    """Real-ESRGAN general x4v3: ``upscale(bgr) -> bgr`` four times larger, in tiles."""

    scale = 4

    def __init__(self, slug: str = UPSCALE_SLUG, session=None) -> None:
        self.slug = slug
        self.session = session or qaihub.load(slug, device="cpu")
        self.input_name = self.session.get_inputs()[0].name
        self.tile = int(self.session.get_inputs()[0].shape[-1])

    def _run(self, tile_rgb: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(tile_rgb.transpose(2, 0, 1)[None], dtype=np.float32)
        return self.session.run(None, {self.input_name: x})[0][0].transpose(1, 2, 0)

    def upscale(self, bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        out = tile_upscale(rgb, self._run, tile=self.tile, scale=self.scale)
        out = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
        return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
