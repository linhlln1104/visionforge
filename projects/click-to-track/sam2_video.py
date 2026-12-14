"""SAM 2.1 video object tracking, driven one frame at a time.

Ultralytics' ``SAM2VideoPredictor`` is built to own the whole video: ``predictor(source=path,
stream=True, bboxes=...)`` opens the file itself and yields one result per frame. The projects
of this repository get their frames from ``core.runner`` instead (files, webcams and streams
alike), so this wrapper feeds the predictor those frames itself and keeps its memory between
calls. Per frame it does what ``BasePredictor.stream_inference`` does - ``preprocess`` ->
``inference`` -> ``postprocess`` - with a stand-in for the predictor's dataset, which the
video predictor reads only for the current frame number.

Prompts (Ultralytics 8.4, ``ultralytics/models/sam/predict.py``):

* every object is added on the first frame with ``add_new_prompts(obj_id, points, labels)``;
  a box becomes two corner points with labels 2 and 3 (``SAM2Predictor._prepare_prompts``),
  include / exclude clicks are points with labels 1 / 0;
* a **correction** re-prompts one object on a later frame. That frame is tracked first, as
  usual, and the new prompt is then added on top of it (SAM 2's interactive refinement): the
  frame becomes a conditioning frame for the corrected object, and the other objects keep the
  masks they had. Adding the prompt *before* tracking the frame would make it a fresh start
  with every other object marked absent on it - in memory for the rest of the video.

A lost object has an empty mask (the predictor drops it from its result); the masks of the
objects never overlap.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from logic import PixelPrompt

from core.config import ModelConfig
from core.device import select_device
from core.paths import resolve_weights

LIVE_FRAMES = 10**9
"""Stands in for the frame count of a live source (SAM 2 only uses it as an upper bound)."""


def check_model_config(config: ModelConfig) -> None:
    """Refuse settings this model does not use, rather than silently ignore them."""
    if config.backend != "sam2-video":
        raise ValueError(f"click-to-track runs SAM 2 (model.backend: sam2-video), "
                         f"got {config.backend!r}")
    if config.options or config.classes:
        raise ValueError("model.options and model.classes do not apply to SAM 2: the objects "
                         "are the ones you prompt")
    name = str(config.weights).lower()
    if "sam2" not in name or not name.endswith(".pt"):
        raise ValueError(f"{config.weights!r} is not a SAM 2 checkpoint (expected a name such as "
                         "sam2.1_t.pt, sam2.1_s.pt, sam2.1_b.pt or sam2.1_l.pt)")
    if config.imgsz % 64:
        raise ValueError(f"model.imgsz must be a multiple of 64 for SAM 2, got {config.imgsz}")


class Sam2Video:
    """SAM 2.1 (``sam2.1_t.pt`` ...) following prompted objects through a video.

    Call :meth:`start` with the objects' prompts before the first frame of a video, then
    :meth:`step` once per frame, in order. ``step`` returns one boolean mask per object.
    """

    def __init__(self, config: ModelConfig) -> None:
        check_model_config(config)
        from ultralytics.models.sam import SAM2VideoPredictor  # heavy; unused by the tests

        self.config = config
        self.device = select_device(config.device)
        size = int(config.imgsz)
        self._predictor = SAM2VideoPredictor(overrides={
            "model": str(resolve_weights(config.weights)), "imgsz": size,
            "conf": 0.5, "device": self.device, "save": False, "verbose": False})
        predictor = self._predictor
        predictor.setup_model(verbose=False)  # builds the model (downloads it the first time)
        # What SAM2Predictor.setup_source does for a source, without opening one.
        predictor.imgsz = [size, size]
        predictor.model.set_imgsz(predictor.imgsz)
        predictor._bb_feat_sizes = [[int(x / (predictor.stride * i)) for x in predictor.imgsz]
                                    for i in (1 / 4, 1 / 2, 1)]
        self._objects: list[PixelPrompt] = []
        self._count = 0

    def start(self, objects: list[PixelPrompt], num_frames: int | None) -> None:
        """Forget the previous video; ``objects`` are prompted on the next frame given."""
        if not objects:
            raise ValueError("Prompt at least one object.")
        predictor = self._predictor
        predictor.inference_state = predictor._init_state(num_frames or LIVE_FRAMES)
        predictor.dataset = SimpleNamespace(frame=0, frames=num_frames or LIVE_FRAMES,
                                            mode="video")
        self._objects = list(objects)
        self._count = 0

    def step(self, frame: np.ndarray,
             corrections: list[tuple[int, PixelPrompt]] = ()) -> np.ndarray:
        """Masks of every object on ``frame`` (BGR), as an ``(objects, H, W)`` bool array.

        ``corrections`` re-prompt objects (by index) on this frame.
        """
        import torch

        predictor = self._predictor
        with torch.inference_mode():
            index = self._count
            self._count += 1
            predictor.batch = ([""], [frame], [""])  # read by src_shape and postprocess
            predictor.dataset.frame = index
            image = predictor.preprocess([frame])
            predictor.inference_state["im"] = image
            if index == 0:
                for obj_id, prompt in enumerate(self._objects):
                    self._add(obj_id, prompt, image, index)
            preds = predictor.inference(image)
            if corrections:
                for obj_id, prompt in corrections:
                    self._add(int(obj_id), prompt, image, index)
                predictor.propagate_in_video_preflight()
                out = predictor.inference_state["output_dict"]["cond_frame_outputs"][index]
                masks = out["pred_masks"].flatten(0, 1)
                preds = (masks, (masks > predictor.model.mask_threshold).flatten(1).any(1)
                         .to(masks.dtype))
            result = predictor.postprocess(preds, image, [frame])[0]
        height, width = frame.shape[:2]
        output = np.zeros((len(self._objects), height, width), dtype=bool)
        if result.masks is not None:
            data = result.masks.data.cpu().numpy().astype(bool)
            for mask, obj in zip(data, result.boxes.cls.cpu().numpy().astype(int), strict=True):
                output[obj] = mask
        return output

    def _add(self, obj_id: int, prompt: PixelPrompt, image, index: int) -> None:
        if not 0 <= obj_id < len(self._objects):
            raise ValueError(f"No object {obj_id + 1} to correct (there are "
                             f"{len(self._objects)})")
        predictor = self._predictor
        bboxes = None if prompt.box is None else np.asarray([prompt.box], dtype=np.float32)
        points = labels = None
        if prompt.points:
            points = np.asarray([prompt.points], dtype=np.float32)  # (1, P, 2): one object
            labels = np.asarray([prompt.labels], dtype=np.int32)
        points, labels, _ = predictor._prepare_prompts(image.shape[2:], predictor.src_shape,
                                                       bboxes=bboxes, points=points,
                                                       labels=labels)
        predictor.add_new_prompts(obj_id=obj_id, points=points, labels=labels, frame_idx=index)
