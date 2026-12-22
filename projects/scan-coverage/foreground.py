"""Prompt SAM 2.1 on each centred object before COLMAP extracts image features."""

import base64
from pathlib import Path

import cv2
import numpy as np

from core.device import select_device
from core.paths import resolve_weights

SHAPE = (124, 220)
CHECKPOINT = "sam2.1_t.pt"


def central_mask(raw):
    """Drop detached islands and avoid SIFT centres near the uncertain boundary."""
    binary = (raw != 0).astype(np.uint8)
    h, w = binary.shape
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    _, labels = cv2.connectedComponents(closed)
    centre = labels[h // 2, w // 2]
    if not centre:
        return np.zeros_like(binary)
    subject = np.uint8(labels == centre) * 255
    return cv2.erode(subject, kernel)


def encode_preview(mask):
    small = cv2.resize(mask, SHAPE[::-1], interpolation=cv2.INTER_NEAREST)
    return base64.b64encode(np.packbits(small > 0)).decode("ascii")


def decode_preview(encoded):
    raw = base64.b64decode(encoded, validate=True)
    if len(raw) * 8 != SHAPE[0] * SHAPE[1]:
        raise ValueError("Invalid foreground preview size")
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8)).reshape(SHAPE).astype(bool)


def choose_mask(model, small, device):
    """A centre click can select one small detail. Retry with spatial context."""
    height, width = small.shape[:2]
    for margins in (None, (0.25, 0.15), (0.10, 0.05)):
        prompt = {}
        if margins is not None:
            dx, dy = round(width * margins[0]), round(height * margins[1])
            prompt["bboxes"] = [dx, dy, width - dx, height - dy]
        result = model.predict(
            small,
            device=device,
            imgsz=768,
            verbose=False,
            points=[[width // 2, height // 2]],
            labels=[1],
            **prompt,
        )[0]
        if result.masks is not None and len(result.masks.data):
            mask = central_mask(result.masks.data[0].cpu().numpy())
            if 0.08 <= np.mean(mask > 0) <= 0.97:
                return mask
    return np.zeros((height, width), np.uint8)


def predict_mask(model, frame, device):
    h, w = frame.shape[:2]
    ratio = 896 / max(h, w)
    width, height = round(w * ratio), round(h * ratio)
    small = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    mask = choose_mask(model, small, device)
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)


def make_masks(files: list[Path], folder: Path, device: str):
    """COLMAP requires e.g. 1.jpg.png for 1.jpg, with black pixels excluded."""
    from ultralytics import SAM

    device = select_device(device)
    model = SAM(str(resolve_weights(CHECKPOINT)))
    folder.mkdir(parents=True, exist_ok=True)
    previews = []
    for path in files:
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Cannot read {path.name}")
        mask = predict_mask(model, frame, device)
        if not cv2.imwrite(str(folder / (path.name + ".png")), mask):
            raise OSError(f"Cannot save mask for {path.name}")
        previews.append(encode_preview(mask))
    return dict(model=CHECKPOINT, device=device, masks=previews)
