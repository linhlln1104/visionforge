"""Pinned Dartscribe ONNX models, letterboxing and image-only board calibration."""

import hashlib
import tempfile
from pathlib import Path

import cv2
import numpy as np
import requests
from logic import RINGS

from core.paths import REPO_ROOT, weights_dir

REV = "9e1ca72df0c1bfe1ecdc79903ec302b47482a1f2"
DIGEST = {
    "crossings": "dc80de8266b92cff3d5c67073f46b5d49c45f688e75877c0579ed9a92928945e",
    "orientation": "bf873efef398feb356ea91990767bbee8eb1d3e2d4f2341f304783bc3ea24322",
    "darts": "ddc167227e98365192d8864682704216d52fc1b18614c1e5c5980cd41ee93725",
}
CANON = np.array([[160 / 170, 0.0, 256.0], [0.0, 160 / 170, 256.0], [0.0, 0.0, 1.0]])


def locate(model, install=False):
    target = weights_dir() / "dart-replay" / f"{model}.onnx"
    for source in (target, REPO_ROOT / "outputs/pilot-53/dart-replay/model" / target.name):
        if source.is_file():
            if hashlib.sha256(source.read_bytes()).hexdigest() != DIGEST[model]:
                raise ValueError(f"Invalid SHA-256 for {source}")
            return source
    if not install:
        raise RuntimeError("Run python projects/dart-replay/run.py --prepare-only first.")
    url = f"https://huggingface.co/geforcefan/dartscribe/resolve/{REV}/{target.name}"
    response = requests.get(url, timeout=(15, 90))
    response.raise_for_status()
    data = response.content
    if hashlib.sha256(data).hexdigest() != DIGEST[model]:
        raise ValueError(f"Could not verify {model}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
        f.write(data)
    Path(f.name).replace(target)
    return target


class Engine:
    def __init__(self, device="cpu", install=False):
        if device == "cuda:0":
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("PyTorch cannot access CUDA.")
        import onnxruntime as ort

        provider = "CUDAExecutionProvider" if device == "cuda:0" else "CPUExecutionProvider"
        if provider not in ort.get_available_providers():
            raise RuntimeError(f"{provider} unavailable in this ONNX Runtime environment")
        cfg = ort.SessionOptions()
        cfg.intra_op_num_threads = 4
        cfg.inter_op_num_threads = 1
        self.nets = {}
        for model in DIGEST:
            session = ort.InferenceSession(
                str(locate(model, install)), sess_options=cfg, providers=[provider]
            )
            if session.get_providers()[0] != provider:
                raise RuntimeError(f"Failed to activate {provider} for {model}")
            session.disable_fallback()
            self.nets[model] = session
        self.info = dict(provider=provider, onnxruntime=ort.__version__, model_revision=REV)

    def board(self, frame):
        return calibrate(
            detect(self.nets["crossings"], frame, 960), frame, self.nets["orientation"]
        )

    def tips(self, H, frame):
        if H is None:
            return []
        raw = select(detect(self.nets["darts"], frame, 1280), 4)
        return [tuple(pt) for pt in mapped(H, raw) if np.all(np.isfinite(pt))] if len(raw) else []


def detect(net, image, size):
    h, w = image.shape[:2]
    scale = min(size / h, size / w)
    rw, rh = round(w * scale), round(h * scale)
    x = (size - rw) // 2
    y = (size - rh) // 2
    frame = np.full((size, size, 3), 114, dtype=np.uint8)
    frame[y : y + rh, x : x + rw] = cv2.resize(image, (rw, rh))
    det = infer(net, frame).T
    det = det[det[:, 4:].max(axis=1) >= 0.01].copy()
    det[:, 0] -= x
    det[:, 1] -= y
    det[:, :4] /= scale
    return det


def infer(net, frame):
    data = (
        np.ascontiguousarray(frame[None, :, :, ::-1].transpose(0, 3, 1, 2), dtype=np.float32) / 255
    )
    return net.run(None, {net.get_inputs()[0].name: data})[0][0]


def select(pred, i):
    boxes = pred[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] * 0.5
    ids = cv2.dnn.NMSBoxes(boxes.tolist(), pred[:, i].tolist(), 0.20, 0.4)
    return pred[list(ids), :2].astype(float)


def mapped(H, points):
    return cv2.perspectiveTransform(points[None, :, :], H)[0]


def calibrate(candidates, frame, orientation):
    # Sort the outer crossings clockwise, then fit all rings in the same order.
    bull = select(candidates, 4)
    outer = select(candidates, 5)
    if len(bull) != 1 or len(outer) != 20:
        return None
    x, y = (outer - bull).T
    rays = outer[np.argsort(np.arctan2(x, -y))]
    angles = np.deg2rad(9 + 18 * np.arange(20))
    unit = np.column_stack([np.sin(angles), -np.cos(angles)])
    H, _ = cv2.findHomography(rays, unit * RINGS[0])
    if H is None:
        return None
    src = [bull, rays]
    dst = [np.zeros((1, 2)), unit * RINGS[0]]
    for i, r in enumerate(RINGS[1:], 6):
        raw = select(candidates, i)
        if len(raw):
            world = mapped(H, raw)
            nearest = np.argmax(world @ unit.T, axis=1)
            src.append(raw)
            dst.append(r * unit[nearest])
    H, _ = cv2.findHomography(np.vstack(src), np.vstack(dst))
    if H is None or not np.isfinite(H).all() or np.linalg.cond(H) > 1e12:
        return None
    warped = cv2.warpPerspective(frame, CANON @ H, (512, 512))
    prob = infer(orientation, warped)
    k = np.argmax(prob)
    rotate = np.eye(3)
    rotate[:2] = cv2.getRotationMatrix2D((0, 0), float(k * 18), 1.0)
    if prob[k] < 0.5:
        return None
    return rotate @ H
