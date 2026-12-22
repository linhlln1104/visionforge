"""Run the models once per video and cache every per-frame signal the planner needs.

    python signals.py --device 0                    # all 200 DHF1K clips
    python signals.py --video clip.mp4 --out x.npz  # one video of your own
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
COLUMNS = 64  # horizontal resolution of the motion and saliency profiles
CLIPS = [*range(1, 101), *range(601, 701)]


def hsv_difference(previous: np.ndarray, current: np.ndarray) -> float:
    """Mean absolute HSV change between two thumbnails (the shot-cut signal)."""
    return float(np.abs(current.astype(np.int16) - previous.astype(np.int16)).mean())


def columns(values: np.ndarray) -> np.ndarray:
    """Average a 2-D map over its rows into COLUMNS bins."""
    profile = values.mean(axis=0, keepdims=True)
    return cv2.resize(profile, (COLUMNS, 1), interpolation=cv2.INTER_AREA)[0]


def motion_profile(flow: cv2.DISOpticalFlow, previous: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Per-column optical flow left after removing the camera's median motion."""
    field = flow.calc(previous, gray, None)
    field -= np.median(field.reshape(-1, 2), axis=0)
    magnitude = np.linalg.norm(field, axis=2)
    return columns(np.clip(magnitude - 0.5, 0.0, None))  # sub-pixel flow is noise


def saliency_profile(gray: np.ndarray) -> np.ndarray:
    """Per-column spectral residual saliency (Hou and Zhang, CVPR 2007)."""
    small = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
    spectrum = np.fft.fft2(small)
    log_amplitude = np.log(np.abs(spectrum) + 1e-6).astype(np.float32)
    residual = log_amplitude - cv2.blur(log_amplitude, (3, 3))
    saliency = np.abs(np.fft.ifft2(np.exp(residual + 1j * np.angle(spectrum)))) ** 2
    return columns(cv2.GaussianBlur(saliency.astype(np.float32), (0, 0), 2.5))


class Models:
    """The nano detector and the face detector."""

    def __init__(self, device: str) -> None:
        self.device = device
        self.detector = YOLO(str(CACHE / "weights" / "yolo26n.pt"))
        self.faces = cv2.FaceDetectorYN.create(
            str(CACHE / "weights" / "yunet.onnx"), "", (320, 320), 0.6
        )

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """Rows of x1, y1, x2, y2, confidence, class."""
        result = self.detector.predict(
            frame, imgsz=640, conf=0.2, device=self.device, verbose=False
        )[0]
        return result.boxes.data.cpu().numpy()[:, :6].astype(np.float32)

    def detect_faces(self, frame: np.ndarray) -> np.ndarray:
        """Rows of x1, y1, x2, y2, score."""
        scale = min(1.0, 640 / frame.shape[1])
        image = frame if scale == 1.0 else cv2.resize(frame, None, fx=scale, fy=scale)
        self.faces.setInputSize((image.shape[1], image.shape[0]))
        _, found = self.faces.detect(image)
        if found is None:
            return np.zeros((0, 5), np.float32)
        boxes = np.c_[found[:, :2], found[:, :2] + found[:, 2:4]] / scale
        return np.c_[boxes, found[:, -1]].astype(np.float32)


def analyse(path: Path, models: Models) -> dict[str, np.ndarray]:
    """Decode a video once and collect all signals."""
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    boxes, faces, motion, saliency, change = [], [], [], [], []
    previous_gray = previous_hsv = None
    size = (0, 0)
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        size = (frame.shape[1], frame.shape[0])
        thumb = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV)
        found = models.detect(frame)
        boxes.append(np.c_[np.full(len(found), index), found])
        seen = models.detect_faces(frame)
        faces.append(np.c_[np.full(len(seen), index), seen])
        saliency.append(saliency_profile(gray))
        if previous_gray is None:
            motion.append(np.zeros(COLUMNS, np.float32))
            change.append(0.0)
        else:
            motion.append(motion_profile(flow, previous_gray, gray))
            change.append(hsv_difference(previous_hsv, hsv))
        previous_gray, previous_hsv = gray, hsv
        index += 1
    capture.release()
    if not index:
        raise OSError(f"No frames decoded from {path}")
    return {
        "size": np.array(size),
        "fps": np.array(fps),
        "boxes": np.concatenate(boxes).astype(np.float32),
        "faces": np.concatenate(faces).astype(np.float32),
        "motion": np.stack(motion).astype(np.float32),
        "saliency": np.stack(saliency).astype(np.float32),
        "change": np.array(change, np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--shard", default="0/1", help="i/n: run every n-th clip, to parallelise")
    args = parser.parse_args()
    models = Models(args.device)
    if args.video:
        jobs = [(args.video, args.out or CACHE / "signals" / f"{args.video.stem}.npz")]
    else:
        first, step = (int(v) for v in args.shard.split("/"))
        jobs = [
            (CACHE / "videos" / f"{c:03d}.avi", CACHE / "signals" / f"{c:03d}.npz")
            for c in CLIPS[first::step]
        ]
    for video, out in jobs:
        if out.is_file():
            continue
        if not video.is_file():
            print(f"missing, skipped: {video}")
            continue
        start = time.perf_counter()
        data = analyse(video, models)
        out.parent.mkdir(parents=True, exist_ok=True)
        partial = out.with_suffix(".partial.npz")
        np.savez_compressed(partial, **data)
        partial.replace(out)
        seconds = time.perf_counter() - start
        print(f"{out.stem}: {len(data['change'])} frames in {seconds:.1f} s", flush=True)


if __name__ == "__main__":
    main()
