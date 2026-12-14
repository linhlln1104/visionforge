"""Keypoint extractors and matchers: SuperPoint (Qualcomm AI Hub ONNX) and OpenCV SIFT / ORB.

Each extractor turns a list of BGR frames into :class:`Features` - keypoints in the frame's
own pixels plus descriptors - and matches two of them into point pairs. The pipeline only
uses this interface, so tests pass a fake.

SuperPoint
    ``core.qaihub.load("superpoint")``: Qualcomm AI Hub's ONNX export of rpautrat's
    SuperPoint (``superpoint_v6_from_tf.pth``, MIT), on the CPU. The network takes two images
    at once (``image_a``, ``image_b``: RGB, 1x3x480x640, values 0-1) and returns, per image,
    the dense score map ``scores_*`` (1x480x640) and the dense descriptor map
    ``descriptors_*`` (1x256x60x80). Frames are therefore processed in pairs. Pre-processing
    follows ``qai_hub_models/models/superpoint/app.py`` (resize the whole frame to 640x480 -
    not keeping the aspect ratio - RGB, 0-1); post-processing is :func:`logic.extract_keypoints`;
    matching is mutual nearest neighbour, as upstream's ``match_descriptors``. LightGlue, the
    learned matcher Qualcomm also publishes, is not used: with this SuperPoint it found no
    match at all on grass in the feasibility tests.
SIFT / ORB
    OpenCV, on the frame resized to ``width`` pixels wide (640 by default, the width
    SuperPoint sees), matched with Lowe's ratio test (0.8).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from logic import extract_keypoints, mutual_nearest

NET_W, NET_H = 640, 480


@dataclass
class Features:
    keypoints: np.ndarray
    """``(N, 2)`` x, y in the frame's own pixels."""
    descriptors: np.ndarray
    """``(N, D)``: float for SuperPoint and SIFT, uint8 for ORB."""


def _rescale(points: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """Pixel centres of a resized image back to the original: ``(x + 0.5) * s - 0.5``."""
    return np.stack([(points[:, 0] + 0.5) * sx - 0.5, (points[:, 1] + 0.5) * sy - 0.5],
                    axis=1).astype(np.float32) if len(points) else points.reshape(0, 2)


class SuperPointExtractor:
    """SuperPoint from Qualcomm AI Hub (ONNX, CPU) with mutual-nearest-neighbour matching."""

    name = "superpoint"
    batch = 2

    def __init__(self, session=None, *, top_k: int = 1000, threshold: float = 0.001,
                 nms_radius: int = 4, border: int = 4, threads: int | None = None) -> None:
        if session is None:
            from core import qaihub

            session = qaihub.load("superpoint", device="cpu", threads=threads)
        self.session = session
        self.top_k, self.threshold = top_k, threshold
        self.nms_radius, self.border = nms_radius, border

    @staticmethod
    def preprocess(frame: np.ndarray) -> np.ndarray:
        """BGR frame -> 1x3x480x640 RGB float in 0-1 (INTER_AREA: an anti-aliased shrink, as
        PIL's bilinear resize upstream)."""
        small = cv2.resize(frame, (NET_W, NET_H), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        return (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]

    def extract(self, frames: list[np.ndarray]) -> list[Features]:
        out: list[Features] = []
        for i in range(0, len(frames), 2):
            pair = frames[i:i + 2]
            inputs = [self.preprocess(f) for f in pair]
            scores_a, desc_a, scores_b, desc_b = self.session.run(
                ["scores_a", "descriptors_a", "scores_b", "descriptors_b"],
                {"image_a": inputs[0], "image_b": inputs[-1]})
            outputs = [(scores_a, desc_a), (scores_b, desc_b)][:len(pair)]
            for frame, (scores, dense) in zip(pair, outputs, strict=True):
                keypoints, _, descriptors = extract_keypoints(
                    scores[0].copy(), dense[0], threshold=self.threshold, top_k=self.top_k,
                    nms_radius=self.nms_radius, border=self.border)
                height, width = frame.shape[:2]
                out.append(Features(_rescale(keypoints, width / NET_W, height / NET_H),
                                    descriptors))
        return out

    def match(self, a: Features, b: Features) -> tuple[np.ndarray, np.ndarray]:
        pairs = mutual_nearest(a.descriptors, b.descriptors)
        return a.keypoints[pairs[:, 0]], b.keypoints[pairs[:, 1]]


class OpenCVExtractor:
    """SIFT or ORB from OpenCV on the frame resized to ``width``, ratio-test matching."""

    batch = 1

    def __init__(self, kind: str = "sift", width: int = 640, ratio: float = 0.8,
                 orb_features: int = 3000) -> None:
        if kind not in ("sift", "orb"):
            raise ValueError(f"unknown OpenCV extractor {kind!r} (sift or orb)")
        self.name = kind
        self.width, self.ratio = width, ratio
        if kind == "sift":
            self.detector = cv2.SIFT_create()
            self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        else:
            self.detector = cv2.ORB_create(nfeatures=orb_features)
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def extract(self, frames: list[np.ndarray]) -> list[Features]:
        out = []
        for frame in frames:
            height, width = frame.shape[:2]
            factor = self.width / width if self.width and self.width < width else 1.0
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if factor != 1.0:
                grey = cv2.resize(grey, (round(width * factor), round(height * factor)),
                                  interpolation=cv2.INTER_AREA)
            keypoints, descriptors = self.detector.detectAndCompute(grey, None)
            points = np.array([k.pt for k in keypoints], np.float32).reshape(-1, 2)
            if descriptors is None:
                descriptors = np.zeros((0, 128 if self.name == "sift" else 32),
                                       np.float32 if self.name == "sift" else np.uint8)
            out.append(Features(_rescale(points, 1 / factor, 1 / factor), descriptors))
        return out

    def match(self, a: Features, b: Features) -> tuple[np.ndarray, np.ndarray]:
        empty = np.zeros((0, 2), np.float32)
        if len(a.descriptors) < 2 or len(b.descriptors) < 2:
            return empty, empty
        knn = self.matcher.knnMatch(a.descriptors, b.descriptors, k=2)
        good = [m[0] for m in knn if len(m) == 2 and m[0].distance < self.ratio * m[1].distance]
        if not good:
            return empty, empty
        ia = np.array([m.queryIdx for m in good])
        ib = np.array([m.trainIdx for m in good])
        return a.keypoints[ia], b.keypoints[ib]


def build_extractor(name: str, *, top_k: int = 1000, width: int = 640):
    """``superpoint``, ``sift`` or ``orb``."""
    if name == "superpoint":
        return SuperPointExtractor(top_k=top_k)
    return OpenCVExtractor(name, width=width)
