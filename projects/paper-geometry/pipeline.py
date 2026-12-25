"""Track one square marker in a recording, then render a cube and its changing section."""

from dataclasses import dataclass

import cv2
import numpy as np
from drawing import preview
from lesson_page import LessonPage, PaperRecorder
from logic import area, cut, status, sweep
from pydantic import Field

from core.config import ConfigPath, StrictModel
from core.device import select_device
from core.offline import OfflinePipeline, replay_frames

FACE = np.array([[-0.5, 0.5, 0], [0.5, 0.5, 0], [0.5, -0.5, 0], [-0.5, -0.5, 0]])


class PaperConfig(StrictModel):
    source: ConfigPath
    output_dir: ConfigPath
    max_frames: int | None = Field(None, ge=1)
    show: bool = False
    device: str = "cpu"
    marker_id: int = Field(37, ge=0, le=49)
    focal_widths: float = Field(1.0, gt=0, allow_inf_nan=False)
    period_s: float = Field(6.4, gt=0, allow_inf_nan=False)
    page: LessonPage | None = None
    """Also write the lesson, ``<stem>_lesson.html`` (``lesson_page.py``)."""


def grayscale(frame, device):
    if device == "cpu":
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    import torch

    # OpenCV's integer BGR-to-gray coefficients, scaled by 2**15.
    b, g, r = torch.as_tensor(frame, device=device, dtype=torch.int32).unbind(-1)
    return ((b * 3735 + g * 19235 + r * 9798 + 16384) >> 15).byte().cpu().numpy()


def corners(detector, gray, marker_id):
    boxes, ids, _ = detector.detectMarkers(gray)
    if ids is not None:
        matches = [
            box[0] for box, label in zip(boxes, ids.ravel(), strict=True) if label == marker_id
        ]
        if len(matches) == 1:
            return matches[0]
    return None


def change(a, b):
    if a is None or b is None:
        return None
    value = (np.trace(cv2.Rodrigues(a)[0].T @ cv2.Rodrigues(b)[0]) - 1) / 2
    return round(float(np.rad2deg(np.arccos(np.clip(value, -1, 1)))), 3)


def pose(pts, camera, previous):
    """Keep the closer orientation only when both IPPE solutions fit nearly equally."""
    if pts is None:
        return None
    count, rotations, positions, err = cv2.solvePnPGeneric(
        FACE, pts.astype(float), camera, None, flags=cv2.SOLVEPNP_IPPE_SQUARE
    )
    if not count:
        return None
    fits = [
        (r, t, float(e[0]))
        for r, t, e in zip(rotations, positions, err, strict=True)
        if np.isfinite(e[0]) and t[2, 0] > 0
    ]
    if not fits:
        return None
    fits.sort(key=lambda x: x[2])
    best = fits[0]
    if previous is not None:
        near = [item for item in fits if item[2] <= best[2] + 0.45]
        best = min(near, key=lambda item: change(previous, item[0]))
    return best[:2]


@dataclass
class Observation:
    frame: int
    time: float
    points: np.ndarray | None
    view: tuple | None
    delta: float | None
    level: float

    @property
    def status(self):
        return status(self.view is not None, self.delta)

    def row(self):
        uv = cut(self.level)[1]
        coordinates = {}
        for i in range(4):
            for j, axis in enumerate("xy"):
                coordinates[f"{axis}{i}"] = (
                    None if self.points is None else round(float(self.points[i, j]), 5)
                )
        return dict(
            frame=self.frame,
            time_s=round(self.time, 5),
            status=self.status,
            delta_deg=self.delta,
            level=round(self.level, 6),
            sides=len(uv),
            area=round(area(uv), 6),
            **coordinates,
        )


class PaperPipeline(OfflinePipeline):
    def __init__(self, config):
        self.config = config
        self.device = select_device(config.device)
        if self.device == "mps" and config.device == "auto":
            self.device = "cpu"
        if self.device != "cpu":
            import torch

            if torch.device(self.device).type != "cuda" or not torch.cuda.is_available():
                raise ValueError("Choose cpu or an available CUDA device.")
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_50)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)

    def start(self, info):
        w, h = info.resolution_wh
        f = self.config.focal_widths * w
        self.camera = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
        self.samples = []
        self.previous = None
        page = self.config.page
        self.lesson = PaperRecorder(page, info, self.camera) if page and not info.realtime else None

    def track(self, frame, index, time_s, level):
        """Estimate pose for a single image without storing frames in a live session."""
        points = corners(self.detector, grayscale(frame, self.device), self.config.marker_id)
        view = pose(points, self.camera, self.previous)
        rotation = view[0] if view is not None else None
        delta = change(self.previous, rotation)
        self.previous = rotation
        return Observation(index + 1, time_s, points, view, delta, level)

    def observe(self, frame, index, time_s):
        level = sweep(time_s, self.config.period_s)
        self.samples.append(self.track(frame, index, time_s, level))

    def render(self, source):
        frames = replay_frames(source, len(self.samples))
        for frame, sample in zip(frames, self.samples, strict=True):
            if self.lesson is not None:
                self.lesson.add(frame, sample)
            yield preview(frame, sample, self.camera, self.config.marker_id, sample.level)

    def summary(self):
        return {
            "marker_id": self.config.marker_id,
            "grayscale_device": self.device,
            "pose_device": "cpu",
            "assumed_focal_px": float(self.camera[0, 0]),
            "period_s": self.config.period_s,
            "anchored_frames": sum(s.view is not None for s in self.samples),
            "lost_frames": sum(s.status == "lost" for s in self.samples),
            "unstable_frames": sum(s.status == "unstable" for s in self.samples),
        }

    def table(self):
        return [sample.row() for sample in self.samples]

    def finish(self, output_dir, stem):
        if self.lesson is None:
            return {}
        return self.lesson.write(output_dir / f"{stem}_lesson.html")
