"""Rooms, split, sources and cache paths. Fixed before any model run."""

from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
DATA = CACHE / "data"
RUNS = CACHE / "runs"
BASE_URL = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw"
MODEL_REPO = "facebook/map-anything-apache"
MODEL_REVISION = "00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a"
CODE_COMMIT = "b9e220cd778b8559e8a868a553bc6890e684ae94"
DINOV2_COMMIT = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"


@dataclass(frozen=True)
class Room:
    """One ARKitScenes venue: the video used as input and the laser scans used as reference."""

    visit: str
    video: str
    split: str
    kind: str


# Rule: ARKitScenes Validation venues with laser scans; one video per venue (the smallest .mov).
ROOMS = [
    Room("466803", "45261142", "dev", "phòng khách"),
    Room("422813", "42897549", "dev", "phòng tắm"),
    Room("466192", "45260898", "score", "phòng tắm"),
    Room("422014", "42446167", "score", "phòng ngủ"),
    Room("422018", "42446137", "score", "phòng khách"),
    Room("466183", "45260928", "score", "phòng làm việc"),
]
