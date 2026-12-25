"""The photo plan: where the photographer should stand next, and what is known about each photo.

Written as ``<stem>_plan.html`` (``plan.html``) when the config has a ``page:`` section. The page
gets the camera places of both reconstructions as ``logic.measure`` finds them, the object seen
from above, every photo the right way up with its foreground mask, and how many points of the
object it shares with other photos. The gaps are counted again in the page with the rule of
``logic.largest_gap``, so that leaving a photo out or another target changes them at once.
"""

from __future__ import annotations

import base64
from collections import Counter
from collections.abc import Collection, Sequence
from pathlib import Path

import cv2
import numpy as np
from logic import Orbit, UnreliableOrbit, measure
from pydantic import Field

from core.config import StrictModel
from core.recording import write_page

TEMPLATE = Path(__file__).with_name("plan.html")
EDGE_SHARE = 0.02
"""The object is called cut when its mask covers more than this share of the picture's rim."""
WEAK_SHARE = 1 / 3
"""A photo with fewer shared points than this share of the median photo is worth a look."""
ABOVE_PX = 320


class PlanPage(StrictModel):
    """The photographer's page."""

    title: str = ""
    note: str = ""
    """Shown under the title: where the photos are from, their licence. Web addresses become
    links."""
    target_deg: float = Field(30.0, ge=5, le=120)
    """A gap on the ring wider than this goes on the work list; the person can change it."""
    photo_px: int = Field(560, ge=120)
    """Longer side of a photo in the page."""
    quality: int = Field(78, ge=10, le=100)


def jpeg(image: np.ndarray, quality: int) -> str:
    code = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    return base64.b64encode(code).decode("ascii")


def photo_record(number: int, picture: np.ndarray, mask: np.ndarray | None, upright: bool,
                 page: PlanPage) -> dict:
    """One photo the right way up, and what its mask says. ``upright``: stored sideways."""
    if upright:
        picture = cv2.rotate(picture, cv2.ROTATE_90_CLOCKWISE)
        mask = None if mask is None else np.rot90(mask, -1)
    height, width = picture.shape[:2]
    scale = min(1.0, page.photo_px / max(width, height))
    size = (round(width * scale), round(height * scale))
    record = {"id": number, "w": size[0], "h": size[1],
              "jpg": jpeg(cv2.resize(picture, size, interpolation=cv2.INTER_AREA), page.quality)}
    if mask is not None:
        rim = np.concatenate([mask[0], mask[-1], mask[1:-1, 0], mask[1:-1, -1]])
        record |= {"mask": base64.b64encode(np.packbits(mask)).decode("ascii"),
                   "mw": mask.shape[1], "mh": mask.shape[0],
                   "object": round(float(mask.mean()), 3),
                   "cut": bool(rim.mean() > EDGE_SHARE)}
    return record


def seen_from_above(points: Sequence, orbit: Orbit, reach: float) -> str:
    """The points of the object as a PNG with a clear ground, ``reach`` from its middle to each
    side. Photo 1 stands below the picture and the angle grows to the right, as it does for
    somebody who looks down on the table."""
    xyz = (np.array([p[:3] for p in points], dtype=float) - orbit.centre) @ orbit.basis
    colours = np.array([p[3:6] for p in points])
    image = np.zeros((ABOVE_PX, ABOVE_PX, 4), np.uint8)
    half = ABOVE_PX / 2
    for i in np.argsort(xyz[:, 2], kind="stable"):
        x, y = half + xyz[i, 1] / reach * half, half + xyz[i, 0] / reach * half
        if 1 <= x < ABOVE_PX - 2 and 1 <= y < ABOVE_PX - 2:
            x, y = int(x), int(y)
            image[y - 1:y + 2, x - 1:x + 2] = [*colours[i][::-1], 255]
    return base64.b64encode(cv2.imencode(".png", image)[1]).decode("ascii")


def round_record(case: dict, ids: Collection[int], ring: Collection[int]) -> dict:
    """The places of one reconstruction: ``photo: [angle, height, distance]``. The angle is the
    one of ``logic.measure``, the height is in degrees above the middle of the object, and the
    distance along the table is in units of the usual distance on the ring."""
    ring = set(ring) & set(ids)
    points = Counter(view[0] for point in case["points"] for view in point[6])
    record = {"photos": sorted(ids), "ring": sorted(ring), "points": dict(points),
              "placed": [int(row[0]) for row in case["cameras"]]}
    usual = np.median([points[i] for i in record["placed"]]) if record["placed"] else 0
    record["weak"] = [i for i in record["placed"] if points[i] < WEAK_SHARE * usual]
    try:
        orbit = measure(case["cameras"], ring, case["tracks"], len(case["points"]))
    except UnreliableOrbit as problem:
        return record | {"status": str(problem), "places": {}, "gap": None}
    rows = np.asarray(case["cameras"], dtype=float)
    x, y, z = ((rows[:, 1:4] - orbit.centre) @ orbit.basis).T
    distance = np.hypot(x, y)
    usual = float(np.median([d for i, d in zip(rows[:, 0], distance, strict=True) if i in ring]))
    angles = dict(orbit.positions)
    places = {}
    for i, a, height, d in zip(rows[:, 0].astype(int).tolist(), np.degrees(np.arctan2(y, x)),
                               np.degrees(np.arctan2(z, distance)), distance / usual,
                               strict=True):
        places[i] = [round(angles.get(i, float(a) % 360), 8), round(float(height), 1),
                     round(float(d), 3)]
    size = np.percentile(np.linalg.norm(
        (np.array([p[:3] for p in case["points"]]) - orbit.centre) @ orbit.basis, axis=1), 96)
    reach = 1.25 * float(size)
    return record | {"status": "OK", "places": places, "gap": round(orbit.gap, 8),
                     "above": seen_from_above(case["points"], orbit, reach),
                     "reach": round(reach / usual, 4)}


def write_plan(out: Path, page: PlanPage, scan: dict, groups: Sequence[Collection[int]],
               photos: Sequence[dict]) -> Path:
    """``groups``: the photos of the first round and of both, from ``logic.selections``."""
    data = {"title": page.title, "note": page.note, "target": page.target_deg,
            "photos": list(photos), "added": sorted(scan["added"]),
            "rounds": [round_record(case, ids, scan["ring"])
                       for case, ids in zip(scan["cases"], groups, strict=True)]}
    return write_page(TEMPLATE, out, data, b"", 1.0)["page"]
