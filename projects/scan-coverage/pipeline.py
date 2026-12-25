"""Paired sparse reconstruction and photo-reel review."""

import base64
import json
from pathlib import Path

import cv2
import numpy as np
from display import card, mask_preview
from foreground import decode_preview
from logic import UnreliableOrbit, measure, selections
from plan_page import PlanPage, photo_record, write_plan
from pydantic import Field

from core.config import ConfigPath, StrictModel
from core.device import select_device
from core.offline import OfflinePipeline
from core.review import matches_sample
from core.runner import write_table

# In this mixed-orientation capture these portrait images were stored sideways.
BUDDHA_PORTRAIT = {
    1,
    4,
    5,
    7,
    10,
    12,
    13,
    14,
    15,
    16,
    22,
    23,
    24,
    25,
    27,
    28,
    30,
    31,
    32,
    34,
    35,
    37,
    39,
    41,
    44,
    45,
    48,
    50,
    51,
    52,
    54,
    55,
    57,
    59,
    60,
    61,
    62,
    63,
    65,
}


class ScanConfig(StrictModel):
    source: ConfigPath
    reconstruction: ConfigPath
    output_dir: ConfigPath
    device: str = "cpu"
    max_frames: int | None = Field(None, ge=1)
    show: bool = False
    page: PlanPage | None = None
    """Also write the photo plan, ``<stem>_plan.html`` (``plan_page.py``)."""


def cloud(points, orbit):
    """Centre and scale for display only, retaining the original track observations."""
    xyz = np.array([p[:3] for p in points], dtype=float)
    xyz = (xyz - orbit.centre) @ orbit.basis
    xyz -= np.median(xyz, axis=0)
    radius = np.linalg.norm(xyz, axis=1)
    scale = np.percentile(radius, 96)
    if not np.isfinite(scale) or scale <= 0:
        raise UnreliableOrbit("Degenerate cloud")
    return [
        [*np.rint(t * 1000 / scale).astype(int).tolist(), *p[3:]]
        for t, r, p in zip(xyz, radius, points, strict=True)
        if r <= 1.4 * scale
    ]


def analyse(case, stage, ids, low):
    cameras = case["cameras"]
    registered = {c[0] for c in cameras}
    ring = low.intersection(ids)
    if not registered <= ids:
        raise ValueError("An excluded photo entered the reconstruction")
    for p in case["points"]:
        if len(p) != 7 or len(p[6]) < 2 or any(n not in registered for n, x, y in p[6]):
            raise ValueError("Track has invalid photo references")
    row = dict(
        stage=stage,
        photos=len(ids),
        registered=len(cameras),
        ring_views=len(ring & registered),
        tracks=case["tracks"],
        central_tracks=len(case["points"]),
        mean_error_px=case["mean_error_px"],
        start_deg=None,
        end_deg=None,
        gap_deg=None,
        status="OK",
    )
    try:
        orbit = measure(cameras, ring, row["tracks"], row["central_tracks"])
        view = dict(
            points=cloud(case["points"], orbit),
            images=len(ids),
            positions=orbit.positions,
            start=orbit.start,
            gap=orbit.gap,
        )
        row.update(
            start_deg=round(orbit.start, 3),
            end_deg=round((orbit.start + orbit.gap) % 360, 3),
            gap_deg=round(orbit.gap, 3),
        )
        return row, view
    except UnreliableOrbit as exc:
        row["status"] = str(exc)
        return row, None


def thumbnails(photos):
    return [None] + [
        base64.b64encode(cv2.imencode(".jpg", p)[1]).decode("ascii") for p in photos[1:]
    ]


def viewer(source, views, photos, upright, masked=None, aspect=16 / 9):
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    # Eight decimals keep platform-specific floating point noise out of the HTML.
    display_views = [
        {
            **v,
            "start": round(v["start"], 8),
            "gap": round(v["gap"], 8),
            "positions": [[i, round(a, 8)] for i, a in v["positions"]],
        }
        if v
        else None
        for v in views
    ]
    data = json.dumps(
        dict(
            views=display_views,
            aspect=aspect,
            thumbs=thumbnails(photos),
            upright=sorted(upright),
            masked=thumbnails(masked) if masked else None,
        ),
        allow_nan=False,
        separators=(",", ":"),
    )
    if source != "buddha":
        credit = (
            (
                'Aarón Barrera Román · <a href="https://data.mendeley.com/datasets/695w3dws5f/2">'
                'SOD3D v2, WoodenBox</a> · <a href="https://creativecommons.org/licenses/by/4.0/">'
                "CC BY 4.0</a>. Photos resized and annotated. "
            )
            if source == "wood"
            else ""
        )
        template = template.replace(template.split("<footer>")[1].split("<!--credit-->")[0], credit)
    return template.replace("/*DATA*/null", data.replace("<", "\\u003c"))


class ScanPipeline(OfflinePipeline):
    def __init__(self, config):
        self.config = config

    def start(self, info):
        if info.realtime:
            raise ValueError("Use a complete photo reel")
        self.scan = json.loads(self.config.reconstruction.read_text(encoding="utf-8"))
        count = self.scan["count"]
        if self.config.max_frames and self.config.max_frames < count:
            raise ValueError("The comparison requires the entire reel. Remove --max-frames.")
        self.upright = BUDDHA_PORTRAIT if self.scan["source"] == "buddha" else set()
        self.groups = selections(count, self.scan["ring"], self.scan["added"])
        self.photos = [None]
        self.records = []
        self.foreground = self.scan.get("foreground")
        self.masked = None
        if self.foreground:
            if len(self.foreground["masks"]) != count:
                raise ValueError("Expected one foreground mask per photo")
            self.masked = [None]
        self.device = select_device(self.config.device)
        if self.device == "mps" and self.config.device == "auto":
            self.device = "cpu"
        if self.device != "cpu":
            import torch

            if not self.device.startswith("cuda") or not torch.cuda.is_available():
                raise ValueError("Choose cpu or an available CUDA device")

    def observe(self, frame, index, time_s):
        if index >= self.scan["count"]:
            raise ValueError("More frames than poses in the photo reel")
        self.aspect = frame.shape[1] / frame.shape[0]
        self.photos.append(cv2.resize(frame, (220, 124), interpolation=cv2.INTER_AREA))
        mask = None
        if self.masked is not None:
            mask = decode_preview(self.foreground["masks"][index])
            self.masked.append(mask_preview(self.photos[-1], mask))
        if self.config.page is not None:
            self.records.append(
                photo_record(index + 1, frame, mask, index + 1 in self.upright, self.config.page)
            )

    def render_fps(self, info):
        return 15.0

    def render(self, source):
        if not matches_sample(source, self.scan["sha256"]):
            raise ValueError(
                "This reconstruction belongs to a different video. Use a matching pair."
            )
        if len(self.photos) != self.scan["count"] + 1:
            raise ValueError("Expected the entire photo reel")
        self.rows = []
        self.views = []
        for stage, ids, case in zip(
            ["before", "after"], self.groups, self.scan["cases"], strict=True
        ):
            row, view = analyse(case, stage, ids, set(self.scan["ring"]))
            self.rows.append(row)
            self.views.append(view)
            yield from card(
                row,
                view,
                self.masked or self.photos,
                self.device,
                self.upright,
                masked=self.masked is not None,
            )

    def summary(self):
        before, after = self.rows
        valid = all(self.views)
        return dict(
            video_checksum_verified=True,
            sfm="precomputed CPU",
            foreground_model=self.foreground["model"] if self.foreground else None,
            foreground_build_device=self.foreground["device"] if self.foreground else None,
            projection_device=self.device if any(self.views) else None,
            gap_change_deg=round(after["gap_deg"] - before["gap_deg"], 3) if valid else None,
            added=self.scan["added"],
            before=before,
            after=after,
        )

    def table(self):
        return self.rows

    def finish(self, output_dir, stem):
        html = output_dir / f"{stem}_viewer.html"
        html.write_text(
            viewer(
                self.scan["source"], self.views, self.photos, self.upright, self.masked, self.aspect
            ),
            encoding="utf-8",
        )
        angles = []
        for row, view in zip(self.rows, self.views, strict=True):
            if view:
                angles.extend(
                    dict(stage=row["stage"], photo=i, azimuth_deg=round(a, 5))
                    for i, a in view["positions"]
                )
        files = {"viewer": html}
        if angles:
            files["ring"] = write_table(output_dir / f"{stem}_ring.csv", angles)
        if self.config.page is not None:
            files["page"] = write_plan(
                output_dir / f"{stem}_plan.html",
                self.config.page,
                self.scan,
                self.groups,
                self.records,
            )
        return files
