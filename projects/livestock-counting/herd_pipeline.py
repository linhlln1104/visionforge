"""The herd check: every animal of a grazing herd, filmed from above, on one page.

The decisions are in ``herd.py``, the drone's movement and the look of an animal in ``field.py``,
the page in ``herd_page.py``. Which finds are animals is known only at the end, so this is an
offline pipeline: it searches the recording first, and draws it and makes the page the second time.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
from field import FieldMotion, Shadows, body, coat_map, coat_shares, move, upright
from herd import (
    COATS,
    Animal,
    Find,
    Rules,
    body_length,
    coat,
    follow,
    moving,
    neighbours,
    one_each,
    side_by_side,
    walked,
)
from herd_page import HerdPage, PageMaker, jpeg
from pydantic import Field

from core.annotate import draw_panel, draw_tag
from core.config import ProjectConfig, StrictModel
from core.models import Segmenter, build_segmenter
from core.offline import OfflinePipeline, replay_frames
from core.video import VideoInfo

VIOLET = (249, 142, 165)      # BGR, the violet of the pages
PHOTO = (150, 210)
"""Width and height of an animal's picture."""
WEAK = 0.45
"""An animal whose usual score is lower is to be checked."""


class HerdRules(StrictModel):
    """What makes an animal (``herd.Rules``), and how often it is looked for."""

    every_s: float = Field(0.5, gt=0)
    start_score: float = Field(0.3, ge=0, le=1)
    reach: float = Field(0.45, gt=0)
    walk: float = Field(0.5, ge=0)
    least_s: float = Field(3.0, ge=0)
    least_share: float = Field(0.35, ge=0, le=1)

    def rules(self) -> Rules:
        return Rules(start_score=self.start_score, reach=self.reach, walk=self.walk,
                     least_s=self.least_s, least_share=self.least_share)


class HerdConfig(ProjectConfig):
    """``config-herd.yaml``."""

    herd: HerdRules = Field(default_factory=HerdRules)
    page: HerdPage | None = None


def outline(mask: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    """The largest outline of a mask, in pixels of the picture."""
    x0, y0, x1, y1 = (int(max(0, v)) for v in box)
    part = np.ascontiguousarray(mask[y0:y1 + 1, x0:x1 + 1], dtype=np.uint8)
    if not part.any():
        return None
    lines, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = max(lines, key=cv2.contourArea).reshape(-1, 2)
    return best + [x0, y0] if len(best) > 2 else None


class HerdPipeline(OfflinePipeline):
    def __init__(self, config: HerdConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)

    def start(self, info: VideoInfo) -> None:
        self.info = info
        self.step = max(1, round(self.config.herd.every_s * info.fps))
        self.step_s = self.step / info.fps
        self.motion = FieldMotion()
        self.shadows = Shadows()
        self.frames = 0
        self.finds: list[Find] = []
        self.ways: list[np.ndarray] = []
        """From the field to each searched picture."""
        self.animals: list[Animal] = []
        self.rows: list[dict] = []
        self.maker: PageMaker | None = None

    # -- the first time through ------------------------------------------------------------

    def observe(self, frame: np.ndarray, index: int, time_s: float) -> None:
        self.frames = index + 1
        if index % self.step:
            return
        found = self.segmenter.predict(frame)
        masks = found.mask if found.mask is not None else np.zeros((0, *frame.shape[:2]), bool)
        way = self.motion.update(frame, masks.any(axis=0) if len(masks) else None).copy()
        sample = len(self.ways)
        self.ways.append(way)
        if not len(masks):
            return
        flat = masks[:, ::2, ::2].reshape(len(masks), -1).astype(np.float32)
        overlap = flat @ flat.T
        back = np.linalg.inv(way)
        width, height = self.info.resolution_wh
        kept = one_each(overlap, np.diag(overlap), found.confidence)
        maps = {k: coat_map(frame, masks[k], found.xyxy[k]) for k in kept}
        shadow = self.shadows.add(list(maps.values()))
        for k in kept:
            box = found.xyxy[k]
            line = outline(masks[k], box)
            if line is None:
                continue
            at, length, _ = body(move(back, line))
            edge = box[0] < 4 or box[1] < 4 or box[2] > width - 4 or box[3] > height - 4
            self.finds.append(Find(sample, at, length, float(found.confidence[k]),
                                   coat_shares(maps[k], shadow), bool(edge), body(line)[2]))

    # -- the second time -------------------------------------------------------------------

    def render(self, source: Path) -> Iterator[np.ndarray]:
        samples = len(self.ways)
        self.unit = body_length(self.finds, self.config.herd.start_score)
        self.animals = follow(self.finds, samples, self.step_s, self.config.herd.rules())
        self.places = np.stack([a.places(samples) for a in self.animals]) if self.animals \
            else np.zeros((0, samples, 2))
        self.on_move = moving(self.places, self.unit, self.step_s) if self.animals \
            else np.zeros((0, samples), bool)
        self.rows = self._describe()
        photos = self._photo_plan()
        if self.config.page is not None:
            self.maker = PageMaker(self.config.page, self.info)
        for index, frame in enumerate(replay_frames(source, self.frames)):
            for k, find in photos.get(index, ()):
                middle = move(self.ways[find.sample], np.array([find.at]))[0]
                self.rows[k]["photo"] = jpeg(upright(
                    frame, (float(middle[0]), float(middle[1])), max(find.length, 0.7 * self.unit),
                    find.angle, PHOTO, room=1.25))
            if self.maker is not None:
                self.maker.add(frame, index)
            yield self._draw(frame, index)

    def _describe(self) -> list[dict]:
        rows = []
        for k, animal in enumerate(self.animals):
            name, other = coat([f.shares for f in animal.finds])
            checks = [("weak", None)] if animal.score < WEAK else []
            if animal.cut:
                checks.append(("edge", None))
            rows.append({"animal": k + 1, "coat": name, "or": other,
                         "length": animal.length / self.unit,
                         "walked": walked(self.places[k], self.unit),
                         "score": round(animal.score, 2),
                         "seen_share": round(len(animal.finds) / len(self.ways), 2),
                         "checks": checks, "photo": b""})
        if self.animals:
            near, far = neighbours(self.places[:, -1], self.unit)
            for row, mate, lengths in zip(rows, near, far, strict=True):
                row["nearest"] = int(mate) + 1 if mate >= 0 else None
                row["nearest_lengths"] = float(lengths) if mate >= 0 else None
            for a, b in side_by_side(self.places, self.unit):
                rows[b]["checks"].append(("pair", a + 1))
        return rows

    def _photo_plan(self) -> dict[int, list[tuple[int, Find]]]:
        """Which picture shows each animal best: sure, whole, and nobody close to it."""
        plan: dict[int, list[tuple[int, Find]]] = {}
        for k, animal in enumerate(self.animals):
            def worth(find: Find, k: int = k) -> float:
                others = np.delete(self.places[:, find.sample], k, axis=0)
                room = np.linalg.norm(others - find.at, axis=1).min() / self.unit \
                    if len(others) else 1.0
                whole = min(find.length / self.unit, 1.0)
                return find.score + 0.5 * min(room, 1.0) + whole - find.cut
            best = max(animal.finds, key=worth)
            plan.setdefault(best.sample * self.step, []).append((k, best))
        return plan

    def _now(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Where the animals are in a picture, and who moves."""
        at = min(index / self.step, len(self.ways) - 1)
        low = int(at)
        high = min(low + 1, len(self.ways) - 1)
        way = self.ways[low] * (1 - (at - low)) + self.ways[high] * (at - low)
        places = self.places[:, low] * (1 - (at - low)) + self.places[:, high] * (at - low)
        return move(way, places), self.on_move[:, low]

    def _draw(self, frame: np.ndarray, index: int) -> np.ndarray:
        view = frame.copy()
        spots, on_move = self._now(index)
        radius = round(0.5 * self.unit)
        width, height = self.info.resolution_wh
        for k, (x, y) in enumerate(spots):
            if not (-radius < x < width + radius and -radius < y < height + radius):
                continue
            middle = round(float(x)), round(float(y))
            draw_tag(view, str(k + 1), (middle[0], middle[1] - radius), color=VIOLET)
        noun = "animals"
        if len(self.segmenter.class_names) == 1:
            name = next(iter(self.segmenter.class_names.values()))
            noun = name if name == "sheep" else f"{name}s"
        draw_panel(view, [[noun, len(self.animals)], ["on the move", int(on_move.sum())]],
                   title="Herd check", anchor="bottom-left", opacity=0.9)
        return view

    # -- results ---------------------------------------------------------------------------

    def table(self) -> list[dict]:
        def one(value: float | None) -> str | float:
            return "" if value is None else round(value, 1)
        return [{"animal": row["animal"], "coat": row["coat"], "or": row["or"],
                 "walked_lengths": one(row["walked"]), "nearest": row["nearest"] or "",
                 "nearest_lengths": one(row["nearest_lengths"]), "score": row["score"],
                 "seen_share": row["seen_share"],
                 "to_check": " ".join(name for name, _ in row["checks"])} for row in self.rows]

    def summary(self) -> dict:
        shift = np.zeros(2)
        if self.ways:
            width, height = self.info.resolution_wh
            corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], float)
            shift = max((move(way, corners) - corners for way in self.ways),
                        key=lambda d: np.linalg.norm(d, axis=1).max())
        return {
            "model": {"weights": self.config.model.weights, "imgsz": self.config.model.imgsz,
                      "confidence": self.config.model.confidence,
                      "device": self.segmenter.device},
            "totals": {"animals": len(self.animals),
                       "to_check": sum(bool(row["checks"]) for row in self.rows),
                       "by_coat": {c: n for c in COATS
                                   if (n := sum(row["coat"] == c for row in self.rows))}},
            "field": {"body_length_px": round(self.unit, 1),
                      "pictures_searched": len(self.ways),
                      "drone_moved_px": round(float(np.linalg.norm(shift, axis=-1).max()), 1),
                      "pictures_without_a_match": self.motion.failures},
            "seconds": round(self.frames / self.info.fps, 2),
            "animals": self.table(),
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        if self.maker is None:
            return {}
        one = "animal"
        if len(self.segmenter.class_names) == 1:
            one = next(iter(self.segmenter.class_names.values()))
        data = self.maker.data(self.rows, self.places, self.ways, self.on_move, self.unit,
                               self.step_s, self.frames / self.info.fps,
                               (one, one if one == "sheep" else f"{one}s"))
        made = self.maker.finish(output_dir / f"{stem}_herd.html", data)
        files = {"herd page": made.pop("page")}
        if "video" in made:
            files["herd page video"] = made["video"]
        return files
