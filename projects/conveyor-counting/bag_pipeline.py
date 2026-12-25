"""The baggage register: every bag on a carousel, with its picture, colour and place on the belt.

The decisions are in ``bags.py``, the page in ``bag_page.py``. How far the belt has moved is known
only when the whole recording has been seen, so this is an offline pipeline: it looks for bags
first, and the second time it draws them, unrolls the belt and makes the page.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
from bag_page import BagPage, PageMaker, cut_out, whole
from bags import (
    COLOURS,
    Bag,
    BagRules,
    Seen,
    belt_travel,
    best_views,
    colour_words,
    find_bags,
    lit_colour,
    size_word,
)
from logic import drop_oversized
from pydantic import Field

from core.annotate import draw_panel, draw_tag
from core.config import ProjectConfig, StrictModel
from core.models import Segmenter, build_segmenter
from core.offline import OfflinePipeline, replay_frames
from core.tracking import Tracker
from core.video import VideoInfo

PERSON = "person"
KEEP = 5
"""Pictures kept of each track, for the photo and the colour."""
PIXELS = 1000
"""Pixels of a bag that are looked at for its colour, in each of these pictures."""
MARGIN = 0.1
"""Belt around a bag in its photo, as a share of the bag."""
STANDS = 0.85
"""A bag at least this high for its width stands on its end; the others lie."""
BLUE = (239, 72, 150)      # BGR, the violet of the pages
HIDDEN = (141, 96, 248)


class BeltRules(StrictModel):
    """What makes a bag (``bags.BagRules``)."""

    line: float = Field(0.5, gt=0, lt=1)
    """Where a bag gets its time: a share of the picture's width."""
    same_place: float = Field(0.5, gt=0, le=1)
    may_slip: float = Field(0.35, gt=0)
    least_s: float = Field(0.4, gt=0)
    side_by_side: float = Field(0.7, gt=0, le=1)
    max_box_area: float = Field(0.25, gt=0, le=1)
    """A box over a larger share of the picture is not a bag."""
    smooth_s: float = Field(0.5, gt=0)
    """The belt's speed is taken from this long before to this long after each moment."""

    def rules(self) -> BagRules:
        return BagRules(self.same_place, self.may_slip, self.least_s, self.side_by_side)


class BagConfig(ProjectConfig):
    """``config-bags.yaml``."""

    belt: BeltRules = Field(default_factory=BeltRules)
    page: BagPage | None = None


def covered(box: np.ndarray, people: list[np.ndarray]) -> float:
    """Share of a box that lies under people; ``people`` are their masks."""
    x0, y0, x1, y1 = (int(max(0, v)) for v in box)
    if not people or x1 <= x0 or y1 <= y0:
        return 0.0
    return float(np.any([mask[y0:y1, x0:x1] for mask in people], axis=0).mean())


def linear(pixels: np.ndarray) -> np.ndarray:
    """8-bit sRGB to amounts of light, 0 to 1."""
    v = pixels.astype(np.float32) / 255
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def to_lab(light: np.ndarray) -> np.ndarray:
    light = np.clip(light, 0, 1)
    v = np.where(light <= 0.0031308, light * 12.92, 1.055 * np.power(light, 1 / 2.4) - 0.055)
    return cv2.cvtColor(v[None].astype(np.float32), cv2.COLOR_BGR2LAB)[0]


def belt_tint(frame: np.ndarray, mask: np.ndarray, box: np.ndarray) -> np.ndarray:
    """What to multiply the three channels by so that the belt next to a bag is grey. The slats
    of a carousel are bare metal or black rubber: any tint on them is the light's."""
    x0, y0, x1, y1 = (int(max(0, v)) for v in box)
    height = y1 - y0
    beside = slice(max(0, x0 - height // 4), x1 + height // 4)
    rows = slice(y0 + height // 5, y1 - height // 8)
    free = cv2.dilate(mask[rows, beside].astype(np.uint8), np.ones((15, 15), np.uint8)) == 0
    metal = linear(frame[rows, beside][free])
    if len(metal) < 50:
        return np.ones(3, np.float32)
    tint = np.maximum(np.median(metal, axis=0), 1e-3)
    return np.clip(tint.mean() / tint, 0.5, 2.0)


def surface(frame: np.ndarray, mask: np.ndarray | None, box: np.ndarray) -> np.ndarray:
    """Some pixels of a bag as CIELAB, away from its outline, without the tint of the light."""
    x0, y0, x1, y1 = (int(max(0, v)) for v in box)
    part = frame[y0:y1, x0:x1]
    if not part.size:
        return np.empty((0, 3), np.float32)
    if mask is None:
        mask = np.zeros(frame.shape[:2], bool)
        mask[y0:y1, x0:x1] = True
    inside = mask[y0:y1, x0:x1].astype(np.uint8)
    rim = max(3, round(0.08 * min(part.shape[:2])))
    core = cv2.erode(inside, np.ones((rim, rim), np.uint8), borderType=cv2.BORDER_CONSTANT,
                     borderValue=0)
    pixels = part[(core if core.any() else inside) > 0]
    pixels = pixels[::max(1, len(pixels) // PIXELS)]
    if not len(pixels):
        return np.empty((0, 3), np.float32)
    return to_lab(linear(pixels) * belt_tint(frame, mask, box))


class BagPipeline(OfflinePipeline):
    def __init__(self, config: BagConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        names = self.segmenter.class_names
        self.people = [k for k, name in names.items() if name == PERSON]

    def start(self, info: VideoInfo) -> None:
        self.info = info
        self.tracker = Tracker(info.fps, self.config.tracker)
        self.frames = 0
        self.seen: list[Seen] = []
        self.views: dict[int, list[tuple[Seen, bytes, np.ndarray]]] = {}
        self.bags: list[Bag] = []
        self.rows: list[dict] = []
        self.maker: PageMaker | None = None

    # -- the first time through ------------------------------------------------------------

    def observe(self, frame: np.ndarray, index: int, time_s: float) -> None:
        self.frames = index + 1
        found = self.segmenter.predict(frame)
        is_person = np.isin(found.class_id, self.people) if len(found) else np.zeros(0, bool)
        persons = found[is_person]
        people = [] if persons.mask is None else list(persons.mask.astype(bool))
        bags = drop_oversized(found[~is_person], self.info.resolution_wh,
                              self.config.belt.max_box_area)
        tracked = self.tracker.update(bags)
        for k in range(len(tracked)):
            box = tracked.xyxy[k]
            now = Seen(index, int(tracked.tracker_id[k]), tuple(float(v) for v in box),
                       float(tracked.confidence[k]), covered(box, people))
            self.seen.append(now)
            self._keep(now, frame, None if tracked.mask is None else tracked.mask[k])

    def _keep(self, now: Seen, frame: np.ndarray, mask: np.ndarray | None) -> None:
        """Hold on to the few pictures of this track that show it best."""
        kept = self.views.setdefault(now.track, [])
        order = best_views([*(s for s, _, _ in kept), now], self.info.width, KEEP)
        if now not in order:
            return
        kept.append((now, cut_out(frame, now.box, MARGIN),
                     surface(frame, mask, np.asarray(now.box))))
        kept[:] = [view for view in kept if view[0] in order]

    # -- the second time -------------------------------------------------------------------

    def render(self, source: Path) -> Iterator[np.ndarray]:
        rules, info = self.config.belt, self.info
        window = max(1, round(rules.smooth_s * info.fps))
        self.travel = belt_travel(self.seen, self.frames, info.width, window)
        self.line = round(rules.line * info.width)
        self.bags = find_bags(self.seen, self.travel, info.width, info.fps, self.line,
                              rules.rules())
        self.rows = self._describe()
        if self.config.page is not None:
            self.maker = PageMaker(self.config.page, info, self.travel, self.line, self.bags)
        for index, frame in enumerate(replay_frames(source, self.frames)):
            if self.maker is not None:
                self.maker.add(frame, index)
            yield self._draw(frame, index)

    def _describe(self) -> list[dict]:
        fps = self.info.fps
        way = 1 if self.travel[-1] >= 0 else -1
        areas = [w * h for w, h in (bag.size for bag in self.bags)]
        rows = []
        for number, (bag, area) in enumerate(zip(self.bags, areas, strict=True), start=1):
            tracks = {s.track for s in bag.seen}
            kept = {s: (photo, pixels) for track in tracks
                    for s, photo, pixels in self.views.get(track, ())}
            order = best_views(list(kept), self.info.width, KEEP)
            clear = [s for s in order if bag.clear(s, self.info.width)]
            order = clear + [s for s in order if s not in clear]     # the first is the photo
            clear = clear or order[:1]
            lab = lit_colour(np.concatenate([kept[s][1] for s in clear]))
            words = colour_words(lab)
            width, height = bag.size
            checks = []
            if bag.passes is not None and bag.hidden_at(
                    bag.passes, 0.1 * fps, self.info.width):
                checks.append("hidden")
            if not bag.clear(order[0], self.info.width) or not whole(order[0].box, self.info.width):
                checks.append("part")
            rows.append({"bag": number, "passes_s": None if bag.passes is None
                         else round(bag.passes / fps, 2),
                         "before": bag.passes is None and way * (bag.middle - self.line) > 0,
                         "colour": words[0], "or": words[1] if len(words) > 1 else "",
                         "lab": list(lab),
                         "size": size_word(area, areas), "width_px": round(width),
                         "height_px": round(height),
                         "stands": height >= STANDS * width, "check": checks,
                         "photo": kept[order[0]][0]})
        return rows

    def _draw(self, frame: np.ndarray, index: int) -> np.ndarray:
        view = frame.copy()
        moved = self.travel[index]
        size = max(2, round(self.info.height / 300))
        for bag, row in zip(self.bags, self.rows, strict=True):
            x0, x1 = bag.left + moved, bag.right + moved
            if x1 < 0 or x0 > self.info.width:
                continue
            near = min(bag.seen, key=lambda s: abs(s.frame - index))
            seen = near.frame == index and bag.clear(near, self.info.width)
            ink = BLUE if seen else HIDDEN
            top, bottom = round(near.box[1]), round(near.box[3])
            cv2.rectangle(view, (round(x0), top), (round(x1), bottom), ink, size, cv2.LINE_AA)
            middle = round(min(max((x0 + x1) / 2, 60), self.info.width - 60))
            draw_tag(view, f"{row['bag']} {row['colour']}", (middle, bottom), color=ink)
        passed = [row for bag, row in zip(self.bags, self.rows, strict=True)
                  if row["before"] or bag.passes is not None and bag.passes <= index]
        last = passed[-1] if passed else None
        draw_panel(view, [["bags so far", len(passed)],
                          ["last", f"{last['size']}, {last['colour']}" if last else "-"]],
                   title="Baggage register", anchor="bottom-left", opacity=0.9)
        return view

    # -- results ---------------------------------------------------------------------------

    def table(self) -> list[dict]:
        return [{"bag": row["bag"], "passes_s": "" if row["passes_s"] is None
                 else row["passes_s"], "colour": row["colour"], "or": row["or"],
                 "size": row["size"],
                 "stands": "yes" if row["stands"] else "no", "width_px": row["width_px"],
                 "height_px": row["height_px"], "to_check": " ".join(row["check"])}
                for row in self.rows]

    def summary(self) -> dict:
        seconds = self.frames / self.info.fps
        moved = abs(float(self.travel[-1])) if self.frames else 0.0
        return {
            "model": {"weights": self.config.model.weights, "imgsz": self.config.model.imgsz,
                      "confidence": self.config.model.confidence,
                      "device": self.segmenter.device},
            "totals": {"bags": len(self.bags),
                       "to_check": sum(bool(row["check"]) for row in self.rows),
                       "by_colour": {c: n for c in COLOURS
                                     if (n := sum(r["colour"] == c for r in self.rows))}},
            "belt": {"moved_px": round(moved), "speed_px_s": round(moved / seconds, 1)
                     if seconds else 0.0, "way": "right" if self.frames and self.travel[-1] >= 0
                     else "left"},
            "seconds": round(seconds, 2),
            "bags": [{k: v for k, v in row.items() if k != "photo"} for row in self.rows],
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        if self.maker is None:
            return {}
        made = self.maker.finish(output_dir / f"{stem}_bags.html", self.rows, self.info.fps)
        files = {"register": made.pop("page")}
        if "video" in made:
            files["register video"] = made["video"]
        return files
