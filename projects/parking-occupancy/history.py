"""The parking manager: which vehicle stood in which bay, from when to when.

Turned on by a ``history:`` section in the config (``config-day.yaml``). While the video runs,
:class:`HistoryRecorder` keeps one picture every few minutes. At the end ``stays.py`` turns them
into one record per vehicle and bay, written as

* ``<stem>_stays.csv`` - one row per stay;
* ``<stem>_manager.html`` - the operator's page (``manager.html``) with the pictures and the
  records inside: it opens with a double click and needs no server.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import tempfile
import weakref
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import paint
from pydantic import Field, field_validator
from stays import BayPictures, Stay, StayRules, find_stays

from core.config import PolygonConfig, StrictModel
from core.desk import THEME, script_json
from core.video import VideoInfo, VideoWriter

TEMPLATE = Path(__file__).with_name("manager.html")
PHOTO_WH = (240, 160)
PHOTO_WITHIN = 12
"""The photo of a record is one of this many first pictures of the stay."""
PAGE_FPS = 4
"""Pictures per second when the page plays the day."""
COLUMNS = ("ticket", "bay", "arrived", "left", "stayed_min", "colour", "check")


class HistoryPage(StrictModel):
    """The operator's page."""

    title: str = ""
    note: str = ""
    """Shown under the title: where the pictures are from. Web addresses become links."""
    limit_hours: float = Field(8.0, gt=0, le=24)
    """A stay over this is marked; the operator can change it on the page."""
    opens_at: str = ""
    """``HH:MM`` the page starts at; empty = the fullest moment."""
    width: int = Field(1280, ge=160)
    crf: int = Field(30, ge=0, le=51)
    """Size and quality of the pictures in the page (smaller: better and larger)."""
    embed_mb: float = Field(60.0, ge=0)
    """More pictures than that are written next to the page instead of into it."""

    @field_validator("opens_at")
    @classmethod
    def _readable(cls, value: str) -> str:
        if value:
            seconds_of_day(value)
        return value


class HistoryConfig(StrictModel):
    """Keep the history of every bay (a camera that does not move)."""

    start: str = "00:00"
    """Time of day of the first picture, ``HH:MM`` or ``HH:MM:SS`` - quote it in YAML."""
    seconds_per_frame: float | None = Field(None, gt=0)
    """For a time lapse: the time between two frames. null = the video runs at normal speed."""
    every_seconds: float = Field(60.0, gt=0)
    """At most one picture is kept per this much time of the day."""
    rules: StayRules = Field(default_factory=StayRules)
    road: list[PolygonConfig] = Field(default_factory=list)
    """Bare driving lanes. The colour of a vehicle is measured against the nearest one; without
    any the records have no colour."""
    page: HistoryPage = Field(default_factory=HistoryPage)

    @field_validator("start")
    @classmethod
    def _readable(cls, value: str) -> str:
        seconds_of_day(value)
        return value


def seconds_of_day(text: str) -> int:
    parts = str(text).split(":")
    if len(parts) not in (2, 3) or not all(part.isdigit() for part in parts) \
            or any(int(part) > 59 for part in parts[1:]):
        raise ValueError(f"expected HH:MM or HH:MM:SS, got {text!r}")
    hours, minutes, seconds = (*(int(part) for part in parts), 0)[:3]
    return hours * 3600 + minutes * 60 + seconds


def hm(seconds: float) -> str:
    minutes = int(seconds // 60)
    return f"{minutes // 60 % 24:02d}:{minutes % 60:02d}"


def ticket(number: int) -> str:
    return f"V-{number + 1:04d}"


def _clarity(crop: np.ndarray) -> float:
    """High for a crop with contrast that is neither dark nor washed out."""
    return float(crop.std() - abs(crop.mean() - 130))


def _discard(clip: VideoWriter, folder: tempfile.TemporaryDirectory) -> None:
    clip.close()  # Windows cannot delete an open file
    folder.cleanup()


class HistoryRecorder:
    """Collects the pictures and what the model found in them, and writes the results."""

    def __init__(self, config: HistoryConfig, info: VideoInfo, names: Sequence[str],
                 outlines: Sequence[np.ndarray]) -> None:
        self.config = config
        self.info = info
        self.names = list(names)
        self.outlines = [np.asarray(outline, dtype=float).reshape(-1, 2) for outline in outlines]
        self.bays = BayPictures(self.outlines, config.rules.shift_px)
        self.times: list[float] = []
        """Second of the day of every picture kept."""
        self.found: list[np.ndarray] = []
        self.pictures: list[bytes] = []
        """The pictures themselves (JPEG), for the photos and colours of the records."""
        self._stays: list[Stay] | None = None
        self._shown = np.full(len(self.names), -1)
        """The last picture in which the model saw the vehicle now in each bay; -1 = empty."""
        folder = tempfile.TemporaryDirectory(prefix="parking-manager-")
        self._clip = VideoWriter(Path(folder.name) / "clip.mp4", PAGE_FPS, config.page.crf)
        self._discard = weakref.finalize(self, _discard, self._clip, folder)

    # -- feeding ---------------------------------------------------------------------------

    def day_time(self, index: int) -> float:
        step = self.config.seconds_per_frame or 1 / self.info.fps
        return seconds_of_day(self.config.start) + index * step

    def add(self, frame: np.ndarray, index: int, found: np.ndarray) -> np.ndarray:
        """Feed one frame and which bays the model saw a vehicle in. Returns which bays are
        taken, as far as one can tell without the pictures to come: also those where a vehicle
        was missed but the bay still looks the same."""
        now = self.day_time(index)
        if self.times and now - self.times[-1] < self.config.every_seconds - 1e-6:
            return self._shown >= 0
        self._stays = None
        self.times.append(now)
        self.found.append(np.asarray(found, dtype=bool).copy())
        self.bays.add(frame)
        self.pictures.append(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
                             .tobytes())
        width = min(self.config.page.width, frame.shape[1]) // 2 * 2
        height = round(frame.shape[0] * width / frame.shape[1] / 2) * 2
        self._clip.write(frame if (width, height) == frame.shape[1::-1] else
                         cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA))
        picture, rules = len(self.times) - 1, self.config.rules
        for bay, seen in enumerate(self.found[-1]):
            last = int(self._shown[bay])
            if seen:
                self._shown[bay] = picture
            elif last >= 0 and (picture - last > rules.bridge_pictures
                                or self.bays.alike(bay, last, picture) < rules.still_there):
                self._shown[bay] = -1
        return self._shown >= 0

    # -- results ---------------------------------------------------------------------------

    def stays(self) -> list[Stay]:
        if self._stays is None:
            self._stays = find_stays(np.array(self.found).reshape(-1, len(self.names)),
                                     self.bays.alike, self.config.rules)
        return self._stays

    def doubt(self, stay: Stay) -> str:
        """Why a person should check this stay. A vehicle that is there in the first or the last
        picture only is not odd: the rest of its stay was not filmed."""
        reason = stay.doubt(self.config.rules)
        if reason == "one picture" and stay.first in (0, len(self.times) - 1):
            return ""
        return reason

    def _turn(self, stay: Stay) -> int | None:
        """The picture that raises the doubt: it and the one before show whether the vehicle is
        the same."""
        return {"same as before": stay.first, "two vehicles": stay.weakest_at}.get(self.doubt(stay))

    def left(self, stay: Stay) -> float | None:
        """When the first picture without the vehicle was taken; None = still there."""
        return self.times[stay.last + 1] if stay.last + 1 < len(self.times) else None

    def table(self, colours: Sequence[str] | None = None) -> list[dict]:
        """One row per stay; the columns are :data:`COLUMNS`."""
        rows = []
        for number, stay in enumerate(self.stays()):
            start, left = self.times[stay.first], self.left(stay)
            rows.append(dict(zip(COLUMNS, (
                ticket(number), self.names[stay.bay],
                hm(start) if stay.first else f"before {hm(start)}",
                "" if left is None else hm(left),
                round(((self.times[-1] if left is None else left) - start) / 60),
                colours[number] if colours else "", self.doubt(stay)), strict=True)))
        return rows

    def summary(self) -> dict:
        stays = self.stays()
        whole = [self.left(stay) - self.times[stay.first] for stay in stays
                 if stay.first and self.left(stay) is not None]
        over = self.config.page.limit_hours * 3600
        parked = np.zeros(len(self.times), dtype=int)
        for stay in stays:
            parked[stay.first:stay.last + 1] += 1
        return {
            "pictures": len(self.times),
            "from": hm(self.times[0]) if self.times else None,
            "to": hm(self.times[-1]) if self.times else None,
            "stays": len(stays),
            "most_at_once": int(parked.max(initial=0)),
            "mean_stay_min": round(float(np.mean(whole)) / 60) if whole else None,
            "over_limit": sum((self.times[-1] if self.left(stay) is None else self.left(stay))
                              - self.times[stay.first] > over for stay in stays),
            "limit_hours": self.config.page.limit_hours,
            "to_check": sum(bool(self.doubt(stay)) for stay in stays),
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """Write the table and the page."""
        photos = self._photos()
        table = output_dir / f"{stem}_stays.csv"
        with table.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, COLUMNS)
            writer.writeheader()
            writer.writerows(self.table([photo["colour"] for photo in photos]))
        self._clip.close()
        clip = self._clip.path.read_bytes()
        self._discard()
        files = {"stays": table, "manager": output_dir / f"{stem}_manager.html"}
        if len(clip) > self.config.page.embed_mb * 1e6:
            files["manager video"] = output_dir / f"{stem}_manager.mp4"
            files["manager video"].write_bytes(clip)
            source = "file:" + files["manager video"].name
        else:
            source = base64.b64encode(clip).decode()
        page = TEMPLATE.read_text(encoding="utf-8")
        page = page.replace("/*THEME*/", THEME.read_text(encoding="utf-8"), 1)
        page = page.replace("/*DATA*/null", script_json(self.page_data(photos)), 1)
        files["manager"].write_bytes(page.replace("/*CLIP*/", source, 1).encode("utf-8"))
        return files

    # -- photos and colours ------------------------------------------------------------------

    def _photos(self) -> list[dict]:
        """For every stay its clearest picture and the colour of the vehicle."""
        stays = self.stays()
        chosen, sampled, pairs = [], [], []
        wanted: dict[int, list[int]] = {}
        for number, stay in enumerate(stays):
            # On the first picture the vehicle may still be moving.
            range_ = range(stay.first + (stay.last > stay.first), stay.last + 1)
            chosen.append(max(range_[:PHOTO_WITHIN],
                              key=lambda k, bay=stay.bay: _clarity(self.bays.crops[bay][k])))
            spread = np.linspace(0, len(range_) - 1, 9).astype(int)
            sampled.append(sorted({range_[k] for k in spread}))
            turn = self._turn(stay)
            pairs.append([] if turn is None else [turn - 1, turn])
            for picture in {chosen[-1], *sampled[-1], *pairs[-1]}:
                wanted.setdefault(picture, []).append(number)
        colour_areas = [self._colour_areas(bay) for bay in range(len(self.names))]
        photos: list[dict] = [{"photo": "", "at": 0.0, "colour": ""} for _ in stays]
        looks: list[list[np.ndarray]] = [[] for _ in stays]
        for picture, numbers in sorted(wanted.items()):
            frame = cv2.imdecode(np.frombuffer(self.pictures[picture], np.uint8), 1)
            for number in numbers:
                bay = stays[number].bay
                if picture == chosen[number]:
                    photos[number].update(photo=self._photo(frame, bay), at=self.times[picture])
                if picture in pairs[number]:
                    photos[number].setdefault("pair", []).append(self._photo(frame, bay))
                areas = colour_areas[bay]
                if areas is not None and picture in sampled[number]:
                    car, road = (frame[y0:y1, x0:x1][mask] for (x0, y0, x1, y1), mask in areas)
                    looks[number].append(paint.look(car, road))
        for photo, seen in zip(photos, looks, strict=True):
            photo["colour"] = paint.name(seen) if seen else ""
        return photos

    def _photo(self, frame: np.ndarray, bay: int) -> str:
        """The bay and a little around it."""
        low, high = self.outlines[bay].min(axis=0), self.outlines[bay].max(axis=0)
        centre, (width, height) = (low + high) / 2, high - low
        half = max(height, width * 0.8) * 0.66
        scale = PHOTO_WH[1] / (2 * half)
        shift = np.array(PHOTO_WH) / 2 - centre * scale
        crop = cv2.warpAffine(frame, np.float32([[scale, 0, shift[0]], [0, scale, shift[1]]]),
                              PHOTO_WH, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        jpeg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]
        return base64.b64encode(jpeg.tobytes()).decode()

    def _colour_areas(self, bay: int) -> list | None:
        """Where the paint of a vehicle in this bay is, and the road beside it; each as a box
        and a mask in it. None without a road close by."""
        size = (self.info.width, self.info.height)
        outline = self.outlines[bay]
        centre = outline.mean(axis=0)
        body = (outline - centre) * [0.5, 0.62] + centre
        reach = np.ptp(outline, axis=0)
        best, best_gap = None, np.inf
        for road in self.config.road:
            points = road.to_pixels(*size, exact=True)
            gap = -cv2.pointPolygonTest(np.float32(points), [float(v) for v in centre], True)
            if gap < best_gap:
                best, best_gap = points, gap
        if best is None or best_gap > 3 * reach.max():
            return None
        areas = []
        for polygon in (body, best):
            low, high = np.maximum(polygon.min(axis=0), 0), np.minimum(polygon.max(axis=0), size)
            if polygon is best:  # the stretch of the road in front of this bay
                low[0], high[0] = max(low[0], centre[0] - reach[0]), min(high[0],
                                                                         centre[0] + reach[0])
            x0, y0, x1, y1 = (*np.floor(low).astype(int), *np.ceil(high).astype(int))
            if x1 <= x0 or y1 <= y0:
                return None
            mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(mask, [np.rint(polygon - [x0, y0]).astype(np.int32)], 1)
            if mask.sum() < 20:
                return None
            areas.append(((x0, y0, x1, y1), mask > 0))
        return areas

    def page_data(self, photos: list[dict]) -> dict:
        """Everything the page shows, in pixels of its pictures and seconds of the day."""
        page = self.config.page
        width = min(page.width, self.info.width) // 2 * 2
        scale = width / self.info.width
        stays = self.stays()
        parked = np.zeros(len(self.times), dtype=int)
        for stay in stays:
            parked[stay.first:stay.last + 1] += 1
        opens = int(np.argmin(np.abs(np.array(self.times) - seconds_of_day(page.opens_at)))) \
            if page.opens_at else int(parked.argmax())
        data = {
            "title": page.title, "note": page.note, "limit": page.limit_hours,
            "fps": PAGE_FPS, "width": width,
            "height": round(self.info.height * scale / 2) * 2,
            "times": [round(t) for t in self.times], "opens": opens,
            "colours": list(paint.NAMES) if self.config.road else [],
            "slots": [{"name": name, "points": np.round(outline * scale, 1).tolist()}
                      for name, outline in zip(self.names, self.outlines, strict=True)],
            "stays": [{"bay": stay.bay, "first": stay.first, "last": stay.last,
                       "check": self.doubt(stay), "look": self._turn(stay),
                       "pair": photo.get("pair"),
                       "photo": photo["photo"], "at": hm(photo["at"]), "colour": photo["colour"]}
                      for stay, photo in zip(stays, photos, strict=True)],
        }
        data["key"] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]
        return data
