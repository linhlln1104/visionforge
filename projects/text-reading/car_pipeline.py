"""The train register: every car of a passing train, with its picture, number and kind.

The decisions are in ``cars.py``, the page in ``car_page.py``. The recording is gone through three
times: first to measure how far the train moved, then to unroll its side and read what is written
on it, then to draw the result.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
from car_kinds import KindFilter
from car_page import CarPage, PageMaker
from cars import (
    BogieFilter,
    Car,
    CarRules,
    Mark,
    SideView,
    StepMeter,
    Text,
    Window,
    Word,
    cars_from_bogies,
    choose_mark,
    container_codes,
    engine_number,
    find_marks,
    gather,
    one_letter_apart,
    steady,
    train_steps,
)
from pydantic import Field
from scipy.ndimage import median_filter
from text_model import RecognizerConfig, TextModel, TextSpotter

from core.annotate import draw_panel, draw_tag
from core.config import ModelConfig, ProjectConfig, StrictModel
from core.offline import OfflinePipeline, replay_frames
from core.video import VideoInfo

HERE = Path(__file__).resolve().parent
LOW, HIGH = -0.3, 6.3
"""The unrolled strip reaches from this far below the rail to this far above it, in metres."""
PPM = 40
"""Pixels to the metre of the unrolled strip."""
FRAME_M = 1.75
"""The frame of a car that carries containers ends below this height."""
READ_PPM = 110
"""Pixels to the metre of the straightened pictures that are read."""
STILLS = 12
DARK = (18, 11, 12)        # BGR, what is behind the train in the strip
VIOLET, AMBER = (239, 72, 150), (60, 170, 250)
Point = tuple[float, float]


class SideMarks(StrictModel):
    """Two lines and one length, marked once per camera. Places are shares of the picture."""

    top: tuple[Point, Point]
    """Two points on a straight edge high on a car, one far, one near."""
    rail: tuple[Point, Point]
    """Two points on the near rail."""
    top_m: float = Field(gt=0)
    """Height of ``top`` above the rail, in metres."""
    span: tuple[float, float]
    """From where to where (left, right) a thing of known length reaches on that edge."""
    span_m: float = Field(gt=0)

    def view(self, width: int, height: int) -> SideView:
        def scaled(line: tuple[Point, Point]) -> list[Point]:
            return [(x * width, y * height) for x, y in line]

        return SideView.from_marks(scaled(self.top), scaled(self.rail), self.top_m,
                                   [x * width for x in self.span], self.span_m)


class TrainRules(StrictModel):
    slit: float = Field(0.78, gt=0, lt=1)
    """The column that unrolls the train, as a share of the picture's width: near the camera, but
    where the highest cars are still in the picture."""
    seen: tuple[float, float] = (0.45, 0.985)
    """From where to where the side of the train is large enough to read and to measure."""
    fastest_kmh: float = Field(130.0, gt=0)
    smooth_s: float = Field(0.8, gt=0)
    """The speed is taken from this long before to this long after each frame."""
    looks: float = Field(5.0, ge=1)
    """How often each spot of the train is read while it goes by."""
    background_change: int = Field(20, ge=1, le=255)
    """A pixel this different from the empty track belongs to the train."""
    coupling_m: float = Field(6.5, gt=0)
    longest_span_m: float = Field(22.5, gt=0)
    overhang_m: float = Field(2.0, ge=0)
    engine_m: float = Field(22.5, gt=0)
    least_letter_m: float = Field(0.12, gt=0)
    """Smaller letters are not taken for a reporting mark."""
    sure_reads: int = Field(2, ge=1)
    """A mark read the same way on fewer frames, and shown at one place only, is asked about."""
    sure_confidence: float = Field(0.9, ge=0, le=1)

    def rules(self) -> CarRules:
        return CarRules(self.coupling_m, self.longest_span_m, self.overhang_m, self.engine_m)


class TrainConfig(ProjectConfig):
    """``config-train.yaml``."""

    model: ModelConfig = Field(default_factory=lambda: ModelConfig(backend="yolo-text",
                                                                   weights="yolo26n-text.pt"))
    recognizer: RecognizerConfig = Field(default_factory=RecognizerConfig)
    side: SideMarks
    train: TrainRules = Field(default_factory=TrainRules)
    page: CarPage | None = None


class Behind:
    """What is behind the train at the slit. It changes while a long train goes by: clouds move and
    the light changes, so it is followed, the sky quickly and everything darker slowly. Sky that
    is covered changes as the sky just above the train does. Branches are known by their pattern,
    which stays when the camera changes its exposure."""

    SKY = 140
    """The background is sky where even its darkest colour channel is brighter than this."""

    def __init__(self, picture: np.ndarray, change: int) -> None:
        self.now = cv2.GaussianBlur(picture, (3, 3), 0).astype(np.float32)
        self.change = change
        self.near = round(0.4 * PPM)

    def top(self, view: np.ndarray) -> np.ndarray:
        """The highest row of the train in every column of this picture; follows the change."""
        apart = cv2.GaussianBlur(view, (3, 3), 0).astype(np.float32) - self.now
        train = (np.abs(apart).max(axis=2) >= self.change).astype(np.uint8)
        same = np.zeros(len(view), bool)
        for first in range(0, len(view) - self.near + 1, self.near):
            band = slice(first, first + self.near)
            now, then = (cv2.cvtColor(p[band].astype(np.float32), cv2.COLOR_BGR2GRAY)
                         for p in (self.now + apart, self.now))
            if min(now.std(), then.std()) > 8 and cv2.matchTemplate(
                    now, then, cv2.TM_CCOEFF_NORMED)[0, 0] > 0.75:
                same[band] = True
        train[same] = 0
        solid = cv2.erode(train, np.ones((3, 3), np.uint8), anchor=(1, 0), borderValue=0)
        rows = np.arange(len(view))[:, None]
        top = np.where(solid.any(axis=0), solid.argmax(axis=0), len(view))
        free = rows < top[None]
        above = free & (rows >= top[None] - self.near)
        sky = self.now.min(axis=2) > self.SKY
        if above.any():
            step = (apart * above[..., None]).sum(axis=0) / np.maximum(above.sum(axis=0),
                                                                       1)[:, None]
            self.now[sky & ~free] += np.clip(np.median(step, axis=0), -2, 2)
        most = np.where(sky, 3.0, 0.7)[..., None]
        most[same] = 255
        self.now += np.clip(apart, -most, most) * free[..., None]
        return top


class Strip:
    """The side of the train as one long picture, put together from one column of every frame."""

    LOW, HIGH, PPM = LOW, HIGH, PPM

    def __init__(self, view: SideView, slit_x: float, travel: np.ndarray, rules: TrainRules,
                 background: np.ndarray | None) -> None:
        self.at = float(view.along(slit_x))
        middle = (travel[1:] + travel[:-1]) / 2
        self.cuts = self.at - np.concatenate([travel[:1], middle, travel[-1:]])
        self.origin = float(self.cuts.min())
        length = float(self.cuts.max()) - self.origin
        half = float(np.abs(np.diff(self.cuts)).max(initial=0.0)) / 2 + 0.1
        self.colour = Window(view, self.at - half, self.at + half, LOW, HIGH, PPM)
        self.grey = Window(view, self.at - half, self.at + half, BogieFilter.LOW,
                           BogieFilter.HIGH, BogieFilter.PPM)
        self.half, self.travel = half, travel
        self.picture = np.full((self.colour.shape[0], int(length * PPM) + 1, 3), DARK, np.uint8)
        self.low = np.zeros((self.grey.shape[0], int(length * BogieFilter.PPM) + 1), np.uint8)
        self.tops = np.zeros(self.picture.shape[1], np.float32)
        self.behind = None if background is None else Behind(
            self.colour.take(background), rules.background_change)

    def add(self, frame: np.ndarray, index: int) -> None:
        a, b = sorted(self.cuts[index:index + 2])
        if b - a < 1e-6:
            return

        def columns(ppm: float) -> tuple[slice, slice]:
            first, last = (int(np.ceil((p - self.origin) * ppm - 0.5)) for p in (a, b))
            shift = round((self.origin - (self.at - self.half - self.travel[index])) * ppm)
            return slice(first, last), slice(first + shift, last + shift)

        to, out = columns(PPM)
        if to.stop > to.start:
            view = self.colour.take(frame)
            self.picture[:, to] = view[:, out]
            if self.behind is not None:
                self.tops[to] = self.behind.top(view)[out]
        to, out = columns(BogieFilter.PPM)
        if to.stop > to.start:
            self.low[:, to] = cv2.cvtColor(self.grey.take(frame), cv2.COLOR_BGR2GRAY)[:, out]

    def skyline(self) -> np.ndarray:
        """The highest row of the train in every column; the picture's height where it is not."""
        height = self.picture.shape[0]
        top = median_filter(self.tops, 2 * round(0.35 * PPM) + 1)
        return np.where(top < height + round((LOW - 0.25) * PPM), top, height).astype(int)

    def ends(self, top: np.ndarray) -> tuple[float, float] | None:
        """Where the train begins and ends, in metres on the train."""
        if self.behind is None:
            return self.origin, self.origin + self.picture.shape[1] / PPM
        floor = self.picture.shape[0] + round(LOW * PPM)
        there = top < floor - round(0.9 * PPM)
        run = np.convolve(there, np.ones(PPM) / PPM, "same") > 0.7
        if not run.any():
            return None
        columns = np.flatnonzero(run & there)
        return (self.origin + float(columns[0]) / PPM,
                self.origin + float(columns[-1] + 1) / PPM)

    def cut_out(self, top: np.ndarray) -> None:
        """Blacken what is behind the train: the same trees in every column."""
        if self.behind is None:
            return
        rows = np.arange(self.picture.shape[0])[:, None]
        show = np.clip((rows - top[None] + 1.5) / 2, 0, 1)[..., None]
        rail = rows >= self.picture.shape[0] + round(LOW * PPM) - round(0.1 * PPM)
        show = np.maximum(show, rail[..., None])
        self.picture = (self.picture * show + np.array(DARK) * (1 - show)).astype(np.uint8)


class TrainPipeline(OfflinePipeline):
    def __init__(self, config: TrainConfig, model: TextModel | None = None) -> None:
        self.config = config
        self.model = model or TextSpotter(config.model, config.recognizer)
        self.bogies = BogieFilter.load(HERE / "bogies.npz")
        self.kinds = KindFilter.load(HERE / "kinds.npz")

    # -- the first time through: how far the train moved --------------------------------------

    def start(self, info: VideoInfo) -> None:
        self.info = info
        rules = self.config.train
        self.view = self.config.side.view(info.width, info.height)
        self.slit = rules.slit * info.width
        self.reach = self.view.reach(*(x * info.width for x in rules.seen))
        self.meter = StepMeter(self.view, *self.reach, rules.fastest_kmh / 3.6 / info.fps)
        self.rows_: list[np.ndarray] = []
        self.stills: deque[np.ndarray] = deque(maxlen=STILLS)
        self.frames = 0
        self.moved = False
        self.cars: list[Car] = []
        self.rows: list[dict] = []
        self.maker: PageMaker | None = None

    def observe(self, frame: np.ndarray, index: int, time_s: float) -> None:
        self.frames = index + 1
        row = self.meter.add(frame)
        self.rows_.append(row)
        self.moved |= index > 0 and row[len(row) // 2] < 0.6
        # The empty track, for telling the train from what is behind it: the last still pictures
        # before the train, or the first ones after it.
        if row[len(row) // 2] > 0.985 and index % max(1, round(self.info.fps / 4)) == 0 \
                and not (self.moved and len(self.stills) == STILLS):
            self.stills.append(cv2.resize(frame, None, fx=0.5, fy=0.5,
                                          interpolation=cv2.INTER_AREA))

    # -- the second time: unroll it and read it ------------------------------------------------

    def render(self, source: Path) -> Iterator[np.ndarray]:
        info, rules = self.info, self.config.train
        self.steps = train_steps(np.array(self.rows_),
                                 max(1, round(rules.smooth_s * info.fps)))
        self.travel = np.cumsum(self.steps)
        self.way = 1 if self.frames and self.travel[-1] >= 0 else -1
        empty = None
        if self.stills:
            empty = cv2.resize(np.median(np.stack(self.stills), axis=0).astype(np.uint8),
                               info.resolution_wh, interpolation=cv2.INTER_LINEAR)
        page = self.config.page
        self.maker = None if page is None else PageMaker(page, info)
        if not self.frames or not np.any(self.steps):
            for index, frame in enumerate(replay_frames(source, self.frames)):
                if self.maker is not None:
                    self.maker.add(frame, index)
                yield frame
            return
        strip = Strip(self.view, self.slit, self.travel, rules, empty)
        self.reader = reader = Reader(self.model, self.view, self.reach, rules)
        for index, frame in enumerate(replay_frames(source, self.frames)):
            strip.add(frame, index)
            reader.look(frame, index, float(self.travel[index]), self.steps[index] != 0)
            if self.maker is not None:
                self.maker.add(frame, index)
        self.strip, self.words = strip, reader.words
        self._make_list()
        for index, frame in enumerate(replay_frames(source, self.frames)):
            for row in self.rows:
                if row["mark_frame"] == index:
                    row["mark_photo"] = self._mark_photo(frame, row, index)
            yield self._draw(frame, index)

    def _make_list(self) -> None:
        """The cars from the front of the train to its end, each with all that is known of it."""
        rules, strip = self.config.train, self.strip
        top = strip.skyline()
        ends = strip.ends(top)
        self.found = [(p + strip.origin, score) for p, score in self.bogies.find(strip.low)]
        # Still at the slit and moving when the recording begins or ends: there is more of it.
        there = [strip.behind is None or (part < strip.picture.shape[0] - PPM).mean() > 0.5
                 for part in (top[:PPM], top[-PPM:])][::self.way]
        cut_off = (bool(self.steps[1:3].any() and there[1]),
                   bool(self.steps[-2:].any() and there[0]))
        self.cars = [] if ends is None else cars_from_bogies(
            [p for p, _ in self.found], *ends, rules.rules(),
            cut_off if self.way < 0 else cut_off[::-1])
        if not self.cars:
            return
        ends = min(c.left for c in self.cars), max(c.right for c in self.cars)
        if self.way > 0:
            self.cars.reverse()
        self.ends = ends
        # At an angle, the end of the farther car shows in the gap: cut nearer to the camera.
        toward = 0.5 if self.view.vx < self.slit else -0.5
        self.rows = []
        for number, car in enumerate(self.cars, start=1):
            words = [w for w in self.words
                     if car.left + toward <= (w.left + w.right) / 2 < car.right + toward]
            self.rows.append(self._describe(number, car, words, top))
        strip.cut_out(top)
        self.top = top

    def _describe(self, number: int, car: Car, words: list[Word], top: np.ndarray) -> dict:
        rules, info = self.config.train, self.info
        words, depth = steady(words, self.strip.at)
        texts: list[Text] = gather(words)
        kind, certain = self.kinds.name(self.strip.picture, top, PPM, LOW,
                                        car.left - self.strip.origin,
                                        car.right - self.strip.origin,
                                        engine=not car.bogies)
        checks = list(car.checks)
        marks, boxes = find_marks(texts, rules.least_letter_m), []
        if not car.bogies:
            if kind == "engine":
                checks.remove("no bogies")
            kind = "engine"
            mark = engine_number(texts)
            marks, places, others = [mark] if mark else [], 1, []
        else:
            if kind == "container car":     # its own number is on the frame, below the boxes
                boxes = container_codes(marks)
                marks = [m for m in marks if m.high < FRAME_M and m.letters[-1] != "U"]
            mark, places, others = choose_mark(marks)
        if mark is None:
            checks.append("no number")
        elif (car.bogies and mark.doubtful or one_letter_apart(mark.name, others)
              or places < 2 and (mark.reads < rules.sure_reads
                                 or mark.confidence < rules.sure_confidence)):
            checks.append("unsure number")
        shown = {t.key for m in marks for t in m.texts}
        also = dict.fromkeys(t.text for t in sorted(texts, key=lambda t: -t.height)
                             if t.key not in shown and t.confidence > 0.9 and t.reads >= 2
                             and len(t.key) >= 3)
        passes = np.interp((car.left + car.right) / 2 * self.way,
                           *self._passing(), left=np.nan, right=np.nan)
        return {
            "car": number, "mark": mark.name if mark else "", "places": places if mark else 0,
            "reads": mark.reads if mark else 0,
            "confidence": round(mark.confidence, 3) if mark else None,
            "or": others, "kind": kind, "kind_sure": round(certain, 2),
            "length_m": round(car.length, 1), "units": car.units, "axles": 2 * len(car.bogies),
            "passes_s": None if np.isnan(passes) else round(float(passes) / info.fps, 2),
            "check": checks, "containers": boxes,
            "texts": list(also)[:8],
            "mark_box": [mark.left, mark.right, mark.low, mark.high, depth] if mark else None,
            "mark_frame": max(mark.texts, key=lambda t: t.height).best.frame if mark else None,
            "mark_photo": b"",
        }

    def _passing(self) -> tuple[np.ndarray, np.ndarray]:
        """Place on the train in the direction of travel, falling, against the frame number."""
        place = (self.strip.at - self.travel) * self.way
        return place[::-1], np.arange(self.frames)[::-1].astype(float)

    def _mark_photo(self, frame: np.ndarray, row: dict, index: int) -> bytes:
        left, right, low, high, depth = row["mark_box"]
        pad, at = 0.25, self.strip.at
        a, b = (at + (place + float(self.travel[index]) - at) * depth for place in (left, right))
        a, b = max(a - pad, self.reach[0]), min(b + pad, self.reach[1])
        if b - a < 0.2:
            return b""
        ppm = min(READ_PPM, 420 / (b - a))
        picture = Window(self.view, a, b, low - pad, high + pad, ppm).take(frame, cv2.INTER_AREA)
        return cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 84])[1].tobytes()

    # -- the third time: draw it ---------------------------------------------------------------

    def _draw(self, frame: np.ndarray, index: int) -> np.ndarray:
        out = frame.copy()
        info, moved = self.info, float(self.travel[index])
        far, near = self.view.reach(0.36 * info.width if self.view.vx < self.slit else 0.02
                                    * info.width, 0.995 * info.width)
        size = max(2, round(info.height / 400))
        for car, row in zip(self.cars, self.rows, strict=True):
            a, b = car.left + moved, car.right + moved
            if b < far or a > near:
                continue
            ink = AMBER if row["check"] else VIOLET
            for place in (a, b):
                if far < place < near:
                    x = float(self.view.x(place))
                    y0, y1 = (round(float(self.view.y(x, up))) for up in (0.0, 1.1))
                    cv2.line(out, (round(x), y0), (round(x), y1), ink, size, cv2.LINE_AA)
            middle = min(max((a + b) / 2, far), near)
            x = float(self.view.x(middle))
            if x - self.view.vx < 0.16 * info.width:
                continue
            name = row["mark"] or row["kind"]
            draw_tag(out, f"{row['car']}  {name}", (round(min(x, 0.93 * info.width)), round(float(
                self.view.y(x, -0.25)))), color=ink)
        self._draw_strip(out, index)
        done = [r for r in self.rows if r["passes_s"] is not None
                and r["passes_s"] * info.fps <= index]
        speed = abs(self.steps[index]) * info.fps * 3.6
        draw_panel(out, [["cars", len(done)], ["speed", f"{speed:.0f} km/h"],
                         ["last", (done[-1]["mark"] or done[-1]["kind"]) if done else "-"]],
                   title="Train register", anchor="top-left", opacity=0.9)
        return out

    def _draw_strip(self, out: np.ndarray, index: int) -> None:
        """The part of the unrolled train that has gone by, along the lower edge."""
        height = round(0.13 * out.shape[0])
        picture = self.strip.picture
        scale = height / picture.shape[0]
        wide = round(out.shape[1] / scale)
        column = int((self.strip.at - float(self.travel[index]) - self.strip.origin) * PPM)
        band = np.full((picture.shape[0], wide, 3), DARK, np.uint8)
        if self.way > 0:                     # the newest part is at the left end
            part = picture[:, max(0, column):column + wide]
            band[:, :part.shape[1]] = part
        else:
            part = picture[:, max(0, column - wide):max(0, column)]
            band[:, wide - part.shape[1]:] = part
        out[-height:] = cv2.resize(band, (out.shape[1], height), interpolation=cv2.INTER_AREA)
        cv2.line(out, (0, out.shape[0] - height), (out.shape[1], out.shape[0] - height), VIOLET, 2)

    # -- results -------------------------------------------------------------------------------

    def table(self) -> list[dict]:
        return [{"car": r["car"], "mark": r["mark"], "kind": r["kind"],
                 "length_m": r["length_m"], "units": r["units"], "axles": r["axles"] or "",
                 "passes_s": "" if r["passes_s"] is None else r["passes_s"],
                 "containers": " ".join(r["containers"]), "to_check": ", ".join(r["check"]),
                 "also_read": " / ".join(r["texts"])} for r in self.rows]

    def summary(self) -> dict:
        moving = np.abs(self.steps[self.steps != 0]) * self.info.fps * 3.6 \
            if self.rows else np.zeros(0)
        kinds: dict[str, int] = {}
        for row in self.rows:
            kinds[row["kind"]] = kinds.get(row["kind"], 0) + 1
        return {
            "model": {"detector": self.config.model.weights,
                      "recognizer": self.config.recognizer.weights, "device": self.model.device,
                      "recognizer_device": self.model.recognizer_device},
            "train": {"cars": len(self.rows), "by_kind": kinds,
                      "length_m": round(self.ends[1] - self.ends[0]) if self.rows else 0,
                      "way": "right" if self.rows and self.way > 0 else "left",
                      "speed_kmh": round(float(np.median(moving)), 1) if len(moving) else 0.0,
                      "with_number": sum(bool(r["mark"]) for r in self.rows),
                      "to_check": sum(bool(r["check"]) for r in self.rows)},
            "seconds": round(self.frames / self.info.fps, 2),
            "cars": [{k: v for k, v in r.items() if not k.startswith("mark_")}
                     for r in self.rows],
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        files = {}
        if self.rows:
            files["unrolled train"] = output_dir / f"{stem}_train.jpg"
            wide = 65000                     # the longest a JPEG can be is 65,535
            picture = self.strip.picture
            scale = min(1.0, wide / picture.shape[1])
            small = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            files["unrolled train"].write_bytes(
                cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())
        if self.maker is None:
            return files
        made = self.maker.finish(output_dir / f"{stem}_cars.html", self)
        files["register"] = made["page"]
        if "video" in made:
            files["register video"] = made["video"]
        return files


class Reader:
    """Reads the side of the train while it passes, and gives every word its place on it."""

    def __init__(self, model: TextModel, view: SideView, reach: tuple[float, float],
                 rules: TrainRules) -> None:
        self.model = model
        # The far part is small in the picture; reading starts where a metre has enough pixels.
        self.left, self.right = reach
        if view.vx < view.x(reach[0]):
            self.left = max(self.left, self.right - 9.0)
        else:
            self.right = min(self.right, self.left + 9.0)
        self.window = Window(view, self.left, self.right, -0.1, 6.2, READ_PPM)
        self.every = (self.right - self.left) / rules.looks
        self.words: list[Word] = []
        self.known: list[Word] = []
        self.last: float | None = None

    def look(self, frame: np.ndarray, index: int, travel: float, moving: bool) -> None:
        if not moving or self.last is not None and abs(travel - self.last) < self.every:
            return
        self.last = travel
        view = self.window.take(frame, cv2.INTER_CUBIC)
        corners, _ = self.model.detect(view)
        self.known = [w for w in self.known
                      if w.right + travel > self.left - 1 and w.left + travel < self.right + 1]
        ask, places = [], []
        for box in np.asarray(corners).reshape(-1, 4, 2):
            (x0, y0), (x1, y1) = box.min(axis=0), box.max(axis=0)
            ppm = self.window.ppm
            if y1 - y0 < 0.09 * ppm or x0 < 0.05 * ppm or x1 > view.shape[1] - 0.05 * ppm:
                continue                     # too small, or cut off at the edge
            place = (self.left + x0 / ppm - travel, self.left + x1 / ppm - travel,
                     self.window.high - y1 / ppm, self.window.high - y0 / ppm)
            if sum(abs(w.left - place[0]) < 0.12 + 0.07 * abs(travel - w.travel)
                   and abs((w.right - w.left) / (place[1] - place[0]) - 1) < 0.12
                   and abs(w.low - place[2]) < 0.1 for w in self.known) >= 2:
                continue                     # read twice without doubt
            ask.append(box)
            places.append(place)
        if not ask:
            return
        for (text, confidence), place in zip(
                self.model.read_boxes(view, np.stack(ask)), places, strict=True):
            if not text.strip():
                continue
            word = Word(text, confidence, *(float(v) for v in place), index, travel)
            self.words.append(word)
            if confidence > 0.93:
                self.known.append(word)


__all__ = ["Mark", "TrainConfig", "TrainPipeline"]
