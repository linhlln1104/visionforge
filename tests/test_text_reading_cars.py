"""The train register: the straightened side view, the train's movement, cars from bogies, reporting
marks from readings, the comparison with a list, and a run over a drawn train seen at an angle
with a fake text model (no weights are loaded)."""

from __future__ import annotations

import csv
import json
import re

import cv2
import numpy as np
import pytest
from conftest import PROJECTS_DIR, load_project_module

from core.config import load_config
from core.runner import run_pipeline
from core.video import VideoWriter

cars = load_project_module("text-reading", "cars")
kinds = load_project_module("text-reading", "car_kinds")
pages = load_project_module("text-reading", "car_page")
register = load_project_module("text-reading", "car_pipeline")

CONFIG = PROJECTS_DIR / "text-reading" / "config-train.yaml"
WIDTH, HEIGHT, FPS = 960, 540, 30.0
VIEW = cars.SideView(vx=256.0, vy=315.0, stretch=2250.0, rise=0.148, eye=1.8)


# ---------------------------------------------------------------- the side of the train


def marks_of(view, height=4.0, x=(420.0, 700.0)):
    top = [(v, float(view.y(v, height))) for v in x]
    rail = [(v, float(view.y(v, 0.0))) for v in x]
    return top, rail, height, x, float(abs(view.along(x[0]) - view.along(x[1])))


def test_two_lines_and_a_length_give_the_view_back():
    found = cars.SideView.from_marks(*marks_of(VIEW))
    for name in ("vx", "vy", "stretch", "rise", "eye"):
        assert getattr(found, name) == pytest.approx(getattr(VIEW, name), rel=1e-6)


def test_the_view_works_with_the_far_end_on_the_right():
    flipped = cars.SideView(WIDTH - VIEW.vx, VIEW.vy, VIEW.stretch, -VIEW.rise, VIEW.eye)
    found = cars.SideView.from_marks(*marks_of(flipped, x=(260.0, 540.0)))
    assert found.stretch == pytest.approx(flipped.stretch)
    assert found.rise == pytest.approx(flipped.rise)
    assert found.eye == pytest.approx(flipped.eye)
    assert found.along(400) > 0 > VIEW.along(400)
    assert found.along(410) > found.along(400)         # places grow to the right in both


def test_a_place_goes_to_the_picture_and_back():
    along = np.array([-20.0, -9.0, -5.0])
    assert VIEW.along(VIEW.x(along)) == pytest.approx(along)
    assert VIEW.y(600.0, 1.8) == pytest.approx(VIEW.vy)      # the height of the eye is level


@pytest.mark.parametrize("top, rail, span, said", [
    ([(0, 0), (100, 0)], [(0, 50), (100, 50)], (10, 20), "parallel"),
    ([(50, 0), (50, 90)], [(0, 50), (100, 60)], (10, 20), "upright"),
    ([(0, 0), (100, 50)], [(0, 100), (100, 50)], (50, 150), "reaches across"),
])
def test_marks_that_make_no_view(top, rail, span, said):
    with pytest.raises(ValueError, match=said):
        cars.SideView.from_marks(top, rail, 4.0, span, 10.0)


# ---------------------------------------------------------------- how far it moved


def likeness(true_steps, reach=30, still=0.55, own=0.8):
    """Rows as StepMeter gives them: a peak at 0 from the background, one from the train."""
    at = np.arange(-reach, reach + 1)
    rows = []
    for step in true_steps:
        row = 1.0 * np.exp(-at ** 2 / 2) if step is None else \
            still * np.exp(-at ** 2 / 2) + own * np.exp(-(at - step) ** 2 / 4)
        rows.append(row)
    return np.array(rows, np.float32)


@pytest.mark.parametrize("step", [17.3, -17.3])
def test_the_step_is_the_trains_even_where_the_background_matches_better(step):
    rows = likeness([None] * 40 + [step] * 80 + [None] * 40)
    rows[70:78] = likeness([step] * 8, still=0.95, own=0.1)       # dark cars: little to match
    steps = cars.train_steps(rows, 10, ppm=25)
    assert steps[60:110] == pytest.approx(step / 25, abs=0.01)
    assert not steps[:28].any() and not steps[-28:].any()


def test_no_frames_no_steps():
    assert len(cars.train_steps(np.zeros((0, 61)), 5)) == 0


# ---------------------------------------------------------------- bogies and cars


def test_bogies_make_cars():
    found = cars.cars_from_bogies([2, 14, 18, 30, 34, 46], 0, 48)
    assert [(c.left, c.right) for c in found] == [(0, 16), (16, 32), (32, 48)]
    assert all(c.units == 1 and not c.checks for c in found)


def test_cars_that_share_bogies_are_one_car():
    [car, after] = cars.cars_from_bogies([2, 19, 36, 53, 57, 70], 0, 72)
    assert car.units == 3 and not car.checks
    assert after.units == 1


def test_a_stretch_without_bogies_is_engines():
    found = cars.cars_from_bogies([47, 59, 63, 75, 101, 113], 0, 115)
    assert [("no bogies" in c.checks) for c in found] == [True, True, False, False, True, False]
    assert [round(c.length) for c in found[:2]] == [22, 22]      # two engines at the end
    for before, after in zip(found, found[1:], strict=False):
        assert before.right == after.left                         # nothing left out


def test_doubtful_cars_are_asked_about():
    found = cars.cars_from_bogies([2, 14, 18, 22, 34, 53, 60], 0, 62)
    assert [c.checks for c in found] == [[], ["one bogie"], ["uneven bogies"]]


def test_what_the_recording_cut_off_is_left_out():
    bogies = [2, 14, 18, 30, 34, 46]
    left = cars.cars_from_bogies(bogies, 0, 47, cut_off=(True, False))
    right = cars.cars_from_bogies(bogies, 0, 75, cut_off=(False, True))
    assert [(c.left, c.right) for c in left] == [(16, 32), (32, 47)]
    assert [(c.left, c.right) for c in right] == [(0, 16), (16, 32)]


def test_a_bogie_far_from_all_others_is_a_mistake():
    found = cars.cars_from_bogies([5, 47, 59, 63, 75], 0, 77)
    assert [bool(c.bogies) for c in found] == [False, False, True, True]


def test_a_train_without_any_bogie():
    assert [c.checks for c in cars.cars_from_bogies([], 0, 45)] == [["no bogies"]] * 2
    assert cars.cars_from_bogies([], 5, 5) == []


def test_the_filter_finds_what_it_was_made_for():
    """Weights that are the pattern itself: the best place is the pattern's middle."""
    rng = np.random.default_rng(3)
    f = cars.BogieFilter
    tall = f.ROWS * f.CELL
    strip = np.full((tall, 2400), 90, np.uint8)
    pattern = cv2.resize(rng.integers(0, 255, (11, 26), np.uint8), (f.COLUMNS * f.CELL, tall),
                         interpolation=cv2.INTER_CUBIC)
    for left in (400, 1600):
        strip[:, left:left + pattern.shape[1]] = pattern
    weights = f.edges(strip)[:, :, 50:50 + f.COLUMNS]
    finder = f(weights, -0.6 * float((weights ** 2).sum()))
    found = [place * f.PPM for place, _ in finder.find(strip)]
    assert found == pytest.approx([400 + 104, 1600 + 104], abs=f.CELL)
    assert finder.find(strip[:, :60]) == []


def test_the_shipped_filters_load():
    here = PROJECTS_DIR / "text-reading"
    assert cars.BogieFilter.load(here / "bogies.npz").find(np.full((88, 900), 80, np.uint8)) == []
    strip = np.full((264, 1000, 3), 90, np.uint8)
    top = np.full(1000, 100)
    name, sure = kinds.KindFilter.load(here / "kinds.npz").name(strip, top, 40, -0.3, 2, 18)
    assert name in kinds.KINDS and 0 < sure <= 1
    assert kinds.KindFilter.load(here / "kinds.npz").name(strip, top, 40, -0.3, 2, 3) == ("", 0.0)


# ---------------------------------------------------------------- what is written on it


def text(what, left, low=2.0, high=2.27, wide=None, reads=3, confidence=0.99):
    wide = 0.17 * len(what) if wide is None else wide
    return cars.Text([cars.Word(what, confidence, left, left + wide, low, high, k)
                      for k in range(reads)])


def names(texts, **options):
    return [m.name for m in cars.find_marks(texts, **options)]


def test_readings_of_one_place_are_one_text():
    words = [cars.Word("7396A", 0.7, 5.02, 5.9, 2.0, 2.3, 1),
             cars.Word("73964", 0.99, 5.0, 5.9, 2.0, 2.3, 2),
             cars.Word("73964", 0.98, 5.05, 5.92, 2.02, 2.31, 3),
             cars.Word("73964", 0.98, 25.05, 25.92, 2.02, 2.31, 3)]      # another car
    found = cars.gather(words)
    assert [(t.text, t.reads) for t in found] == [("73964", 2), ("73964", 1)]
    assert found[0].left == pytest.approx(5.02, abs=0.03)


def test_a_mark_side_by_side_and_one_below_the_other():
    assert names([text("GATX", 1.0), text("203947", 1.95)]) == ["GATX 203947"]
    assert names([text("ELTX", 1.0, 2.45, 2.72), text("3147", 1.05, 2.0, 2.27)]) == ["ELTX 3147"]
    assert names([text("TILX336525", 1.0)]) == ["TILX 336525"]


def test_a_mark_painted_with_gaps():
    split = [text("S", 1.4, 2.35, 2.6, 0.24), text("P", 1.9, 2.35, 2.6, 0.24),
             text("248", 1.0, 1.9, 2.15, 0.66), text("060", 2.0, 1.9, 2.15, 0.66)]
    assert names(split) == ["SP 248060"]


def test_misread_characters_are_put_right_by_their_place():
    assert names([text("D0WX", 1.0), text("21I98", 1.95)]) == ["DOWX 21198"]


def test_a_mark_that_may_lack_a_part_is_doubtful():
    [whole] = cars.find_marks([text("KBSR", 1.0, 2.45, 2.72), text("834318", 1.0)])
    [short] = cars.find_marks([text("SR", 2.0, 2.45, 2.72), text("271", 2.0)])
    [shifted] = cars.find_marks([text("KBSR", 1.0, 2.45, 2.72), text("40", 1.38), text("64", 1.75)])
    assert [m.doubtful for m in (whole, short, shifted)] == [False, True, True]


def test_another_reading_with_one_other_letter():
    assert cars.one_letter_apart("SHOX 51615", ["GATX 1", "SHQX 51615"])
    assert not cars.one_letter_apart("SHPX 211051", ["SHPX 21101", "GATX 210151"])
    assert not cars.one_letter_apart("GATX 10671", [])


def test_a_car_with_bogies_is_no_engine():
    strip, top = np.zeros((600, 2000, 3), np.uint8), np.full(2000, 100)
    size = len(kinds.features(strip, top, 100, 0, 1, 19))
    bias = np.array([1.0 if k == "tank car" else 3.0 if k == "engine" else 0 for k in kinds.KINDS])
    judge = kinds.KindFilter(np.zeros((len(kinds.KINDS), size)), bias)
    assert judge.name(strip, top, 100, 0, 1, 19)[0] == "engine"
    assert judge.name(strip, top, 100, 0, 1, 19, engine=False)[0] == "tank car"


def test_words_that_drift_are_put_in_one_place():
    """The side of a tank is nearer than the plane of the train: 6 % faster in the picture."""
    words = []
    for k, travel in enumerate((0.0, 3.0, 6.0)):
        for what, left in (("GATX", -8.0), ("10666", -7.1)):
            a = -5 + (left + travel + 5) * 1.06 - travel
            words.append(cars.Word(what, 0.99, a, a + 0.8, 2, 2.27, k, travel))
    assert len(cars.gather(words)) > 2
    still, factor = cars.steady(words, at=-5.0)
    assert factor == pytest.approx(1.06, abs=1e-6)
    found = cars.gather(still)
    assert [t.reads for t in found] == [3, 3] and names(found) == ["GATX 10666"]
    assert found[0].left == pytest.approx(-8.0)
    assert cars.steady(words[:2]) == (words[:2], 1.0)


def test_an_engine_and_containers():
    big = [text("2728", 3.0, 3.5, 4.0), text("2728", 14.0), text("8", 5.0), text("53", 9.0)]
    assert cars.engine_number(big).name == "2728"
    assert cars.engine_number([text("53", 1.0)]) is None
    boxes = [text("EMHU", 1.0, 3.5, 3.7), text("273089", 1.9, 3.5, 3.7),
             text("TTAX", 9.0, 0.9, 1.1), text("556625", 9.9, 0.9, 1.1)]
    assert cars.container_codes(cars.find_marks(boxes)) == ["EMHU 273089"]


def test_what_is_not_a_mark():
    assert names([text("LD", 1.0, 1.6, 1.68), text("219700", 1.3, 1.6, 1.68)]) == []   # too small
    assert names([text("CENTER", 1.0), text("FLOW", 2.3)]) == []
    assert names([text("GATX", 1.0), text("203947", 9.0)]) == []                       # far apart
    assert names([text("GATX", 1.0), text("203947", 1.95, 2.0, 2.9)]) == []            # other size
    assert names([text("GATX", 1.0, confidence=0.5), text("203947", 1.95)]) == []


def test_two_places_that_agree_beat_one():
    side = [text("PROX", 1.0), text("48550", 1.95)]
    end = [text("PROX", 15.0, 3.0, 3.2), text("48550", 15.9, 3.0, 3.2)]
    odd = [text("PRQX", 8.0, reads=9), text("99", 8.9, reads=9)]
    mark, places, others = cars.choose_mark(cars.find_marks(side + end + odd))
    assert (mark.name, places, others) == ("PROX 48550", 2, ["PRQX 99"])
    assert cars.choose_mark([]) == (None, 0, [])


def test_container_numbers_carry_a_check_digit():
    assert cars.container_check("CSQU 305438 3")            # the example of ISO 6346
    assert not cars.container_check("CSQU 305438 4")
    assert not cars.container_check("GATX 203947")


# ---------------------------------------------------------------- the list of the yard


def test_the_list_beside_the_train():
    want = ["UP 1", "GATX 203947", "TILX 336525", "DOWX 73964", "ELTX 3147"]
    have = ["UP 1", "TILX 336525", "GATX 203947", "DOWX 78964", "SP 248060"]
    rows = {(r["want"], r["have"]): r["state"] for r in cars.compare(want, have)}
    assert rows[0, 0] == "same" and rows[3, 3] == "near"
    assert rows[None, 4] == "extra" and rows[4, None] == "missing"
    assert sorted(rows.values()).count("moved") == 1 and len(rows) == 6


def test_a_car_without_a_number_may_be_the_one_missing():
    [first, second, third] = cars.compare(["A 1", "BB 22", "CC 33"], ["A 1", "", "CC 33"])
    assert (second["want"], second["have"], second["state"]) == (1, 1, "near")
    assert first["state"] == third["state"] == "same"


def test_leading_zeros_and_spaces_do_not_matter():
    [row] = cars.compare(["dowx 073964"], ["DOWX 73964"])
    assert row["state"] == "same"
    assert cars.compare([], []) == []


# ---------------------------------------------------------------- a drawn train


PPM = 60
CARS = [("ELTX", "3147", 16.0), ("GATX", "203947", 15.0), ("DOWX", "73964", 17.0),
        ("TILX", "336525", 14.0)]
SPEED = 0.6          # metres per frame


def side_picture() -> tuple[np.ndarray, list[tuple[float, float]]]:
    """The train as it really is, its front on the right."""
    total = sum(c[2] for c in CARS)
    picture = np.zeros((round(6 * PPM), round(total * PPM), 3), np.uint8)
    rng = np.random.default_rng(1)
    right, places = total, []
    for n, (_, _, long) in enumerate(CARS):
        a, b = round((right - long + 0.4) * PPM), round((right - 0.4) * PPM)
        rows = slice(round(2 * PPM), round(5 * PPM))
        picture[rows, a:b] = (70 + 30 * n, 150 - 20 * n, 120)
        for x in range(a + 20, b - 20, 37):
            cv2.line(picture, (x, rows.start), (x + int(rng.integers(-9, 9)), rows.stop - 1),
                     tuple(int(v) for v in rng.integers(20, 235, 3)), 3)
        for bogie in (right - long + 2, right - 2):
            cv2.rectangle(picture, (round((bogie - 1) * PPM), 5 * PPM),
                          (round((bogie + 1) * PPM), 6 * PPM - 2), (255, 255, 255), -1)
        places.append((right - long, right))
        right -= long
    return picture, places


def front_at(frame: int, long: float, forward: bool) -> float:
    """Where the right end of the train is: it stands out of sight for 20 frames, then passes."""
    moved = max(0, frame - 20) * SPEED
    return -30 + moved if forward else long + 2 - moved


def film(path, forward=True, frames=170):
    picture, places = side_picture()
    long = picture.shape[1] / PPM
    rng = np.random.default_rng(5)
    empty = cv2.resize(rng.integers(40, 90, (54, 96, 3), np.uint8), (WIDTH, HEIGHT),
                       interpolation=cv2.INTER_CUBIC)
    x, y = np.meshgrid(np.arange(WIDTH, dtype=np.float32), np.arange(HEIGHT, dtype=np.float32))
    right = x > VIEW.vx + 20
    along = np.where(right, VIEW.along(np.where(right, x, 900)), 0)
    up = VIEW.eye - (y - VIEW.vy) / ((np.where(right, x, 900) - VIEW.vx) * VIEW.rise)
    with VideoWriter(path, FPS, 12) as writer:
        for k in range(frames):
            front = front_at(k, long, forward)
            column = ((along - front + long) * PPM).astype(np.float32)
            row = ((6 - up) * PPM).astype(np.float32)
            train = cv2.remap(picture, column, row, cv2.INTER_LINEAR)
            there = right & (column >= 0) & (column < picture.shape[1]) & (row >= 0) \
                & (row < picture.shape[0]) & (train.max(axis=2) > 0)
            writer.write(np.where(there[..., None], train, empty))
    return places


class Reads:
    """A text model that knows where the numbers are from the frame it is asked about."""

    device = recognizer_device = "test"

    def __init__(self, forward: bool, places) -> None:
        self.forward, self.places, self.long = forward, places, places[0][1]
        self.pipeline = None
        self.now = []

    def detect(self, view):
        reader = self.pipeline.reader
        self.now, boxes = [], []
        frame = int(np.searchsorted(np.abs(self.pipeline.travel), abs(reader.last) - 1e-9))
        front = front_at(frame, self.long, self.forward)
        for (left, _), (letters, number, _) in zip(self.places, CARS, strict=True):
            for what, at in ((letters, 1.5), (number, 2.5)):
                a = left + at - self.long + front
                x0, x1 = ((v - reader.left) * reader.window.ppm for v in (a, a + 0.8))
                y0, y1 = ((reader.window.high - v) * reader.window.ppm for v in (2.6, 2.3))
                if x0 >= 0 and x1 < view.shape[1]:
                    boxes.append([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
                    self.now.append((what, 0.99))
        return np.array(boxes, np.float32).reshape(-1, 4, 2), np.full(len(boxes), 0.9)

    def read_boxes(self, view, corners):
        return self.now[:len(corners)] if len(corners) == len(self.now) else \
            [("", 0.0)] * len(corners)


def white_blocks(strip):
    """Stands in for the bogie filter: the drawn bogies are white."""
    there = (strip[40:] > 180).mean(axis=0) > 0.6
    edges = np.flatnonzero(np.diff(np.r_[0, there.astype(int), 0]))
    return [((a + b) / 2 / 60, 1.0) for a, b in zip(edges[::2], edges[1::2], strict=True)
            if b - a > 60]


def run(tmp_path, forward=True, page=True, frames=170):
    places = film(tmp_path / "train.mp4", forward, frames)
    top, rail, height, span, metres = marks_of(VIEW)
    share = [[x / WIDTH, y / HEIGHT] for x, y in top], [[x / WIDTH, y / HEIGHT] for x, y in rail]
    config = load_config(CONFIG, register.TrainConfig, {
        "source": str(tmp_path / "train.mp4"), "side": {
            "top": share[0], "rail": share[1], "top_m": height,
            "span": [x / WIDTH for x in span], "span_m": metres}})
    config = config.model_copy(update={"page": pages.CarPage(
        title="A train", width=480, expected=["ELTX 3147", "GATX 203947"]) if page else None})
    model = Reads(forward, places)
    pipeline = register.TrainPipeline(config, model)
    model.pipeline = pipeline
    pipeline.bogies.find = white_blocks
    return pipeline, run_pipeline(pipeline, tmp_path / "train.mp4", tmp_path / "out"), places


def test_every_car_with_its_number_and_length(tmp_path):
    pipeline, result, places = run(tmp_path)
    rows = list(csv.DictReader(result.table_path.open(encoding="utf-8")))
    assert [r["mark"] for r in rows] == [f"{a} {b}" for a, b, _ in CARS]     # from the front
    # The first and the last car are drawn 0.4 m shorter than their share of the train.
    assert [float(r["length_m"]) for r in rows] == pytest.approx([c[2] for c in CARS], abs=0.7)
    train = result.summary["train"]
    assert train["way"] == "right" and train["with_number"] == 4 and train["cars"] == 4
    assert train["length_m"] == pytest.approx(62, abs=1.5)
    assert train["speed_kmh"] == pytest.approx(SPEED * FPS * 3.6, rel=0.02)
    times = [float(r["passes_s"]) for r in rows]
    assert times == sorted(times)
    assert result.video_path.exists() and result.extras["unrolled train"].exists()


def test_the_page_holds_the_train(tmp_path):
    pipeline, result, _ = run(tmp_path)
    page = result.extras["register"].read_text(encoding="utf-8")
    data = json.loads(re.search(r"const DATA=(\{.*?\}), CLIP=", page, re.S)[1])
    assert data["expected"] == ["ELTX 3147", "GATX 203947"]
    assert [c["mark"] for c in data["cars"]] == [f"{a} {b}" for a, b, _ in CARS]
    assert all(c["photo"] for c in data["cars"]) and data["right"]
    ordered = sorted(data["cars"], key=lambda c: c["left"])
    assert all(a["right"] == pytest.approx(b["left"], abs=0.02)
               for a, b in zip(ordered, ordered[1:], strict=False))
    assert data["cars"][0]["tall"] == pytest.approx(4.0, abs=0.2)
    assert "/*DATA*/" not in page


def test_the_recording_ends_while_the_train_goes_by(tmp_path):
    pipeline, result, _ = run(tmp_path, page=False, frames=100)
    rows = list(csv.DictReader(result.table_path.open(encoding="utf-8")))
    assert [r["mark"] for r in rows] == ["ELTX 3147"]        # the second is not seen whole


def test_a_train_to_the_left(tmp_path):
    _, result, _ = run(tmp_path, forward=False)
    rows = list(csv.DictReader(result.table_path.open(encoding="utf-8")))
    assert result.summary["train"]["way"] == "left"
    assert [r["mark"] for r in rows] == [f"{a} {b}" for a, b, _ in CARS[::-1]]


def test_the_background_is_cut_away(tmp_path):
    pipeline, _, _ = run(tmp_path, page=False)
    sky = pipeline.strip.picture[:20]
    assert (sky == np.array(register.DARK)).all(axis=2).mean() > 0.98


def test_an_empty_track(tmp_path):
    rng = np.random.default_rng(2)
    still = rng.integers(40, 90, (HEIGHT, WIDTH, 3), np.uint8)
    with VideoWriter(tmp_path / "none.mp4", FPS) as writer:
        for _ in range(20):
            writer.write(still)
    config = load_config(CONFIG, register.TrainConfig)
    config = config.model_copy(update={"page": pages.CarPage(width=320)})
    pipeline = register.TrainPipeline(config, Reads(True, [(0, 16.0)] * 4))
    result = run_pipeline(pipeline, tmp_path / "none.mp4", tmp_path / "out")
    assert result.summary["train"]["cars"] == 0 and result.extras["register"].exists()


def test_another_video_gets_no_note_and_no_list():
    page = pages.CarPage(note="the sample", expected=["A 1"], expected_note="made up")
    other = pages.for_own_video(page)
    assert (other.note, other.expected, other.expected_note) == ("", [], "")
    assert pages.for_own_video(None) is None
