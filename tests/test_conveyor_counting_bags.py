"""The baggage register of the conveyor counter: a drawn belt with bags of known places, colours
and times, people in front of it, and a run with a fake model that writes the page (no weights are
loaded)."""

from __future__ import annotations

import base64
import csv
import json
import re
import sys

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import PROJECTS_DIR, load_project_module

from core.config import load_config
from core.runner import run_pipeline
from core.video import VideoWriter

logic = load_project_module("conveyor-counting", "bags")
pages = load_project_module("conveyor-counting", "bag_page")
register = load_project_module("conveyor-counting", "bag_pipeline")

FPS, WIDTH, HEIGHT, LINE = 30.0, 320, 120, 160
CONFIG = PROJECTS_DIR / "conveyor-counting" / "config-bags.yaml"


def ride(place: float, wide: float, travel, track: int = 1, frames=None, y=(30, 80),
         hidden: float = 0.0) -> list:
    """What a model sees of a bag that lies at ``place`` on the belt."""
    seen = []
    for k in range(len(travel)) if frames is None else frames:
        x0, x1 = max(0.0, place + travel[k]), min(float(WIDTH), place + wide + travel[k])
        if x1 - x0 > 5:
            seen.append(logic.Seen(k, track, (x0, y[0], x1, y[1]), 0.9, hidden))
    return seen


def even(frames: int = 240, speed: float = 4.0) -> np.ndarray:
    return np.arange(frames) * speed


def bags_of(seen, travel, **rules) -> list:
    return logic.find_bags(seen, travel, WIDTH, FPS, LINE, logic.BagRules(**rules))


# ---------------------------------------------------------------- how far the belt has moved


@pytest.mark.parametrize("speed", [4.0, -4.0])
def test_the_belt_moves_as_its_bags_do(speed):
    travel = even(speed=speed)
    seen = [s for n, place in enumerate((100, -200, -500, 400, 700))
            for s in ride(place, 60, travel, n)]
    assert logic.belt_travel(seen, 240, WIDTH, 10) == pytest.approx(travel, abs=1)


def test_a_belt_that_stops_and_a_stretch_without_bags():
    speed = np.r_[np.full(60, 4.0), np.zeros(30), np.full(120, 4.0)]
    travel = np.cumsum(np.r_[0, speed[1:]])
    seen = ride(-10, 50, travel, 1, range(0, 100)) + ride(-420, 50, travel, 2)
    found = logic.belt_travel(seen, len(travel), WIDTH, 2)
    assert np.abs(found - travel).max() < 12
    assert found[85] - found[65] == pytest.approx(0, abs=0.1)


def test_somebody_who_runs_past_does_not_move_the_belt():
    travel = even()
    runner = ride(-300, 40, even(speed=11.0), 9, range(100, 130))
    seen = ride(100, 60, travel, 1) + runner
    assert logic.belt_travel(seen, 240, WIDTH, 5) == pytest.approx(travel, abs=2)


def test_nothing_on_the_belt():
    assert not logic.belt_travel([], 50, WIDTH, 5).any()
    assert bags_of([], np.zeros(50)) == []
    assert len(logic.belt_travel([], 0, WIDTH, 5)) == 0
    assert logic.passing(10, np.zeros(0), LINE) is None


# ---------------------------------------------------------------- what is a bag


def test_a_bag_that_is_lost_behind_somebody_stays_one_bag():
    travel = even()
    bag, = bags_of(ride(0, 80, travel, 1, range(0, 20)) + ride(0, 80, travel, 7, range(45, 80)),
                   travel)
    assert (bag.left, bag.right) == (0, 80)
    assert bag.passes == pytest.approx((LINE - 40) / 4)           # though nobody saw it there
    assert bag.hidden_at(bag.passes, 3, WIDTH) and not bag.hidden_at(10, 3, WIDTH)


def test_bags_are_in_the_order_in_which_they_pass_the_line():
    travel = even()
    found = bags_of([*ride(-300, 80, travel, 1), *ride(200, 60, travel, 2),
                     *ride(-100, 70, travel, 3)], travel)
    assert [round(bag.left) for bag in found] == [200, -100, -300]
    assert found[0].passes is None                                 # it was past it already
    assert [round(bag.passes, 1) for bag in found[1:]] == [56.2, 105.0]
    left = even(speed=-4.0)
    found = bags_of([*ride(100, 60, left, 1), *ride(300, 60, left, 2)], left)
    assert [round(bag.left) for bag in found] == [100, 300] and found[0].passes is None


def test_a_case_that_somebody_carries_is_not_on_the_belt():
    travel = even()
    carried = ride(0, 60, even(speed=1.5), 5, range(0, 120))
    assert len(bags_of(ride(-200, 60, travel, 1) + carried, travel)) == 1
    assert bags_of(ride(0, 80, travel, 1, range(0, 8)), travel) == []        # a flicker


def test_a_part_of_a_bag_is_not_a_second_bag_but_a_bag_behind_it_is():
    travel = even()
    bag = ride(-100, 100, travel, 1)
    part = ride(-90, 70, travel, 2, y=(60, 80))
    assert len(bags_of(bag + part, travel)) == 1
    behind = ride(-80, 90, travel, 3, y=(0, 40))
    assert len(bags_of(bag + behind, travel)) == 2


def test_a_bag_cut_off_by_the_picture_the_whole_time():
    still = np.zeros(60)
    bag, = bags_of([logic.Seen(k, 1, (0, 30, 50, 80)) for k in range(60)], still)
    assert (bag.left, bag.right, bag.passes) == (0, 50, None)


def test_the_best_picture_is_whole_and_clear():
    travel = even()
    seen = ride(-60, 80, travel, 1)
    behind = [logic.Seen(s.frame, 1, s.box, 0.9, 0.5) if 30 <= s.frame < 50 else s for s in seen]
    best, *_ = logic.best_views(behind, WIDTH, 3)
    assert best.hidden == 0 and best.box[0] > 3 and best.box[2] < WIDTH - 3
    # What shows beside a person is a narrower box, even when no person was found.
    piece = logic.Seen(60, 1, (140, 30, 180, 80), 0.9)          # and it is right in the middle
    assert piece not in logic.best_views([*seen[20:25], piece], WIDTH, 5)
    bag, = bags_of(seen, travel)
    x0, y0, x1, y1 = seen[40].box
    assert bag.clear(seen[40], WIDTH)
    assert not bag.clear(logic.Seen(40, 1, (x0, y0, x0 + 40, y1)), WIDTH)


# ---------------------------------------------------------------- colour, size, alike


def as_lab(rgb) -> np.ndarray:
    bgr = np.array([[rgb[::-1]]], np.float32) / 255
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[0, 0]


@pytest.mark.parametrize(("rgb", "word"), [
    ((25, 25, 28), "black"), ((130, 132, 138), "grey"), ((240, 240, 240), "white"),
    ((30, 70, 190), "blue"), ((40, 130, 100), "green"), ((190, 40, 45), "red"),
    ((120, 50, 125), "purple"), ((170, 145, 110), "brown"), ((235, 180, 40), "yellow")])
def test_the_word_for_a_colour(rgb, word):
    assert logic.colour_words(as_lab(rgb))[0] == word


def test_two_words_for_a_colour_between_them():
    assert logic.colour_words((20, 0, -8)) == ["black", "blue"]
    assert logic.colour_words((20, 0, -10)) == ["blue", "black"]
    assert logic.colour_words((20, 0, -30)) == ["blue"]


def test_the_lit_part_of_a_bag_says_its_colour():
    lab = np.array([[8, 1, -2]] * 45 + [[45, 30, 12]] * 53 + [[99, 0, 0]] * 2, float)
    assert logic.lit_colour(lab) == (45, 30, 12)
    assert logic.lit_colour(np.empty((0, 3))) == (50, 0, 0)


def test_cold_light_does_not_make_a_grey_bag_blue():
    light = np.array([255, 205, 180]) / 255             # BGR: bluish
    frame = np.empty((100, 200, 3), np.uint8)
    frame[:] = np.clip(200 * light, 0, 255)
    mask = np.zeros((100, 200), bool)
    mask[10:90, 60:140] = True
    frame[mask] = np.clip(170 * light, 0, 255)
    pixels = register.surface(frame, mask, np.array([60, 10, 140, 90]))
    assert logic.colour_words(logic.lit_colour(pixels)) == ["grey"]
    assert not len(register.surface(frame, None, np.array([50, 50, 50, 60])))


def test_size_next_to_the_others_and_what_looks_alike():
    areas = [50, 100, 100, 100, 140]
    assert [logic.size_word(a, areas) for a in areas[::2]] == ["small", "medium", "large"]
    assert logic.alike((40, 10, 10), (40, 10, 10), (90, 40), (90, 40)) == 0
    assert logic.alike((30, 10, 10), (50, 10, 10), (90, 40), (90, 40)) < pages.ALIKE   # the lamps
    assert logic.alike((40, 10, 10), (40, 10, -10), (90, 40), (90, 40)) > pages.ALIKE
    assert logic.alike((40, 10, 10), (40, 10, 10), (90, 40), (60, 40)) > pages.ALIKE


# ---------------------------------------------------------------- the unrolled belt


@pytest.mark.parametrize("speed", [4.0, -4.0])
def test_the_belt_unrolled_is_the_belt(speed, monkeypatch):
    monkeypatch.setattr(logic.Unroller, "PIECE", 200)
    travel = np.cumsum(np.r_[0, np.where(np.arange(149) % 50 < 40, speed, 0)])
    rng = np.random.default_rng(1)
    length = WIDTH + int(abs(travel[-1]))
    belt = np.repeat(rng.integers(0, 255, (1, length, 3), np.uint8), 40, axis=0)
    first = int(max(0, travel[-1]))                       # x of the picture on the belt at frame 0
    pieces, waiting = {}, []
    unroller = logic.Unroller(travel, LINE, WIDTH, 5, 35, pieces.__setitem__)
    for k, moved in enumerate(travel):
        at = first - int(moved)
        unroller.add(belt[:, at:at + WIDTH], k)
        waiting.append(len(unroller._open))
    unroller.finish()
    assert (np.hstack([pieces[n] for n in sorted(pieces)]) == belt[5:35]).all()
    assert unroller.left == -first and max(waiting) <= 4              # it does not pile up


# ---------------------------------------------------------------- the whole program


COLOURS = [(200, 60, 30), (40, 40, 190), (25, 25, 25)]      # BGR: blue, red, black
PLACES = [200, 20, -200]


def film(path) -> None:
    travel = even(110)
    with VideoWriter(path, FPS) as writer:
        for k in range(110):
            frame = np.full((HEIGHT, WIDTH, 3), 150, np.uint8)
            for place, colour in zip(PLACES, COLOURS, strict=True):
                x0, x1 = (round(np.clip(place + d + travel[k], 0, WIDTH)) for d in (0, 70))
                frame[30:80, x0:x1] = colour
            if 15 <= k < 40:                                 # somebody in front of the line
                frame[:, 130:230] = (90, 160, 90)
            writer.write(frame)


class Watcher:
    """A fake model: finds the drawn bags by their colour, and the person."""

    class_names = {0: "person", 28: "suitcase"}
    device = "cpu"

    def predict(self, frame):
        boxes, classes, masks = [], [], []
        person = np.abs(frame.astype(int) - (90, 160, 90)).max(axis=2) < 25
        for colour, kind in [(None, 0), *((c, 28) for c in COLOURS)]:
            mask = person if colour is None \
                else np.abs(frame.astype(int) - colour).max(axis=2) < 25
            mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5)))
            if mask.sum() < 200:
                continue
            y, x = np.nonzero(mask)
            boxes.append([x.min(), y.min(), x.max() + 1, y.max() + 1])
            classes.append(kind)
            masks.append(mask.astype(bool))
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(xyxy=np.array(boxes, float), confidence=np.full(len(boxes), 0.9),
                             class_id=np.array(classes), mask=np.array(masks))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("bags")
    film(folder / "belt.mp4")
    config = load_config(CONFIG, register.BagConfig, {"page.width": 320, "page.note": "a drawing"})
    result = run_pipeline(register.BagPipeline(config, Watcher()), folder / "belt.mp4", folder)
    return folder, result


def test_every_bag_with_its_colour_and_time(run):
    folder, result = run
    with (folder / "belt_summary.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["colour"] for row in rows] == ["blue", "red", "black"]
    assert rows[0]["passes_s"] == ""
    assert float(rows[1]["passes_s"]) == pytest.approx((160 - 55) / 4 / FPS, abs=0.1)
    assert [row["to_check"] for row in rows] == ["", "hidden", ""]
    totals = result.summary["totals"]
    assert (totals["bags"], totals["to_check"]) == (3, 1)
    assert result.summary["belt"]["way"] == "right"
    assert result.summary["belt"]["speed_px_s"] == pytest.approx(120, rel=0.05)


def page_data(path) -> dict:
    text = path.read_text(encoding="utf-8")
    assert "/*DATA*/" not in text and "/*THEME*/" not in text and "/*PLAYER.JS*/" not in text
    return json.loads(re.search(r"const DATA=(\{.*\}), CLIP=", text).group(1))


def test_the_page_holds_the_bags_and_the_belt(run):
    folder, _ = run
    data = page_data(folder / "belt_bags.html")
    assert data["note"] == "a drawing" and data["right"] and data["line"] == 160
    assert [b["no"] for b in data["bags"]] == [1, 2, 3]
    assert [b["before"] for b in data["bags"]] == [True, False, False]
    assert [round(b["left"], -1) for b in data["bags"]] == PLACES
    assert data["bags"][1]["asks"] == [pages.CHECKS["hidden"]]
    assert data["bags"][1]["hidden"] and not data["bags"][2]["hidden"]
    for bag in data["bags"]:
        assert base64.b64decode(bag["photo"])[:2] == b"\xff\xd8"
    belt = data["belt"]
    long = np.hstack([cv2.imdecode(np.frombuffer(base64.b64decode(p), np.uint8), 1)
                      for p in belt["pieces"]])
    assert long.shape[1] / long.shape[0] == pytest.approx(belt["width"] / belt["height"], rel=0.03)
    middle = round((-200 + 35 - belt["left"]) / belt["width"] * long.shape[1])
    assert long[long.shape[0] // 2, middle].max() < 60            # the black bag is where it says


def test_no_bags_at_all(tmp_path):
    with VideoWriter(tmp_path / "empty.mp4", FPS) as writer:
        for _ in range(12):
            writer.write(np.full((HEIGHT, WIDTH, 3), 150, np.uint8))
    config = load_config(CONFIG, register.BagConfig, {})
    result = run_pipeline(register.BagPipeline(config, Watcher()), tmp_path / "empty.mp4", tmp_path)
    assert result.summary["totals"]["bags"] == 0
    data = page_data(tmp_path / "empty_bags.html")
    assert data["bags"] == [] and data["belt"]["pieces"]


def test_without_a_page(tmp_path):
    film(tmp_path / "belt.mp4")
    config = load_config(CONFIG, register.BagConfig, {}).model_copy(update={"page": None})
    run_pipeline(register.BagPipeline(config, Watcher()), tmp_path / "belt.mp4", tmp_path)
    assert not list(tmp_path.glob("*.html"))


def test_the_command_line_and_the_app(monkeypatch, capsys):
    command = load_project_module("conveyor-counting", "run")
    assert command.is_register(CONFIG)
    assert not command.is_register(CONFIG.with_name("config.yaml"))
    monkeypatch.setattr(sys, "argv", ["run.py", "--config", str(CONFIG), "--stop-after", "3"])
    with pytest.raises(SystemExit):
        command.main()
    assert "--set belt.line" in capsys.readouterr().err
    page = load_config(CONFIG, register.BagConfig).page
    assert pages.for_own_video(page).note == "" and "Pexels" in page.note
    assert pages.for_own_video(None) is None
    labels = [getattr(b, "label", None)
              for b in load_project_module("conveyor-counting", "app").build_demo().blocks.values()]
    assert {"Count items", "Baggage register"} <= set(labels)
