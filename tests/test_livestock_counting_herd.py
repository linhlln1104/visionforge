"""The herd check of the livestock counter: finds that become animals, coats and shadows, a drone
that drifts, and a run over a drawn herd with a fake model that writes the page (no weights are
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

logic = load_project_module("livestock-counting", "herd")
ground = load_project_module("livestock-counting", "field")
pages = load_project_module("livestock-counting", "herd_page")
check = load_project_module("livestock-counting", "herd_pipeline")

CONFIG = PROJECTS_DIR / "livestock-counting" / "config-herd.yaml"
BLACK, WHITE = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)


def stand(x: float, y: float, samples=range(20), step=(0.0, 0.0), **more) -> list:
    """The finds of an animal 100 pixels long that makes ``step`` from picture to picture."""
    known = {"length": 100.0, "score": 0.8, "shares": BLACK} | more
    return [logic.Find(k, (x + step[0] * k, y + step[1] * k), **known) for k in samples]


def herd_of(*finds, samples: int = 20, **rules) -> list:
    return logic.follow([f for part in finds for f in part], samples, 0.5, logic.Rules(**rules))


# ---------------------------------------------------------------- finds that become animals


def test_numbers_run_from_the_top_row_to_the_bottom_row():
    animals = herd_of(stand(900, 800), stand(700, 60), stand(100, 90), stand(80, 820))
    assert [a.finds[0].at for a in animals] == [(100, 90), (700, 60), (80, 820), (900, 800)]


def test_an_animal_that_is_not_found_for_a_while_is_still_standing_there():
    gap = [*range(6), *range(13, 20)]
    (animal,) = herd_of(stand(100, 100, gap, step=(5, 0)))
    assert animal.places(20)[9] == pytest.approx((145, 100), abs=8)


def test_half_an_animal_begins_no_new_one():
    whole = stand(100, 100), stand(500, 100)
    assert len(herd_of(*whole, stand(100, 160, length=50))) == 2
    assert len(herd_of(*whole, stand(5, 300, length=50, cut=True))) == 3


def test_unsure_finds_go_on_with_an_animal_but_begin_none():
    weak = stand(100, 100, range(5, 20), score=0.15)
    assert len(herd_of(stand(100, 100, range(5)), weak)[0].finds) == 20
    assert herd_of(stand(500, 100), weak)[0].finds[0].at == (500, 100)
    assert len(herd_of(stand(500, 100), weak)) == 1


def test_what_shows_up_shortly_is_no_animal():
    assert len(herd_of(stand(100, 100), stand(500, 100, range(4)))) == 1
    assert len(herd_of(stand(100, 100), stand(500, 100, range(7)), least_share=0.5)) == 1


def test_who_leaves_over_the_edge_was_there():
    leaves = stand(500, 10, range(7), cut=True)
    assert len(herd_of(stand(100, 100), leaves, least_share=0.5)) == 2


def test_a_cow_not_found_does_not_take_the_find_of_the_one_beside_it():
    row = [stand(100 + 45 * k, 100) for k in range(4)]
    row[1] = [f for f in row[1] if not 8 <= f.sample < 14]
    animals = herd_of(*row)
    assert len(animals) == 4
    for k, animal in enumerate(animals):
        assert {f.at[0] for f in animal.finds} == {100 + 45 * k}


def test_the_coat_tells_two_apart_that_change_places():
    black = stand(100, 100, step=(3, 0))
    white = stand(157, 100, step=(-3, 0), shares=WHITE)
    animals = herd_of(black, white)
    assert [{f.shares for f in a.finds} for a in animals] == [{BLACK}, {WHITE}]


def test_searched_less_often_an_animal_may_have_gone_further():
    finds = stand(100, 100, range(10), step=(90, 0))
    assert len(logic.follow(finds, 10, 2.0)) == 1
    assert len(logic.follow(finds, 10, 0.5)) == 0


def test_no_finds_no_herd():
    assert logic.follow([], 5, 0.5) == [] and logic.body_length([]) == 1.0


def test_a_piece_of_an_animal_and_two_taken_for_one():
    piece = np.array([[100, 38], [38, 40]])
    assert logic.one_each(piece, [100, 40], [0.8, 0.7]) == [0]
    assert logic.one_each(np.array([[100, 10], [10, 90]]), [100, 90], [0.8, 0.7]) == [0, 1]
    both = np.array([[200, 95, 95], [95, 100, 5], [95, 5, 100]])
    assert logic.one_each(both, [200, 100, 100], [0.2, 0.8, 0.8]) == [1, 2]


# ---------------------------------------------------------------- where they stand and go


def test_a_shaking_outline_is_no_walk():
    shaking = np.array([[100 + 10 * (-1) ** k, 100] for k in range(40)], float)
    assert logic.walked(shaking, 100) == 0
    going = np.stack([np.arange(0, 400, 10.0), np.zeros(40)], axis=1)
    assert logic.walked(going, 100) == pytest.approx(3.9, abs=0.3)


def test_the_nearest_other_animal():
    near, far = logic.neighbours(np.array([[0, 0], [100, 0], [500, 0]], float), 100)
    assert near.tolist() == [1, 0, 1] and far == pytest.approx([1, 1, 4])
    near, far = logic.neighbours(np.array([[0.0, 0.0]]), 100)
    assert near.tolist() == [-1] and np.isinf(far[0])


def test_who_is_on_the_move():
    places = np.zeros((2, 20, 2))
    places[1, 10:, 0] = np.arange(10) * 20
    now = logic.moving(places, 100, 0.5)
    assert not now[0].any() and not now[1, :7].any() and now[1, 12:18].all()


def test_flank_to_flank():
    places = np.zeros((3, 10, 2))
    places[1, :, 0], places[2, :, 0] = 40, 200
    assert logic.side_by_side(places, 100) == [(0, 1)]


# ---------------------------------------------------------------- coats and shadows


@pytest.mark.parametrize(("shares", "word"), [
    ((0.95, 0.05, 0), "black"), ((0.6, 0.4, 0), "black and white"),
    ((0.05, 0.95, 0), "white"), ((0.1, 0.05, 0.85), "red"), ((0.1, 0.4, 0.5), "red and white")])
def test_the_word_for_a_coat(shares, word):
    assert logic.coat([shares] * 3) == (word, "")


def test_a_close_call_gives_both_words():
    assert logic.coat([(0.86, 0.14, 0)]) == ("black", "black and white")
    assert logic.coat([(0.16, 0.84, 0)]) == ("black and white", "white")


GRASS, SHADE = (60, 130, 90), (8, 14, 8)


def test_colours_of_an_outline():
    frame = np.full((60, 90, 3), GRASS, np.uint8)
    frame[10:50, 10:30], frame[10:50, 30:50], frame[10:50, 50:80] = 235, 10, (40, 80, 170)
    mask = np.zeros((60, 90), bool)
    mask[10:50, 10:80] = True
    shares = ground.coat_shares(ground.coat_map(frame, mask, np.array([10, 10, 80, 50])))
    assert shares == pytest.approx((20 / 66, 18 / 66, 28 / 66), abs=0.03)
    nothing = ground.coat_map(frame, mask, np.array([10, 10, 10, 10]))
    assert ground.coat_shares(nothing) == (0, 0, 0)


def white_cow_with_shadow(turned: int = 0) -> np.ndarray:
    kinds = np.zeros((60, 60), np.uint8)
    kinds[10:50, 10:30], kinds[10:50, 30:45] = ground.LIGHT, ground.DARK
    return np.rot90(kinds, turned).copy()


@pytest.mark.parametrize(("turned", "way"), [(0, 0), (1, -90), (3, 90)])
def test_a_shadow_beside_a_white_cow_is_not_its_coat(turned, way):
    kinds = white_cow_with_shadow(turned)
    shadow = ground.Shadows().add([kinds] * 6)
    assert shadow == pytest.approx(way, abs=1)
    assert ground.coat_shares(kinds)[0] == pytest.approx(3 / 7, abs=0.01)
    assert ground.coat_shares(kinds, shadow)[0] < 0.03


def test_patches_on_all_sides_are_no_shadow():
    shadows = ground.Shadows()
    assert shadows.add([white_cow_with_shadow(k) for k in range(4)] * 2) is None
    assert ground.Shadows().add([white_cow_with_shadow()] * 2) is None      # too few to say


def test_a_dark_patch_with_light_behind_it_stays():
    kinds = np.full((40, 60), ground.LIGHT, np.uint8)
    kinds[:, 20:40] = ground.DARK
    assert ground.coat_shares(kinds, 0.0)[0] == pytest.approx(1 / 3, abs=0.02)


# ---------------------------------------------------------------- the drone and the picture


def test_the_field_stays_where_it_is_when_the_drone_drifts():
    grass = np.random.default_rng(3).integers(0, 255, (120, 160, 3), np.uint8)
    grass = cv2.resize(grass, (960, 720), interpolation=cv2.INTER_CUBIC)
    motion = ground.FieldMotion()
    motion.update(grass[40:640, 40:840])
    for shift in (8, 16, 24):
        way = motion.update(grass[40:640, 40 + shift:840 + shift])
    assert ground.move(way, np.array([[400, 300]]))[0] == pytest.approx((376, 300), abs=1)
    assert motion.failures == 0
    kept = motion.update(np.zeros((600, 800, 3), np.uint8)).copy()
    assert motion.failures == 1 and np.allclose(kept, way)


def test_length_and_direction_of_a_body_and_its_picture():
    outline = np.array([[100, 50], [200, 50], [200, 80], [100, 80]])
    middle, length, angle = ground.body(outline)
    assert middle == pytest.approx((150, 65)) and length == pytest.approx(100)
    assert min(angle, 180 - angle) == pytest.approx(0, abs=1)
    frame = np.zeros((200, 300, 3), np.uint8)
    frame[50:81, 100:201] = 255
    picture = ground.upright(frame, middle, length, angle, (60, 100), room=1.25)
    y, x = np.nonzero(picture[..., 0] > 128)
    assert np.ptp(y) == pytest.approx(80, abs=4) and np.ptp(x) == pytest.approx(24, abs=4)


# ---------------------------------------------------------------- a whole run

FPS, WIDTH, HEIGHT = 10.0, 640, 360
COWS = [((120, 90), 15), ((420, 80), 235), ((200, 250), 15), ((520, 270), 235)]
DRIFT = 0.4


def cow_places(frame: int) -> list[tuple[int, int]]:
    walk = [0, 0, 0, -1.0 * frame]                               # the last one walks to the left
    return [(round(x + walk[k] - DRIFT * frame), y) for k, ((x, y), _) in enumerate(COWS)]


def film(path, frames: int = 80) -> None:
    grass = np.random.default_rng(1).integers(70, 130, (90, 180), np.uint8)
    grass = cv2.resize(grass, (WIDTH + 80, HEIGHT), interpolation=cv2.INTER_CUBIC)
    with VideoWriter(path, FPS) as writer:
        for k in range(frames):
            shift = round(DRIFT * k)
            green = grass[:, shift:shift + WIDTH]
            frame = np.dstack([green // 2, green, green // 2])
            for (x, y), (_, tone) in zip(cow_places(k), COWS, strict=True):
                cv2.ellipse(frame, (x, y), (30, 12), 0, 0, 360, (tone,) * 3, -1)
            writer.write(frame)


class Watcher:
    """A fake model that finds the drawn cows."""

    class_names = {19: "cow"}
    device = "cpu"

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, frame):
        places = cow_places(self.calls * 5)
        self.calls += 1
        masks = np.zeros((len(places), *frame.shape[:2]), np.uint8)
        for mask, place in zip(masks, places, strict=True):
            cv2.ellipse(mask, place, (30, 12), 0, 0, 360, 1, -1)
        boxes = [[x - 30, y - 12, x + 31, y + 13] for x, y in places]
        return sv.Detections(xyxy=np.array(boxes, float), mask=masks.astype(bool),
                             confidence=np.array([0.9, 0.8, 0.4, 0.9]),
                             class_id=np.full(len(places), 19))


class Blind(Watcher):
    def predict(self, frame):
        return sv.Detections.empty()


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("herd")
    film(folder / "field.mp4")
    config = load_config(CONFIG, check.HerdConfig, {"page.width": 320, "page.note": "a drawing"})
    result = run_pipeline(check.HerdPipeline(config, Watcher()), folder / "field.mp4", folder)
    return folder, result


def test_every_cow_with_its_coat_and_its_walk(run):
    folder, result = run
    with (folder / "field_summary.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["coat"] for row in rows] == ["black", "white", "black", "white"]
    assert [row["to_check"] for row in rows] == ["", "", "weak", ""]
    way = [float(row["walked_lengths"]) for row in rows]
    assert way[:3] == [0, 0, 0]
    assert 75 / 60 - 0.5 < way[3] <= 75 / 60         # short of the way by the start and the end
    assert result.summary["totals"] == {"animals": 4, "to_check": 1,
                                        "by_coat": {"black": 2, "white": 2}}
    field = result.summary["field"]
    assert field["pictures_searched"] == 16 and field["pictures_without_a_match"] == 0
    assert field["drone_moved_px"] == pytest.approx(DRIFT * 75, abs=3)


def page_data(path) -> dict:
    text = path.read_text(encoding="utf-8")
    assert "/*DATA*/" not in text and "/*THEME*/" not in text and "/*PLAYER.JS*/" not in text
    return json.loads(re.search(r"const DATA=(\{.*\}), CLIP=", text).group(1))


def test_the_page_holds_the_herd(run):
    folder, _ = run
    data = page_data(folder / "field_herd.html")
    assert (data["note"], data["one"], data["many"]) == ("a drawing", "cow", "cows")
    assert [a["no"] for a in data["animals"]] == [1, 2, 3, 4]
    assert data["animals"][2]["asks"] == [pages.question("weak", None, "cow")]
    assert len(data["ways"]) == 16 and all(len(a["at"]) == 16 for a in data["animals"])
    for animal, ((x, y), _) in zip(data["animals"], COWS, strict=True):
        assert animal["at"][0] == pytest.approx((x / 2, y / 2), abs=3)       # the page is half size
        assert base64.b64decode(animal["photo"])[:2] == b"\xff\xd8"
    last = np.array(data["ways"][-1]).reshape(3, 3)
    spot = ground.move(last, np.array([data["animals"][3]["at"][-1]]))[0]
    assert spot == pytest.approx(np.array(cow_places(75)[3]) / 2, abs=4)


def test_an_empty_pasture_and_no_page(tmp_path):
    film(tmp_path / "field.mp4", 12)
    config = load_config(CONFIG, check.HerdConfig, {})
    result = run_pipeline(check.HerdPipeline(config, Blind()), tmp_path / "field.mp4", tmp_path)
    assert result.summary["totals"] == {"animals": 0, "to_check": 0, "by_coat": {}}
    assert page_data(tmp_path / "field_herd.html")["animals"] == []
    config = config.model_copy(update={"page": None})
    run_pipeline(check.HerdPipeline(config, Blind()), tmp_path / "field.mp4", tmp_path / "bare")
    assert not list((tmp_path / "bare").glob("*.html"))


def test_the_command_line_and_the_app(monkeypatch, capsys):
    command = load_project_module("livestock-counting", "run")
    assert command.is_herd_check(CONFIG)
    assert not command.is_herd_check(CONFIG.with_name("config.yaml"))
    monkeypatch.setattr(sys, "argv", ["run.py", "--config", str(CONFIG), "--no-line"])
    with pytest.raises(SystemExit):
        command.main()
    assert "the herd check has none" in capsys.readouterr().err
    page = load_config(CONFIG, check.HerdConfig).page.model_copy(update={"expected": 35})
    own = pages.for_own_video(page)
    assert (own.note, own.expected) == ("", None) and "Pexels" in page.note
    assert pages.for_own_video(None) is None
    demo = load_project_module("livestock-counting", "app").build_demo()
    labels = [getattr(block, "label", None) for block in demo.blocks.values()]
    assert {"Count animals", "Herd check"} <= set(labels)
