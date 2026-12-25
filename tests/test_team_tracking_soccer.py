"""Soccer on a pitch that is seen whole: places in metres, following on the ground, putting
players together, and the match page from a fake model."""

from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import PROJECTS_DIR, load_project_module
from pydantic import ValidationError
from test_team_tracking import BLUE, GRASS, RED, YELLOW, draw_player

from core.config import ModelConfig
from core.runner import run_pipeline
from core.video import VideoWriter

pitch = load_project_module("team-tracking", "pitch")
squad = load_project_module("team-tracking", "squad")
soccer = load_project_module("team-tracking", "soccer")
logic = load_project_module("team-tracking")

FPS = 10.0
CONFIG = PROJECTS_DIR / "team-tracking" / "config-soccer.yaml"


# -- the pitch ---------------------------------------------------------------------------------


def flat(length: float = 100, width: float = 60, scale: float = 5, **marks):
    """A pitch seen straight from above: ``scale`` pixels per metre, the far side on top."""
    known = pitch.marks(length, width)
    names = ["left-corner-near", "left-corner-far", "right-corner-near", "right-corner-far"]
    seen = {name: (20 + known[name][0] * scale, 20 + (width - known[name][1]) * scale)
            for name in names} | marks
    return pitch.PitchConfig(length=length, width=width, marks=seen)


def test_a_flat_picture_is_measured_from_four_corners():
    field = pitch.Pitch(flat(), 540, 340)
    assert field.place([[20, 320], [270, 170]]) == pytest.approx(np.array([[0, 0], [50, 30]]))
    assert field.pixel([[50, 30]]) == pytest.approx(np.array([[270, 170]]))
    assert max(field.errors.values()) == 0
    assert field.grain([[270, 170]]) == pytest.approx([0.2])
    assert field.on(np.array([[-1, 5], [-2, 5], [50, 61], [np.nan, 3]])).tolist() == \
        [True, False, True, False]


def test_how_exact_a_place_is_depends_on_the_direction():
    field = pitch.Pitch(flat(), 540, 340)
    [spread] = field.spread([[270, 170]], np.array([[1.0, 5.0]]))
    assert np.sqrt(np.diag(spread)) == pytest.approx([0.2, 1.0])


def test_the_panorama_of_the_sample_fits_its_marks():
    config = soccer.read_config(CONFIG)
    field = pitch.Pitch(config.pitch, 4096, 672)
    errors = field.errors
    assert np.median(list(errors.values())) < 0.5 and max(errors.values()) < 2.5
    spots = np.array([[10.0, 10], [52.5, 34], [95, 60]])
    assert field.place(field.pixel(spots)) == pytest.approx(spots, abs=0.01)


def test_a_mark_with_the_wrong_name_is_refused():
    with pytest.raises(ValidationError, match="unknown"):
        flat(**{"middle-of-nowhere": (1, 1)})
    with pytest.raises(ValidationError, match="at least 8 marks"):
        pitch.PitchConfig(lens="panorama", marks=flat().marks)
    marks = dict(soccer.read_config(CONFIG).pitch.marks)
    marks["left-corner-near"], marks["right-corner-far"] = (marks["right-corner-far"],
                                                           marks["left-corner-near"])
    try:
        errors = pitch.Pitch(pitch.PitchConfig(lens="panorama", marks=marks), 4096, 672).errors
    except ValueError as error:
        assert "check the names" in str(error)
    else:  # the others outvote the two, which then stand out
        assert {"left-corner-near", "right-corner-far"} <= set(
            sorted(errors, key=errors.get)[-3:])


def test_the_lines_of_the_plan_stay_on_the_pitch():
    points = np.array([point for line in pitch.lines(105, 68) for point in line])
    assert points.min(axis=0).tolist() == [-2, 0] and points.max(axis=0).tolist() == [107, 68]


# -- detections --------------------------------------------------------------------------------


def test_somebody_found_twice_counts_once():
    grey, red = np.array([30.0, 0, 5]), np.array([20.0, 40, 20])
    boxes = np.array([[10, 10, 30, 70], [11, 10, 29, 50], [100, 10, 120, 70]], dtype=float)
    sure = np.array([0.9, 0.5, 0.8])
    assert squad.doubles(boxes, sure, [grey, grey, grey]).tolist() == [True, False, True]
    assert squad.doubles(boxes, sure, [grey, red, grey]).all()       # another shirt behind
    boxes[1, 1:] += (12, 0, 12)
    assert squad.doubles(boxes, sure, [grey, grey, grey]).all()      # another head


def test_covered_feet_are_measured_from_the_head():
    feet = squad.Feet(1000, 500)
    rng = np.random.default_rng(1)
    for _ in range(12):  # people are 40 pixels tall at the top and 100 at the bottom
        y = np.linspace(100, 480, 10)
        x = rng.uniform(20, 960, 10)
        tall = 40 + 60 * (y - 100) / 380
        free = np.stack([x, y - tall, x + tall / 3, y], axis=1)
        feet(free[~squad.Feet.covered(free)])
    behind, before = [500, 200, 520, 235], [495, 215, 520, 290]  # only the upper half is seen
    points, sigma = feet(np.array([behind, before], dtype=float))
    assert 250 < points[0, 1] < 275 and points[1, 1] == 290
    assert sigma[0, 1] > sigma[1, 1]


# -- following on the ground -------------------------------------------------------------------

GREY_SHIRT, RED_SHIRT = np.array([30.0, 0, 5]), np.array([20.0, 45, 20])


def follow(paths, shirts, frames: int = 41, hidden=()):
    """Ids per frame of people who walk along ``paths``: functions of the frame number."""
    tracker = squad.PitchTracker(FPS, confirm=2)
    spread = np.diag([0.05, 0.05])
    found = []
    for k in range(frames):
        who = [i for i in range(len(paths)) if (i, k) not in hidden]
        ids = tracker.update(k, np.array([paths[i](k) for i in who], dtype=float).reshape(-1, 2),
                             np.array([spread] * len(who)).reshape(-1, 2, 2),
                             np.full(len(who), 0.9), [shirts[i] for i in who])
        found.append(dict(zip(who, ids, strict=True)))
    return found, tracker.doubts


CROSSING = [lambda k: (20 + 0.3 * k, 30), lambda k: (32 - 0.3 * k, 30.3)]


def test_two_players_who_cross_keep_their_numbers():
    for shirts in ([GREY_SHIRT, RED_SHIRT], [GREY_SHIRT, GREY_SHIRT]):
        found, _ = follow(CROSSING, shirts)
        assert found[0] == found[-1] and len(set(found[0].values())) == 2


def test_a_meeting_of_two_equal_shirts_is_noted_as_a_doubt():
    # They walk up to each other, stand on one spot and turn back: nobody can tell from places.
    paths = [lambda k: (30 - abs(k - 20) * 0.2, 30), lambda k: (30 + abs(k - 20) * 0.2, 30)]
    doubts = follow(paths, [GREY_SHIRT, GREY_SHIRT])[1]
    assert doubts and all(15 <= frame <= 25 for frame, *_ in doubts)
    assert not follow(paths, [GREY_SHIRT, RED_SHIRT])[1]


def test_a_hidden_person_is_carried_on_for_a_while():
    walk = [lambda k: (20 + 0.4 * k, 30)]
    found, _ = follow(walk, [GREY_SHIRT], hidden={(0, k) for k in range(10, 17)})
    assert found[9] == found[17]
    found, _ = follow(walk, [GREY_SHIRT], hidden={(0, k) for k in range(10, 30)})
    assert found[9] != found[30]


def test_a_new_person_needs_a_sure_detection():
    tracker = squad.PitchTracker(FPS)
    one = np.array([[10.0, 10]]), np.array([np.eye(2) * 0.05])
    assert tracker.update(0, *one, np.array([0.3]), [None]) == [-1]
    assert tracker.update(1, *one, np.array([0.5]), [None]) == [0]
    assert tracker.update(2, *one, np.array([0.3]), [None]) == [0]


# -- players from stretches --------------------------------------------------------------------


def stretch(track: int, first: int, last: int, start, step=(0.0, 0.0), kind: str = "A"):
    frames = np.arange(first, last + 1)
    floor = np.array(start) + np.outer(frames - first, step)
    boxes = np.c_[floor * 5, floor * 5 + (10, 30)]
    colour = {"A": GREY_SHIRT, "B": RED_SHIRT}.get(kind)
    return squad.Stretch(track, kind, frames, boxes, floor, colour)


def test_a_stretch_ends_where_nobody_can_have_run():
    rows = [(k, 1, 0, np.zeros(4), np.array([10.0 + (30 if k >= 20 else 0), 5]), GREY_SHIRT)
            for k in range(40)]
    pieces = squad.stretches(rows, FPS, lambda feet: np.full(len(feet), 0.1), 0.4,
                             lambda team, colours: "A")
    assert [(int(p.frames[0]), int(p.frames[-1])) for p in pieces] == [(0, 19), (20, 39)]


def test_the_end_of_a_stretch_in_a_strange_shirt_is_cut_off():
    rows = [(k, 1, 0, np.zeros(4), np.array([10.0, 5]), GREY_SHIRT if k < 30 else RED_SHIRT)
            for k in range(40)]
    [piece] = squad.stretches(rows, FPS, lambda feet: np.full(len(feet), 0.1), 0.4,
                              lambda team, colours: "A")
    assert int(piece.frames[-1]) == 29


def test_somebody_lost_and_found_again_is_one_player():
    pieces = [stretch(1, 0, 40, (10, 10), (0.3, 0)), stretch(2, 0, 90, (60, 40)),
              stretch(3, 50, 90, (25, 10), (0.3, 0))]
    chains, [(a, b, cost)] = squad.players(pieces, FPS)
    assert sorted(chains) == [[0, 2], [1]] and (a, b) == (0, 2) and cost < 8


def test_two_teams_are_never_joined():
    pieces = [stretch(1, 0, 40, (10, 10)), stretch(2, 42, 90, (10, 10), kind="B")]
    assert sorted(squad.players(pieces, FPS)[0]) == [[0], [1]]


def test_the_number_of_players_decides_what_is_left_over():
    pieces = [stretch(1, 0, 40, (10, 10)), stretch(2, 0, 100, (60, 40)),
              stretch(3, 60, 100, (22, 10)), stretch(4, 45, 52, (80, 60))]
    chains, _ = squad.players(pieces, FPS, {"A": 2})
    assert sorted(chains) == [[0, 2], [1], [3]]


def test_a_grey_shirt_that_looks_black_for_a_moment_stays_one_player():
    pieces = [stretch(1, 0, 40, (10, 10)), stretch(1, 41, 48, (10, 10), kind="official"),
              stretch(1, 49, 90, (10, 10))]
    chains, _ = squad.players(pieces, FPS)
    assert chains == [[0, 1, 2]] and squad.kind_of(pieces) == "A"


def test_doubts_of_one_meeting_are_one_question():
    pieces = [stretch(1, 0, 90, (10, 10)), stretch(2, 0, 90, (12, 10)),
              stretch(3, 0, 90, (11, 10), kind="B")]
    chains = [[0], [1], [2]]
    doubts = [(20, 1, 2, 3.0), (22, 2, 1, 0.5), (24, 1, 2, 2.0), (70, 1, 2, 1.0),
              (21, 1, 3, 0.1), (30, 1, 99, 0.1)]
    assert squad.crossings(doubts, pieces, chains, FPS) == [(22, 0, 1, 0.5), (70, 0, 1, 1.0)]
    assert squad.crossings(doubts, pieces, [[0, 1], [2]], FPS) == []


def test_places_are_smoothed_without_moving_the_ends():
    piece = stretch(1, 0, 20, (10, 10), (0.5, 0))
    assert squad.smooth(piece, FPS) == pytest.approx(piece.floor)
    piece.floor[10, 1] += 5
    assert squad.smooth(piece, FPS)[10, 1] == pytest.approx(11)


# -- kits and config ---------------------------------------------------------------------------


def test_the_kit_sheet_knows_everybody_on_it():
    sheet = logic.KitSheet([("A", "#908d6e"), ("B", "#811823"), ("official", "#0a1836")])
    seen = sheet.colours + 2
    assert sheet.assign(seen).tolist() == [logic.TEAM_A, logic.TEAM_B, logic.OTHER]
    assert sheet.kind(seen[[2, 2, 0]]) == "official"
    assert sheet.kind([np.array([50.0, -80, 80])]) == ""


def test_the_pitch_section_selects_the_soccer_pipeline():
    config = soccer.read_config(CONFIG)
    assert isinstance(config, soccer.SoccerConfig)
    assert config.page.title and "CC BY 4.0" in config.page.note
    assert config.source.name == "sample-soccer.mp4" and config.source.is_file()
    assert config.source.stat().st_size < 10_000_000
    assert not isinstance(soccer.read_config(CONFIG.with_name("config.yaml")),
                          soccer.SoccerConfig)


@pytest.mark.parametrize("colours", [
    {"A": ["#908d6e"]}, {"A": ["#908d6e"], "B": ["red"]},
    {"A": ["#908d6e"], "B": ["#811823"], "C": ["#ffffff"]},
])
def test_wrong_kits_are_refused(colours):
    with pytest.raises(ValidationError, match="kits.colours"):
        soccer.KitsConfig(colours=colours)


# -- the whole run -----------------------------------------------------------------------------

FRAMES = 60


def write_soccer(path: Path) -> None:
    """Three red and three blue players and a referee, from above; one blue player is not there
    for a second and a half."""
    with VideoWriter(path, fps=FPS, crf=14) as writer:
        for k in range(FRAMES):
            frame = np.full((340, 540, 3), GRASS, dtype=np.uint8)
            for n in range(3):
                draw_player(frame, 60 + 2 * k, 30 + 90 * n, RED)
                if not (n == 1 and 25 <= k < 40):
                    draw_player(frame, 400 - 2 * k, 60 + 90 * n, BLUE)
            draw_player(frame, 490, 20, YELLOW)
            writer.write(frame)


def run(tmp_path: Path, blue: int = 3):
    source = tmp_path / "game.mp4"
    write_soccer(source)
    config = soccer.SoccerConfig(
        source=source, output_dir=tmp_path / "out", model=ModelConfig(backend="fake-team"),
        pitch=flat().model_dump(), page={"title": "Game", "enough": 2},
        follow={"people": {"A": blue, "B": 3, "official": 1}},
        kits={"colours": {"A": ["#3040c0", "#1e3cbe"], "B": ["#d22828"],
                          "official": ["#f0e114"]}, "limit": 45,
              "names": {"A": "navy"}})
    return run_pipeline(soccer.build_pipeline(config), config.source, config.output_dir)


def page_data(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    assert "/*" + "DATA*/" not in text and "/*" + "PLAYER.JS*/" not in text
    return json.loads(re.search(r'const DATA=(\{.*?\}), CLIP="([^"]*)";', text)[1])


def test_the_run_finds_the_players_and_writes_the_page(tmp_path: Path):
    result = run(tmp_path)
    kinds = [row["kind"] for row in result.table]
    assert kinds == ["A"] * 3 + ["B"] * 3 + ["official"]
    assert result.summary["people"]["B"] == {"players": 3, "mean_seen_at_once": 3.0}
    assert result.summary["left_over"] == 0 and result.summary["joins"] == 1
    assert cv2.imread(str(result.extras["positions"])).shape == (640, 2 * 1040, 3)

    data = page_data(result.extras["match review"])
    assert result.extras["match review"].name == "game_pitch.html"
    assert data["title"] == "Game" and data["pitch"]["length"] == 100
    assert (data["kits"]["A"]["colour"], data["kits"]["B"]["colour"]) == ("navy", "red")
    pieces = {piece["id"]: piece for piece in data["pieces"]}
    assert sorted(len(p["pieces"]) for p in data["people"]) == [1] * 6 + [2]
    assert {name for p in data["people"] for name in p["pieces"]} == set(pieces)
    for piece in pieces.values():
        assert piece["from"] + len(piece["at"]) <= FRAMES
        assert re.fullmatch("#[0-9a-f]{6}", piece["shirt"]) and piece["photos"]
        x0, y0, x1, y1, x, y = piece["at"][0]
        assert x == pytest.approx(((x0 + x1) / 2 - 20) * 2, abs=8)   # decimetres
        assert y == pytest.approx((320 - y1) * 2, abs=8)


def test_more_people_than_told_are_put_aside(tmp_path: Path):
    result = run(tmp_path, blue=2)
    assert [row["kind"] for row in result.table].count("A") == 2
    assert result.summary["left_over"] == 1
    data = page_data(result.extras["match review"])
    assert [p["kind"] for p in data["people"]].count("") == 1


def test_an_empty_recording_still_gives_a_page(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("test_team_tracking.NotGrassSegmenter.predict",
                        lambda self, frame: sv.Detections.empty())
    result = run(tmp_path)
    assert result.table == []
    assert page_data(result.extras["match review"])["people"] == []
