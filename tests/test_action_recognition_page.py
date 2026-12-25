"""The action page of action recognition: the segments, people, names and doubts it holds after a
run with a fake person detector and a fake action model, and the customer's own words (no network
weights are loaded)."""

from __future__ import annotations

import csv
import json
import sys

import pytest
import yaml
from conftest import PROJECTS_DIR, load_project_module
from pydantic import ValidationError
from test_action_recognition import FakePerson, NoOne, run

from core.config import NULL, load_config

logic = load_project_module("action-recognition", "logic")
pages = load_project_module("action-recognition", "action_page")
project = load_project_module("action-recognition", "pipeline")

CONFIG = PROJECTS_DIR / "action-recognition" / "config.yaml"


def page_data(path) -> dict:
    text = path.read_text(encoding="utf-8")
    return json.JSONDecoder().raw_decode(text, text.index("const DATA=") + len("const DATA="))[0]


def test_the_page_holds_the_same_segments_as_the_csv(tmp_path):
    result, _ = run(tmp_path, FakePerson())
    data = page_data(result.extras["action page"])
    with result.table_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [(s["who"], s["name"], round(s["start"], 2), round(s["end"], 2),
             round(s["end"] - s["start"], 2), s["p"], s["clips"]) for s in data["segments"]] == [
        (r["subject"], r["label"], float(r["start_s"]), float(r["end_s"]),
         float(r["duration_s"]), float(r["mean_prob"]), int(r["windows"])) for r in rows]
    assert [s["name"] for s in data["segments"]] == ["dark", "bright"]
    assert all(s["thumb"] for s in data["segments"])
    assert data["names"] == [["dark", 2], ["bright", 2], ["other", 2]]
    assert result.extras["action page"].name == "synthetic_actions.html"


def test_a_person_has_a_box_for_every_sampled_frame_in_page_pixels(tmp_path):
    result, _ = run(tmp_path, FakePerson())
    data = page_data(result.extras["action page"])
    (person,) = data["people"]
    assert person["id"] == data["segments"][0]["who"] and data["unnamed"] == 0
    assert len(person["t"]) == len(person["b"]) >= 70    # 75 sampled frames, less the start
    assert person["t"] == sorted(person["t"]) and person["t"][-1] < 5.0
    assert person["b"][-1] == pytest.approx([100, 60, 200, 200], abs=2)   # 320 px is not enlarged


def test_the_whole_picture_is_one_lane_without_boxes(tmp_path):
    result, _ = run(tmp_path, None, {"action.mode": "frame"})
    data = page_data(result.extras["action page"])
    assert {s["who"] for s in data["segments"]} == {logic.SCENE} and data["people"] == []


def test_scene_cuts_are_on_the_page(tmp_path):
    result, _ = run(tmp_path, FakePerson(), cut=True)
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert page_data(result.extras["action page"])["cuts"] == pytest.approx(
        summary["scene_cuts_s"], abs=0.01)


def test_nobody_too_short_and_no_page_section(tmp_path):
    result, _ = run(tmp_path, NoOne())                   # nobody: the whole picture is named
    data = page_data(result.extras["action page"])
    assert {s["who"] for s in data["segments"]} == {logic.SCENE} and data["people"] == []
    result, _ = run(tmp_path, FakePerson(), {"max_frames": 10})
    data = page_data(result.extras["action page"])       # no clip is complete
    assert data["segments"] == [] and data["people"] == [] and data["unnamed"] == 1
    result, _ = run(tmp_path / "b", FakePerson(), {"page": NULL})
    assert "action page" not in result.extras
    assert not list((tmp_path / "b" / "out").glob("*_actions.html"))


# --------------------------------------------------------------------------- doubts


def window(*top, number=0):
    return logic.WindowResult(number, "#1", number, number + 0.5, number + 1.0, top)


def segment(windows=4, p=0.9, unsure=False):
    return logic.Segment("#1", "yoga", 0.0, 2.0, windows, p, unsure=unsure)


def test_doubts_use_the_scores_of_the_clips():
    clear, close = window(("yoga", 0.9), ("push up", 0.05)), window(("yoga", 0.5), ("squat", 0.4))
    other = window(("breakdancing", 0.6), ("yoga", 0.3))
    assert pages.doubt(segment(), [clear] * 4) == ""
    assert pages.doubt(segment(), [clear] * 4 + [close]) == ""           # one of five
    assert pages.doubt(segment(), [clear, clear, other, close]) == (
        "In 2 of 4 clips another name was ahead or close, mostly breakdancing")
    assert pages.doubt(segment(p=0.29, unsure=True), [clear]) == "The model gives it only 29%"
    assert pages.doubt(segment(1), [clear]) == "Named from a single clip of about one second"


def test_runner_up_names_are_means_over_the_clips():
    found = [window(("yoga", 0.9), ("squat", 0.1)), window(("squat", 0.6), ("yoga", 0.4))]
    assert pages.ranking(found) == [("yoga", pytest.approx(0.65)), ("squat", pytest.approx(0.35))]


# --------------------------------------------------------------------------- names and words


def test_every_name_is_in_one_group_at_most():
    listed = yaml.safe_load(pages.GROUPS_FILE.read_text(encoding="utf-8"))
    names = [name for group in pages.GROUPS for name in listed[group]]
    assert len(names) == len(set(names)) and set(listed) == set(pages.GROUPS)
    assert pages.group_numbers(["push up", "strumming guitar", "washing dishes"]) == [0, 1, 2]


def test_own_words_reach_the_page_and_a_name_has_one_word(tmp_path):
    result, _ = run(tmp_path, FakePerson(), {"page.words": {"Night": ["dark"]}})
    assert page_data(result.extras["action page"])["words"] == {"Night": ["dark"]}
    with pytest.raises(ValidationError, match="only one word for each name: squat"):
        pages.ActionPage(words={"Legs": ["squat"], "Gym": ["squat", "lunge"]})


@pytest.fixture
def started(monkeypatch):
    """Runs ``run.py`` with arguments and returns the config it would start with."""
    module = load_project_module("action-recognition", "run")

    def start(*arguments):
        seen = {}

        class Stop(Exception):
            pass

        def pipeline(config, *_, **__):
            seen["config"] = config
            raise Stop

        monkeypatch.setattr(module, "ActionRecognitionPipeline", pipeline)
        monkeypatch.setattr(sys, "argv", ["run.py", *arguments])
        with pytest.raises(Stop):
            module.main()
        return seen["config"]

    return start


def test_run_reads_a_list_of_words_and_drops_the_note_of_the_sample(tmp_path, started):
    listed = tmp_path / "words.yaml"
    listed.write_text('# saved by the page\n"Lifting": ["deadlifting", "clean and jerk"]\n',
                      encoding="utf-8")
    config = started("--words", str(listed))
    assert config.page.words == {"Lifting": ["deadlifting", "clean and jerk"]}
    assert "Mixkit" in config.page.note
    own = started("--source", str(listed))
    assert own.page.note == "" and own.page.words
    assert started("--source", str(listed), "--set", "page=null").page is None


def test_the_sample_words_are_names_of_the_model():
    config = load_config(CONFIG, project.ActionRecognitionConfig)
    grouped = yaml.safe_load(pages.GROUPS_FILE.read_text(encoding="utf-8"))
    known = {name for names in grouped.values() for name in names}
    assert {name for names in config.page.words.values() for name in names} <= known
