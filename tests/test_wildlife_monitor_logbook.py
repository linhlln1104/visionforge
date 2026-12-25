"""The logbook of wildlife-monitor: a record per visit, doubts from the species vote only."""

from __future__ import annotations

import base64

import cv2
import numpy as np
import pytest
from conftest import PROJECTS_DIR, load_project_module
from test_finder import page_data
from test_wildlife_monitor import FPS, make_config, project, write_memory_card

from core.config import load_config
from core.logbook import LogbookPage
from core.runner import run_pipeline
from core.video import VideoWriter

NAME = "wildlife-monitor"
logic = load_project_module(NAME)
logbook = load_project_module(NAME, "logbook_page")
NAMES = ["deer", "moose", "wolf", "goose", "animal", "bird"]


def footage():
    """Four visits in three clips and a one-frame trigger: clear, weak, unnamed, a bird."""
    log = logic.VisitLog(FPS, gap_seconds=1.0, min_seconds=1.0, hold_seconds=0.3,
                         generic=["animal", "bird"])
    for index in range(150):
        names: list[str] = []
        if index < 20:
            names = ["goose"] * (7 if index == 9 else 6)
        elif 40 <= index < 60:  # clip 2, seen on every other frame
            names = [["moose"], [], ["animal"], [], ["moose"]][index % 5]
        elif index == 75:
            names = ["deer"]
        elif 90 <= index < 110:  # clip 3
            names = ["animal", "animal"]
        elif 130 <= index < 145:
            names = ["bird"]
        log.update(index, names, [0.8] * len(names), cut=index in (40, 90),
                   score=0.9 if index in (6, 45) else 0.5 if names else 0.0)
    log.finish()
    return log


def make_page(tmp_path, log, video=None, **page):
    picture = np.full((90, 160, 3), 90, np.uint8)
    cv2.rectangle(picture, (100, 40), (140, 70), (0, 0, 230), -1)
    jpeg = cv2.imencode(".jpg", picture)[1].tobytes()
    snapshots = {visit.uid: (jpeg, np.array([100.0, 40.0, 140.0, 70.0])) for visit in log.visits}
    return page_data(logbook.write_page(tmp_path / "card_logbook.html", LogbookPage(**page), log,
                                        snapshots, NAMES, video, "card"))


def test_one_record_per_visit_with_its_doubt(tmp_path):
    data = make_page(tmp_path, footage())
    entries = data["entries"]
    assert [entry["title"] for entry in entries] == [f"Visit {n}" for n in (1, 2, 3, 4)]
    assert [(entry["start"], entry["end"]) for entry in entries] == \
        [(0, 2), (4, 6), (9, 11), (13, 14.5)]
    assert [entry["at"] for entry in entries][:2] == [0.6, 4.5]
    assert [entry["result"] for entry in entries] == ["goose", "moose", "animal?", "bird?"]
    assert [entry["value"] for entry in entries] == [6, 1, 2, 1]
    doubts = [entry["doubt"] for entry in entries]
    assert doubts[0] == "" and doubts[1] == ""
    assert doubts[2] == 'the model only said "animal": a person has to name the species'
    assert '"bird"' in doubts[3]
    assert entries[0]["facts"] == {"Votes": "goose 100\u00a0%", "Seen on": "20 of 20 frames",
                                   "Ended": "left view", "Clip": "1 of 3",
                                   "On single frames": "7 animals"}
    assert entries[1]["facts"]["Seen on"] == "12 of 20 frames"
    assert data["clock"] is None  # seconds of the video, never a time of day


def test_a_species_below_half_of_the_votes_is_a_weak_vote():
    visit = logic.Visit(1, 1, 0, 20, FPS)
    visit.vote = logic.species_vote({"moose": 4.8, "animal": 4.3, "bison": 0.9}, ["animal"])
    assert logbook.doubt(visit) == "weak vote: moose 48\u00a0%, animal 43\u00a0%"
    visit.vote = logic.species_vote({"moose": 5.0, "animal": 5.0}, ["animal"])
    assert logbook.doubt(visit) == ""
    visit.vote = logic.species_vote({"animal": 5.5, "moose": 4.5}, ["animal"])
    assert logbook.doubt(visit) == "weak vote: moose 45\u00a0%, animal 55\u00a0%"
    visit.vote = logic.species_vote({})
    assert logbook.doubt(visit) == "no name for the animal"


def test_totals_per_species_and_what_a_person_can_choose(tmp_path):
    data = make_page(tmp_path, footage())
    assert [result["name"] for result in data["results"]] == [
        "deer", "moose", "wolf", "goose", "animal?", "bird?", "other species", "nothing there"]
    assert [result["counts"] for result in data["results"]] == [True] * 7 + [False]
    assert data["value"]["fixable"]
    assert [(total["label"], total["how"], total["result"], total["fixed"])
            for total in data["totals"]] == [
        ("Visits", "count", "", ""), ("Not named (animal)", "count", "animal?", ""),
        ("Not named (bird)", "count", "bird?", ""), ("Goose", "count", "goose", ""),
        ("Moose", "count", "moose", ""), ("Most at once", "max", "", ""),
        ("Too short, left out", "count", "", "1")]
    # the one-frame trigger is no record, but its place is marked, like every second clip
    assert [(span["label"], span["start"], span["end"]) for span in data["spans"]] == \
        [("Clip 2", 4, 9), ("Too short for a visit", 7.5, 7.6)]
    assert len(data["charts"][0][0]["points"]) == 150


def test_the_close_up_shows_the_animal(tmp_path):
    entry = make_page(tmp_path, footage())["entries"][0]
    assert [caption for caption, _ in entry["pictures"]] == ["Close-up", "Best picture"]
    images = [cv2.imdecode(np.frombuffer(base64.b64decode(code), np.uint8), cv2.IMREAD_COLOR)
              for _, code in entry["pictures"]]
    red = [float((image[..., 2] > 180).mean()) for image in images]
    assert red[0] > 0.4 > 0.15 > red[1]
    corner = logbook.close_up(np.zeros((90, 160, 3), np.uint8), (0, 0, 160, 90))
    assert corner.shape[0] == 90 and corner.shape[1] <= 160
    assert logbook.close_up(np.zeros((90, 160, 3), np.uint8), (150, 80, 160, 90)).size


def test_footage_without_animals_has_a_curve_and_no_record(tmp_path):
    with VideoWriter(tmp_path / "card.mp4", fps=FPS, crf=18) as writer:
        for _ in range(10):
            writer.write(np.full((180, 320, 3), 90, dtype=np.uint8))
    config = make_config(tmp_path, page=LogbookPage())
    result = run_pipeline(project.WildlifeMonitorPipeline(config), config.source,
                          config.output_dir)
    data = page_data(result.extras["logbook"])
    assert data["entries"] == [] and data["length"] == 1.0
    assert [total["label"] for total in data["totals"]] == ["Visits", "Most at once"]


def test_the_pipeline_writes_the_page_with_the_clip_inside(tmp_path):
    write_memory_card(tmp_path / "card.mp4")
    config = make_config(tmp_path, page=LogbookPage(title="Card 7"))
    result = run_pipeline(project.WildlifeMonitorPipeline(config), config.source,
                          config.output_dir)
    page = result.extras["logbook"]
    assert page.name == "card_logbook.html"
    text = page.read_text(encoding="utf-8")
    assert 'id="clip-0"' in text and "\r" not in text
    data = page_data(page)
    assert data["title"] == "Card 7" and data["clips"][0]["duration"] == 8.0
    assert [(e["start"], e["end"], e["result"], e["value"], e["clip"]) for e in data["entries"]] \
        == [(0.2, 3.0, "deer", 1, 0), (4.5, 7.1, "deer", 2, 0)]
    assert all(len(entry["pictures"]) == 2 and not entry["doubt"] for entry in data["entries"])
    left_out = data["totals"][-1]
    assert (left_out["label"], left_out["fixed"]) == ("Too short, left out", "1")


def test_without_a_page_section_no_page_is_written(tmp_path):
    write_memory_card(tmp_path / "card.mp4")
    config = make_config(tmp_path)
    result = run_pipeline(project.WildlifeMonitorPipeline(config), config.source,
                          config.output_dir)
    assert "logbook" not in result.extras and not list(config.output_dir.glob("*.html"))


@pytest.mark.parametrize("extra, note", [([], ""), (["--set", "page.note=North gate"],
                                                   "North gate")])
def test_the_command_drops_the_sample_note_for_own_footage(tmp_path, monkeypatch, capsys, extra,
                                                           note):
    write_memory_card(tmp_path / "card.mp4")
    run = load_project_module(NAME, "run")
    config = load_config(PROJECTS_DIR / NAME / "config.yaml", project.WildlifeMonitorConfig)
    assert "not times of day" in config.page.note
    monkeypatch.setattr("sys.argv", [
        "run.py", "--source", str(tmp_path / "card.mp4"), "--output-dir", str(tmp_path / "out"),
        "--set", "model={backend: fake-wildlife}", *extra])
    run.main()
    page = tmp_path / "out" / "card_logbook.html"
    assert f"open     {page}" in capsys.readouterr().out
    assert page_data(page)["note"] == note


def test_the_app_keeps_the_note_for_the_sample_only(tmp_path):
    app = load_project_module(NAME, "app")
    other = tmp_path / "sample.mp4"
    other.write_bytes(b"same name, other footage")
    assert "USFWS" in app.logbook_settings(str(app.DEFAULTS.source)).note
    assert app.logbook_settings(str(other)).note == ""
