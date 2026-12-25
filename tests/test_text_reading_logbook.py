"""The text log as a page: the records and their doubts from hand-made readings, and the page
written by a run with the fake text spotter (no weights are loaded)."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import REPO_ROOT, load_project_module
from test_finder import page_data
from test_text_reading import (
    FPS,
    FRAMES,
    HEIGHT,
    WIDTH,
    ColourSpotter,
    make_config,
    reading,
    write_yard_video,
)

from core.config import NULL, load_config
from core.runner import run_pipeline
from core.video import VideoWriter

logic = load_project_module("text-reading", "logic")
pages = load_project_module("text-reading", "logbook_page")
project = load_project_module("text-reading", "pipeline")

CONFIG = REPO_ROOT / "projects/text-reading/config.yaml"
SETTLE = logic.SettleSettings()
PAGE = {"title": "Texts", "note": "A yard."}


def entry(number: int, *texts: str, start: float = 0.0, confidence: float = 0.95):
    found = logic.TextEntry(id=number)
    for place, text in enumerate(texts):
        found.add(reading(start + place / 10, text, confidence=confidence))
    return found


def why(found, *others) -> str:
    return pages.doubt(found, [found, *others], SETTLE, 0.7)


def test_a_text_that_was_always_read_the_same_is_not_in_doubt():
    assert why(entry(1, *["TARE"] * 6)) == ""


def test_readings_that_disagree_are_named_with_their_counts():
    split = entry(1, *["4561"] * 6, *["45G1"] * 4)
    assert split.text == "4561"
    assert why(split) == "the readings disagree: 4561 (6), 45G1 (4)"
    assert why(entry(1, *["TEREX"] * 9, "TENEX")) == ""        # 90 %: settled


def test_few_and_unsure_readings_wait_for_a_person():
    assert why(entry(1, *["DAI"] * 3)) == "read only 3 times"
    assert why(entry(1, "DAI")) == "read only once"
    assert why(entry(1, *["11"] * 5, confidence=0.78)) == (
        "the reader was hardly sure: 0.78 on average, readings under 0.70 are dropped")


def test_the_same_text_again_may_be_the_same_sign():
    first = entry(1, *["UES"] * 5)
    again = entry(4, *["U.E.S."] * 5, start=9.0)
    assert why(again, first) == ("the same text was there until 0:00.4: leave this one out if it "
                                 "is the same sign")
    assert why(first, again) == "", "only the later one is in doubt"
    beside = entry(4, *["UES"] * 5, start=0.2)
    assert why(beside, first) == "", "two texts at the same time are two signs"


def test_the_facts_keep_the_other_readings_so_that_the_search_finds_them():
    found = entry(2, *["4561"] * 6, *["45G1"] * 4)
    found.add(reading(3.0, "4561", read=False))
    assert pages.facts(found, (320, 240)) == {
        "Last seen": "0:03.0", "In view": "3.0 s", "Read": "10 times, seen once more",
        "Also read as": "45G1 (4)", "Where": "centre",
        "Reader's confidence": "0.95 on average, best 0.95", "In the files": "#2"}
    assert pages.facts(entry(1, "A"), (320, 240))["Also read as"] == "nothing"


def test_the_card_shows_the_whole_word_also_at_the_border():
    frame = np.full((720, 1280, 3), 90, np.uint8)
    for box in ((0, 0, 40, 12), (1200, 700, 1280, 720), (100, 100, 900, 130), (0, 0, 1280, 720)):
        frame[box[1]:box[3], box[0]:box[2]] = (0, 200, 0)
        picture = pages.card(frame, box)
        assert picture.shape == (360, 640, 3)
        assert (picture[..., 1] > 150).any()
        frame[:] = 90


def test_the_curve_counts_the_texts_on_every_frame_that_was_read():
    entries = [entry(1, "A", "A"), entry(2, "B")]              # frames 0 and 1, frame 0
    assert pages.in_view(entries, range(0, 4), 10.0) == [(0.0, 2), (0.1, 1), (0.2, 0), (0.3, 0)]


def run(tmp_path: Path, source: Path, **extra):
    config = make_config(project, tmp_path, source, **({"page": PAGE} | extra))
    return run_pipeline(project.TextReadingPipeline(config, model=ColourSpotter()), source,
                        config.output_dir)


@pytest.fixture(name="yard")
def _yard(tmp_path: Path) -> Path:
    write_yard_video(tmp_path / "yard.mp4")
    return tmp_path / "yard.mp4"


def test_a_run_writes_the_page_with_the_numbers_of_the_table(tmp_path, yard):
    result = run(tmp_path, yard)
    path = result.extras["logbook"]
    text = path.read_text(encoding="utf-8")
    assert path.name == "yard_logbook.html" and 'id="clip-0"' in text and "\r" not in text
    data = page_data(path)
    assert data["length"] == pytest.approx(FRAMES / FPS, abs=0.001)
    assert data["note"] == f"A yard. {pages.CAVEAT}"
    assert data["titled"] == "Text" and data["addable"], "a person corrects and adds texts"
    with result.table_path.open(encoding="utf-8", newline="") as handle:
        table = list(csv.DictReader(handle))
    assert [e["title"] for e in data["entries"]] == [r["text"] for r in table] == ["HAMBURG", "Süd"]
    for found, line in zip(data["entries"], table, strict=True):
        assert found["id"] == f"t{line['id']}"
        assert found["start"] == pytest.approx(float(line["first_seen_s"]), abs=0.006)
        assert found["value"] == pytest.approx(100 * float(line["agreement"]), abs=0.06)
        assert found["facts"]["Last seen"] == line["last_seen"]
        assert found["facts"]["Where"] == line["where"]
        assert [caption for caption, _ in found["pictures"]] == ["The text", "Where it is"]
    red, blue = data["entries"]
    assert "HAMBVRG" in red["facts"]["Also read as"]
    assert red["doubt"].startswith("the readings disagree: HAMBURG") and not blue["doubt"]
    assert (red["group"], blue["group"], data["group"]) == ("", "sud", "Search word")
    fixed = {total["label"]: total["fixed"] for total in data["totals"]}
    assert fixed["Search words found"] == "1 of 2"             # sud, not maersk
    assert fixed["Left out by the program"] == "1"             # the green one-frame blob
    assert fixed["Most in view at once"] == "2"


def test_without_search_words_there_is_no_group(tmp_path, yard):
    data = page_data(run(tmp_path, yard, find=[]).extras["logbook"])
    assert data["group"] == "" and "Search words found" not in {
        total["label"] for total in data["totals"]}


def test_ignored_parts_are_blurred_in_the_pictures_too(tmp_path, yard, monkeypatch):
    seen = []
    keep = pages.Album.keep
    monkeypatch.setattr(project.Album, "keep", lambda self, number, frame, box: (
        seen.append(frame.copy()), keep(self, number, frame, box))[1])
    region = {"name": "blue sign", "points": [(0.55, 0.55), (0.9, 0.55), (0.9, 0.85),
                                              (0.55, 0.85)]}
    run(tmp_path, yard, ignore_regions=[region])
    raw = cv2.VideoCapture(str(yard)).read()[1]
    edge = slice(140, 160), slice(190, 270)                    # the edge of the blue sign
    assert seen and np.abs(raw[edge].astype(int) - seen[0][edge]).max() > 40


def test_a_video_without_text_gives_an_empty_page(tmp_path):
    source = tmp_path / "blank.mp4"
    with VideoWriter(source, fps=FPS, crf=10) as writer:
        for _ in range(6):
            writer.write(np.full((HEIGHT, WIDTH, 3), 128, np.uint8))
    data = page_data(run(tmp_path, source).extras["logbook"])
    assert data["entries"] == []
    assert [value for _, value in data["charts"][0][0]["points"]] == [0, 0, 0]


def test_without_the_page_section_nothing_is_written(tmp_path, yard):
    result = run(tmp_path, yard, page=None)
    assert "logbook" not in result.extras and not list((tmp_path / "out").glob("*.html"))


def test_the_sample_has_a_note_with_its_credit():
    page = load_config(CONFIG, project.TextReadingConfig).page
    assert "Work With Sounds" in page.note and "CC BY 3.0" in page.note
    assert load_config(CONFIG, project.TextReadingConfig, {"page": NULL}).page is None
