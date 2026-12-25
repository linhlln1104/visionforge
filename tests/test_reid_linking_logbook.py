"""The link review of re-identification linking: which pairs become records, which of them wait for
a person, and the page of a run with the fake segmenter and encoder (no weights are loaded)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from conftest import REPO_ROOT, load_project_module
from test_finder import page_data
from test_reid_linking import FPS, FRAMES, MeanColourEncoder, write_video

from core.config import NULL, ModelConfig, TrackerConfig, load_config
from core.runner import run_pipeline
from core.video import VideoWriter

pages = load_project_module("reid-linking", "logbook_page")
project = load_project_module("reid-linking", "pipeline")

CONFIG = REPO_ROOT / "projects/reid-linking/config.yaml"
ALL_CLEAR = {(track, side): (3, 3) for track in range(10) for side in ("last", "first")}


def row(old: int, new: int, similarity, *, gap: int = 10, gate: int = 1, motion: int = 0) -> dict:
    return {"old_id": old, "new_id": new, "old_last_frame": 100, "new_first_frame": 100 + gap,
            "gap_s": gap / 25, "distance": 0.043, "similarity": similarity,
            "in_appearance_gate": gate, "motion_link": motion}


def why(pair: dict, rows=(), links=(), clear=ALL_CLEAR) -> str:
    links = set(links)
    return pages.doubt(pair, pages.rival_of(pair, [pair, *rows]), links, 0.6, clear)


def test_every_new_track_gets_one_record():
    rows = [row(1, 3, 0.7), row(2, 3, 0.9),                 # the link wins, not the most alike
            row(1, 4, 0.2), row(2, 4, 0.5),                 # without a link: the most alike
            row(1, 5, 0.9, gate=0), row(1, 6, ""), row(2, 6, 0.1)]
    chosen = pages.review_rows(rows, {(1, 3)})
    assert [pages.key(r) for r in chosen] == [(1, 3), (2, 4), (2, 6)]
    # So each accepted link joins two groups that were apart: people = ids - accepted links.
    assert len({r["new_id"] for r in chosen}) == len(chosen)
    assert pages.review_rows([], set()) == []


def test_the_record_of_a_motion_link_may_lie_outside_the_appearance_gate():
    assert len(pages.review_rows([row(1, 3, 0.7, gate=0)], {(1, 3)})) == 1


@pytest.mark.parametrize(("similarity", "linked", "expected"), [
    (0.80, True, ""),
    (0.62, True, "only just alike enough: 0.62, the limit is 0.60"),
    (0.42, True, "linked by position only: 0.42 alike, the limit is 0.60"),
    (0.40, False, ""),
    (0.57, False, "only just not alike enough: 0.57, the limit is 0.60"),
    (0.5985, False, "only just not alike enough: 0.599, the limit is 0.60"),
    (0.70, False, "alike enough for a link (0.70), but they were not linked"),
    ("", False, "there was no picture to compare"),
])
def test_a_pair_close_to_the_limit_waits_for_a_person(similarity, linked, expected):
    assert why(row(1, 3, similarity), links=[(1, 3)] if linked else []) == expected


def test_a_second_candidate_that_looks_as_alike_leaves_a_link_open():
    link = row(1, 3, 0.80)
    assert why(link, [row(1, 4, 0.78)], [(1, 3)]) == "#1 and #4 are about as alike: 0.78"
    assert why(link, [row(2, 3, 0.78)], [(1, 3)]) == "#2 and #3 are about as alike: 0.78"
    assert why(link, [row(1, 4, 0.70), row(5, 6, 0.80)], [(1, 3)]) == ""
    lost = row(1, 4, 0.78)
    assert why(lost, [link], [(1, 3)]) == "alike enough for a link (0.78), but #1 was linked to #3"


def test_a_link_without_a_clear_picture_is_open_and_a_refused_pair_is_not():
    blurred = ALL_CLEAR | {(3, "first"): (0, 3)}
    assert why(row(1, 3, 0.8), links=[(1, 3)], clear=blurred) == \
        "no clear picture of #3 after the break"
    assert why(row(1, 3, 0.2), clear=blurred) == ""


def test_the_facts_name_what_position_alone_would_do():
    rows = [row(1, 3, 0.8, gap=1), row(2, 3, 0.1, motion=1), row(1, 4, 0.3, motion=1)]
    first = pages.facts(rows[0], rows[1], rows, 25.0, ALL_CLEAR, "appearance")
    assert first == {"Break": "0.04 s (1 frame)", "Off its path": "4 % of the picture width",
                     "Next best": "#2 and #3, 0.10", "By position alone": "#2 and #3",
                     "Clear pictures": "3 of 3 before, 3 of 3 after"}
    assert pages.facts(rows[2], None, rows, 25.0, {}, "appearance")["By position alone"] == \
        "the same two"
    assert "By position alone" not in pages.facts(rows[0], None, rows, 25.0, {}, "motion")


def test_dots_are_not_joined():
    rows = [row(1, 3, 0.8, gap=0), row(1, 4, 0.3, gap=50)]
    assert pages.dots(rows, 25.0) == [(4.0, 0.8), (5.0, None), (6.0, 0.3)]


def test_a_portrait_at_the_border_keeps_its_shape():
    frame = np.zeros((240, 320, 3), np.uint8)
    for box in ((0, 0, 30, 90), (300, 200, 320, 240), (0, 0, 320, 240)):
        assert pages.portrait(frame, box, "#1").shape == (450, 360, 3)


def run(tmp_path: Path, source: Path, **extra):
    config = project.ReidLinkingConfig(**({
        "source": source, "output_dir": tmp_path / "out",
        "model": ModelConfig(backend="fake-reid-linking-blobs"),
        "tracker": TrackerConfig(track_activation_threshold=0.5),
        "page": {"title": "Links", "note": "Two squares."}} | extra))
    pipeline = project.ReidLinkingPipeline(config, encoder=MeanColourEncoder())
    pipeline.analyse(source)
    return run_pipeline(pipeline, source, config.output_dir, stem="walk")


@pytest.fixture(name="walk")
def _walk(tmp_path: Path) -> Path:
    write_video(tmp_path / "walk.mp4")
    return tmp_path / "walk.mp4"


def test_a_run_writes_the_review_with_the_numbers_of_the_tables(tmp_path, walk):
    result = run(tmp_path, walk)
    path = result.extras["logbook"]
    text = path.read_text(encoding="utf-8")
    assert path.name == "walk_logbook.html" and 'id="clip-0"' in text and "\r" not in text
    data = page_data(path)
    assert data["length"] == pytest.approx(FRAMES / FPS) and data["addable"]
    assert data["note"] == f"Two squares. {pages.CAVEAT}"
    with result.extras["candidates"].open(encoding="utf-8", newline="") as handle:
        table = {(r["old_id"], r["new_id"]): r for r in csv.DictReader(handle)}
    assert len(data["entries"]) == len(table) == 2
    for entry in data["entries"]:
        line = table[tuple(entry["id"][1:].split("-"))]
        assert entry["value"] == float(line["similarity"])
        assert entry["end"] - entry["start"] == pytest.approx(float(line["gap_s"]), abs=0.006)
        assert (entry["result"] == "same person") == (line["appearance_link"] == "1")
        assert [caption for caption, _ in entry["pictures"]][:2] == ["Before and after",
                                                                     "What was compared"]
    fixed = {total["label"]: total["fixed"] for total in data["totals"]}
    assert fixed["Tracker ids"] == "3" and result.summary["people"]["appearance"] == 2
    people = next(total for total in data["totals"] if total["label"] == "People")
    links = sum(entry["result"] == "same person" for entry in data["entries"])
    assert (people["how"], people["result"], people["limit"] - links) == ("rest", "same person", 2)
    linked, others = data["charts"][0]
    assert (linked["label"], others["label"]) == ("linked", "not linked")
    assert linked["marks"] == [[0.6, "needed for a link: 0.60"]] and not others["marks"]


def test_the_review_follows_the_linker_of_the_video(tmp_path, walk):
    data = page_data(run(tmp_path, walk, link={"linker": "motion"}).extras["logbook"])
    linked = [entry for entry in data["entries"] if entry["result"] == "same person"]
    assert len(linked) == 1 and linked[0]["doubt"].startswith("linked by position only")
    (other,) = [entry for entry in data["entries"] if entry not in linked]
    assert other["doubt"].startswith("alike enough for a link (1.00), but #")
    data = page_data(run(tmp_path, walk, link={"linker": "none"}).extras["logbook"])
    assert {entry["result"] for entry in data["entries"]} == {"other person"}
    assert any("but they were not linked" in entry["doubt"] for entry in data["entries"])


def test_a_video_without_people_gives_an_empty_review(tmp_path):
    source = tmp_path / "empty.mp4"
    with VideoWriter(source, fps=FPS, crf=18) as writer:
        for _ in range(6):
            writer.write(np.full((240, 320, 3), 60, np.uint8))
    data = page_data(run(tmp_path, source).extras["logbook"])
    assert data["entries"] == data["charts"] == []


def test_without_the_page_section_nothing_is_written(tmp_path, walk):
    assert "logbook" not in run(tmp_path, walk, page=None).extras
    assert not list((tmp_path / "out").glob("*.html"))


def test_every_sample_has_its_own_note_and_another_video_has_none():
    def page(**changes):
        return load_config(CONFIG, project.ReidLinkingConfig, changes).page

    assert "Sounds of Changes" in page().note and "CC BY 3.0" in page().note
    assert "QuinteroP" in page(clip="footfall-heatmap").note
    assert "NaBUru38" in page(clip="team-tracking").note
    assert page(clip="team-tracking").title == page().title == "Link review"
    assert page(source="other.mp4").note == "" and page(source="other.mp4").title == "Link review"
    assert page(source="other.mp4", **{"page.note": "Mine."}).note == "Mine."
    assert page(page=NULL) is None and page(source="other.mp4", page=NULL) is None
    bare = project.ReidLinkingConfig(source="a.mp4", output_dir=".", clip="a",
                                     clips={"a": {"page": {"note": "A sample."}}})
    assert bare.page is None, "a note alone asks for no page"
