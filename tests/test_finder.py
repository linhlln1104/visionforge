"""The search page (core/finder.py) without a model: what goes into the page, how it carries the
videos, and that typed words mean the same in the page as in video-search's Python code."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import load_project_module

from core import finder
from core.finder import Clip, Facet, FinderPage, Item, Words

logic = load_project_module("video-search", "logic")
library = load_project_module("video-search", "library")

NODE = shutil.which("node")


def page_data(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    line = next(line for line in text.splitlines() if '"clips"' in line and '"key"' in line)
    return json.JSONDecoder().raw_decode(line[line.index("{"):])[0]


def car(number: int, **changes) -> Item:
    values = {"clip": 0, "label": "white car", "start": 1.0, "end": 3.0, "at": 2.0,
              "boxes": [(2.0, 0.1, 0.2, 0.3, 0.4)], "id": f"v{number}",
              "facets": {"colour": "white"}, "swatch": "#eeeeee"}
    return Item(**{**values, **changes})


def test_small_videos_go_into_the_page_and_large_ones_stay_beside_it(tmp_path):
    video = tmp_path / "in put" / "road 1.mp4"
    video.parent.mkdir()
    video.write_bytes(b"\x00video" * 1000)
    clips = [Clip("Road", video, 12.0)]
    inside = finder.write_finder(tmp_path / "out" / "a.html", FinderPage(), clips, [car(1)])
    assert 'id="clip-0"' in inside.read_text(encoding="utf-8")
    assert page_data(inside)["clips"][0]["src"] == ""
    beside = finder.write_finder(tmp_path / "out" / "b.html", FinderPage(embed_mb=0.001), clips,
                                 [car(1)])
    assert 'id="clip-0"' not in beside.read_text(encoding="utf-8")
    assert page_data(beside)["clips"][0]["src"] == "../in%20put/road%201.mp4"


def test_a_missing_video_is_no_error(tmp_path):
    out = finder.write_finder(tmp_path / "a.html", FinderPage(),
                              [Clip("Gone", tmp_path / "gone.mp4", 5.0)], [car(1)])
    assert page_data(out)["clips"][0]["src"] == ""


def test_the_page_is_complete_and_text_from_files_stays_text(tmp_path):
    out = finder.write_finder(
        tmp_path / "a.html", FinderPage(title="Cars", note="Video: A. N. Other"),
        [Clip("</script><b>x", None, 5.0)], [car(1)], [Facet("colour", "Colour", fixable=True)])
    text = out.read_text(encoding="utf-8")
    assert "\r" not in text and "</script><b>x" not in text
    for left_over in ("/*THEME*/", "/*DATA*/", "<!--MEDIA-->"):
        assert left_over not in text
    assert not re.search(r"""(src|href)=["']https?://""", text)  # nothing is loaded from the web
    data = page_data(out)
    assert data["clips"][0]["title"] == "</script><b>x" and data["title"] == "Cars"
    assert data["items"][0]["boxes"] == [[2.0, 100, 200, 300, 400]]


def test_items_to_mark_need_their_own_id():
    with pytest.raises(ValueError, match="own id"):
        finder.finder_data(FinderPage(), [Clip("a", None, 1.0)], [car(1), car(1)])


def test_answers_belong_to_what_was_found():
    clips = [Clip("a", None, 9.0)]
    one, same, other = (finder.finder_data(FinderPage(), clips, [car(1, end=end)])["key"]
                        for end in (3.0, 3.0, 4.0))
    assert one == same != other


@pytest.mark.parametrize("box", [(0, 0, 4, 4), (630, 350, 640, 360), (0, 0, 640, 360), None,
                                 (300, 0, 310, 360)])
def test_a_thumbnail_always_has_the_same_size(box):
    frame = np.zeros((360, 640, 3), np.uint8)
    picture = cv2.imdecode(np.frombuffer(finder.crop_thumb(frame, box), np.uint8), 1)
    assert picture.shape[1::-1] == finder.THUMB_WH


# --- the same words and the same moments as in Python -------------------------------------------

QUERIES = ["car", "cars", "the cars", "a  Bus", "buses", "people", "person", "bags", "bag",
           "trash cans", "shelves", "knives", "batteries", "glasses", "dogs", "helmet?", "men",
           "woman", "vehicle", "vehicles", "xyzzy", "leaves", "the", "children", "glass",
           "bicycles", "suitcase!"]


def synthetic_index() -> logic.VideoIndex:
    """Names that blink, overlap and leave gaps of just the joining time, at an odd rate."""
    rng = np.random.default_rng(3)
    vocabulary = logic.Vocabulary.from_file()
    names = [name for name in ("car", "bus", "taxi", "person", "pedestrian", "backpack",
                               "handbag", "waste container", "dog", "suitcase", "helmet")
             if name in vocabulary]
    hits = []
    for track, name in enumerate(names):
        for frame in range(0, 900, 15):
            if rng.random() < 0.35:
                x, y = rng.integers(0, 500), rng.integers(0, 250)
                hits.append(logic.Detection(frame, name, round(float(rng.uniform(0.3, 0.9)), 3),
                                            (float(x), float(y), float(x + 80), float(y + 60)),
                                            track))
    return logic.VideoIndex("clip.mp4", 640, 360, 30000 / 1001, 900, list(range(0, 900, 15)),
                            hits)


@pytest.mark.skipif(NODE is None, reason="node runs the page's own code")
def test_the_page_understands_words_and_joins_moments_like_the_python_code(tmp_path):
    index = synthetic_index()
    vocabulary = logic.Vocabulary.from_file()
    settings = logic.MomentSettings(confidence=0.3, gap_s=1.0, min_hits=2, track_share=None)
    items = library.library_items(index, 0, settings, lambda frames: {})
    page = finder.write_finder(tmp_path / "a.html", FinderPage(),
                               [Clip("Clip", None, index.duration_s, index.step_s)], items,
                               words=library.words(vocabulary, settings, ["car"]))
    text = page.read_text(encoding="utf-8")
    code = text[text.index("const vocabulary = new Set("):text.index("/* ---- results ---- */")]
    script = tmp_path / "words.js"
    script.write_text(
        f"const D = {json.dumps(page_data(page))}; const W = D.words, items = D.items;\n{code}\n"
        f"const ask = q => {{ const m = meaning(q); return {{names: m.names || null, "
        "refused: !!m.refused, moments: m.names ? moments(m.names, q).map(x => "
        "[x.start, x.end, x.at, x.boxes.length]) : []}; };\n"
        f"console.log(JSON.stringify({json.dumps(QUERIES)}.map(ask)));", encoding="utf-8")
    shown = json.loads(subprocess.run([NODE, str(script)], capture_output=True, text=True,
                                      check=True, encoding="utf-8").stdout)
    found = 0
    for query, answer in zip(QUERIES, shown, strict=True):
        mapping = logic.map_query(query, vocabulary)
        assert answer["refused"] == (mapping.status == "denied"), query
        assert sorted(answer["names"] or []) == sorted(n.lower() for n in mapping.names), query
        moments = logic.find_moments(index, mapping.names, query, settings)
        assert len(answer["moments"]) == len(moments), query
        for (start, end, best, boxes), moment in zip(answer["moments"], moments, strict=True):
            assert (start, end, best) == pytest.approx(
                (moment.start_s, moment.end_s, moment.best_s), abs=2e-3), query
            assert boxes == sum(len(hits) for hits in moment.frame_hits.values()), query
        found += len(moments)
    assert found > 40


def test_words_carry_what_a_search_needs():
    words = library.words(logic.Vocabulary.from_file(), logic.MomentSettings(), ["bus"])
    assert isinstance(words, Words) and "woman" in words.refused
    assert "woman" not in {name.lower() for name in words.vocabulary}
    assert len(words.known["vehicle"]) > 3
