"""The count sheet (``core.tally``): what is counted, what is doubtful and why, on made-up
tracks."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import load_project_module, make_detections

from core.counting import LineCounter
from core.tally import (
    TallyPage,
    TallyRecorder,
    Thing,
    cutout,
    overlap,
    remember_class,
    tally_data,
    write_tally,
)
from core.video import VideoInfo

INFO = VideoInfo(320, 240, 20.0, 60)
NAMES = {0: "car", 1: "truck"}
FRAME = np.full((240, 320, 3), 90, dtype=np.uint8)


def sheet_data(path: Path) -> dict:
    """What the page was given, read back from the file."""
    text = path.read_text(encoding="utf-8")
    line = next(line for line in text.splitlines() if '"things"' in line and '"key"' in line)
    return json.JSONDecoder().raw_decode(line[line.index("{"):])[0]


def record(paths, *, line=True, frames=60, page=None, scores=None, votes=None, sizes=None,
           **options) -> TallyRecorder:
    """Feed a recorder. ``paths``: id -> ``f(frame)`` giving the centre, or None when not seen.
    The line runs down the middle of the picture, x = 160; to the right is "in"."""
    counter = LineCounter((160, 0), (160, 240)) if line else None
    recorder = TallyRecorder(INFO, page or TallyPage(), NAMES, counter, **options)
    for index in range(frames):
        seen = {k: f(index) for k, f in paths.items() if f(index) is not None}
        tracked = make_detections({k: (*xy, 0) for k, xy in seen.items()}, box_size=30)
        if seen:
            for n, k in enumerate(seen):
                tracked.confidence[n] = (scores or {}).get(k, 0.9)
                if k in (sizes or {}):
                    x, y = seen[k]
                    half = sizes[k] / 2
                    tracked.xyxy[n] = (x - half, y - half, x + half, y + half)
            kinds = tracked.class_id.copy()
            for n, k in enumerate(seen):
                tracked.class_id[n] = (votes or {}).get(k, lambda _: 0)(index)
            remember_class(tracked)
            tracked.class_id[:] = kinds
        crossings = counter.update(tracked, frame_index=index) if counter else []
        recorder.add(FRAME, index, tracked, crossings, in_view=len(seen))
    return recorder


def across(y: float, start: float = 40, speed: float = 4.0):
    return lambda index: (start + speed * index, y)


def one(things, number) -> Thing:
    return next(thing for thing in things if thing.id == str(number))


def test_a_clean_crossing_has_a_time_a_way_a_picture_and_no_doubt():
    things = record({1: across(60), 2: lambda i: (280 - 4 * i, 180)}).things()
    right, left = one(things, 1), one(things, 2)
    assert {right.way, left.way} == {"in", "out"}
    assert right.counted and right.doubt == [] and right.twin == ""
    assert right.at == pytest.approx(30 / 20, abs=0.11), "it reaches x = 160 in frame 30"
    picture = cv2.imdecode(np.frombuffer(right.picture, np.uint8), cv2.IMREAD_COLOR)
    assert picture.shape[1] / picture.shape[0] == pytest.approx(4 / 3, abs=0.05)
    x0, y0, x1, y1 = right.spot
    assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
    assert right.boxes[0][0] == pytest.approx(25, abs=1) and right.start == 0


def test_what_did_not_cross_is_kept_with_the_reason():
    things = record({1: across(60), 2: lambda i: (250 + i * 0.5, 180),
                     3: lambda i: (20 + 2 * i, 120), 4: lambda i: (40, 200) if i < 2 else None}
                    ).things()
    assert [thing.id for thing in things if thing.counted] == ["1"]
    assert one(things, 2).facts["Not counted"] == "already past the line when it was first seen"
    assert one(things, 3).facts["Not counted"] == "not at the line yet when the recording ends"
    assert not any(thing.id == "4" for thing in things), "two frames are a flicker"


def test_a_low_score_is_measured_against_the_others():
    things = record({n: across(30 * n) for n in range(1, 6)}, scores={3: 0.4}).things()
    assert one(things, 3).doubt == ["low score: 0.40, the others have 0.90"]
    assert all(not thing.doubt for thing in things if thing.id != "3")
    called = record({n: across(30 * n) for n in range(1, 6)}, scores={3: 0.4},
                    score_label="Likeness").things()
    assert one(called, 3).doubt[0].startswith("low likeness")


def test_two_that_hide_each_other_on_the_line_are_said_once():
    things = record({1: across(100), 2: across(112, start=44)}).things()
    told = [thing for thing in things if thing.doubt]
    assert len(told) == 1 and "one partly hides the other" in told[0].doubt[0]
    apart = record({1: across(60), 2: across(180)}).things()
    assert not any(thing.doubt for thing in apart)


def test_a_track_lost_while_it_crossed_and_one_lost_before_the_line():
    gone = record({1: lambda i: None if 26 <= i < 38 else (40 + 4 * i, 60)}).things()
    assert "not seen for 0.7 s when it crossed" in one(gone, 1).doubt[0]
    before = record({1: across(60), 2: lambda i: (40 + 4 * i, 180) if i < 26 else None}).things()
    lost = one(before, 2)
    assert not lost.counted and lost.doubt == ["lost just before the line"]
    behind = record({1: across(60), 2: lambda i: (40 + 4 * i, 180) if i > 33 else None}).things()
    assert "may have crossed unseen" in one(behind, 2).doubt[0]


def test_votes_for_another_class_and_an_edge():
    things = record({1: across(60), 2: across(180)},
                    votes={1: lambda i: 1 if i % 5 < 2 else 0}).things()
    assert one(things, 1).doubt == ["seen as car 60% of the time, as truck 40%"]
    edge = record({1: across(10)}).things()
    assert one(edge, 1).doubt == ["cut off by the edge of the picture when it crossed"]


def test_size_only_matters_where_all_are_of_one_size():
    paths = {n: across(40 * n) for n in range(1, 6)}
    sizes = {3: 44}
    assert not any(t.doubt for t in record(paths, sizes=sizes).things() if t.id == "3" and any(
        "size" in text for text in t.doubt))
    things = record({**paths, 3: across(120)}, sizes=sizes, same_size=True).things()
    assert any("perhaps two together" in text for text in one(things, 3).doubt)


def test_without_a_line_the_project_says_what_counts():
    recorder = record({1: lambda i: (60, 60), 2: lambda i: (160, 60) if i >= 20 else None,
                       3: lambda i: (300, 60) if i in range(10, 15) else None},
                      line=False, min_frames=8, still=True)
    things = recorder.things(counted={1: 0, 2: 1})
    assert [(t.id, t.counted, t.kind) for t in things if t.counted] == [
        ("1", True, "car"), ("2", True, "truck")]
    assert one(things, 1).at == pytest.approx(7 / 20)
    assert one(things, 2).at == pytest.approx(27 / 20)
    assert one(things, 3).facts["Not counted"] == "seen for only 0.2 s"
    assert one(things, 1).way == ""


def test_one_that_appears_where_another_was_lost_may_be_the_same():
    recorder = record({1: lambda i: (100, 100) if i < 25 else None,
                       2: lambda i: (104, 102) if i >= 30 else None}, line=False)
    second = one(recorder.things(counted={1: 0, 2: 0}), 2)
    assert second.twin == "1" and second.doubt[0] == (
        "it appears where {1} was lost: maybe the same one")
    data = tally_data(TallyPage(), INFO, 3.0, recorder.things(counted={1: 0, 2: 0}), step=0.1)
    assert data["things"][1]["doubt"][0] == "it appears where No. 1 was lost: maybe the same one"


def test_a_project_adds_what_it_knows():
    recorder = record({1: across(60)})
    (thing,) = recorder.things(explain=lambda track: (["the label is upside down"],
                                                      {"Votes": str(track.frames)}))
    assert thing.doubt == ["the label is upside down"] and thing.facts["Votes"] == "60"


def test_the_page(tmp_path):
    page = TallyPage(title="Street", note="A test", kinds=["van", "car"],
                     ways={"in": "to town"}, expected=3)
    files = record({1: across(60), 2: across(180, start=20)}, page=page).write(
        tmp_path / "a_sheet.html", noun=("vehicle", "vehicles"), expect="Vehicles expected",
        fields=("Place",))
    assert set(files) == {"page"}
    data = sheet_data(files["page"])
    assert data["title"] == "Street" and data["noun"] == ["vehicle", "vehicles"]
    assert data["kinds"] == ["car", "van"], "the model's classes first, none twice"
    assert data["ways"] == {"in": "to town", "out": "out"} and data["expected"] == 3
    assert [(t["n"], t["counted"]) for t in data["things"]] == [(1, True), (2, True)]
    assert data["level"] == [[0.0, 2]], "only where the number changes"
    scan = data["scan"]
    tile = cv2.imdecode(np.frombuffer(base64.b64decode(scan["pictures"][0]), np.uint8),
                        cv2.IMREAD_COLOR)
    assert tile.shape[:2] == (scan["height"], scan["columns"])


def test_a_page_with_nothing_on_it(tmp_path):
    files = record({}).write(tmp_path / "a_sheet.html")
    data = sheet_data(files["page"])
    assert data["things"] == [] and data["kinds"] == [] and data["line"] is not None
    flat = record({}, line=False).write(tmp_path / "b_sheet.html", counted={})
    data = sheet_data(flat["page"])
    assert data["line"] is None and data["scan"] is None and data["ways"] == {}


def test_a_large_video_stays_beside_the_page(tmp_path):
    files = record({1: across(60)}, page=TallyPage(embed_mb=0)).write(tmp_path / "a_sheet.html")
    assert files["video"].is_file() and files["video"].parent == tmp_path


def test_records_without_a_recorder(tmp_path):
    thing = Thing("a", "egg", 1.0, [(10, 10, 20, 20), None], doubt=["like {b}"])
    other = Thing("b", "egg", 2.0, [(30, 10, 40, 20)], counted=False)
    out = write_tally(tmp_path / "x.html", TallyPage(), INFO, 3.0, [thing, other], b"0000",
                      step=0.1)
    data = sheet_data(out["page"])
    assert data["things"][0]["doubt"] == ["like #b"] and data["things"][0]["boxes"][1] == 0
    with pytest.raises(ValueError, match="own id"):
        tally_data(TallyPage(), INFO, 3.0, [thing, thing], step=0.1)


def test_for_ones_own_video_or_line_what_is_said_about_the_sample_goes():
    page = TallyPage(note="A motorway", ways={"in": "north"}, kinds=["van"])
    assert page.elsewhere(video=False, line=False) == page
    line = page.elsewhere(video=False, line=True)
    assert line.note == "A motorway" and line.ways == {}
    video = page.elsewhere(video=True, line=False)
    assert video.note == "" and video.ways == {} and video.kinds == ["van"]
    given = page.elsewhere(True, True, keep={"page.note": "x", "page.ways.in": "y"})
    assert given == page and page.note == "A motorway"


def test_the_picture_says_where_the_thing_is():
    frame = np.zeros((100, 200, 3), np.uint8)
    frame[40:60, 90:110] = 255
    picture, (x0, y0, x1, y1) = cutout(frame, (90, 40, 110, 60))
    height, width = picture.shape[:2]
    inside = picture[round(y0 * height) + 1:round(y1 * height) - 1,
                     round(x0 * width) + 1:round(x1 * width) - 1]
    assert inside.size and inside.min() == 255
    assert cutout(frame, (0, 0, 20, 20))[1][:2] == (0, 0), "at the edge it stays in the picture"


def test_overlap_is_a_share_of_the_smaller_box():
    assert overlap((0, 0, 10, 10), (5, 0, 25, 10)) == pytest.approx(0.5)
    assert overlap((0, 0, 10, 10), (20, 0, 30, 10)) == 0


@pytest.mark.parametrize(("project", "pipeline"), [
    ("vehicle-counting", "VehicleCountingPipeline"),
    ("count-by-example", "CountByExamplePipeline"),
    ("livestock-counting", "LivestockCountingPipeline"),
    ("fruit-counting", "FruitCountingPipeline"),
])
def test_run_drops_the_words_about_the_sample_for_ones_own_video(tmp_path, monkeypatch, project,
                                                                pipeline):
    run = load_project_module(project, "run")
    given = []

    class Stop(Exception):
        pass

    def keep(config):
        given.append(config.page)
        raise Stop

    def page(*args):
        monkeypatch.setattr("sys.argv", ["run.py", *args])
        with pytest.raises(Stop):
            run.main()
        return given.pop()

    monkeypatch.setattr(run, pipeline, keep)
    own = tmp_path / "own.mp4"
    own.write_bytes(b"")
    line = ["--line", "0.5", "0", "0.5", "1"]
    sample = page()
    assert "Wikimedia" in sample.note
    assert page(*line).note == sample.note and page(*line).ways == {}
    mine = page("--source", str(own))
    assert mine.note == "" and mine.ways == {} and mine.title == sample.title
    assert page("--source", str(own), "--set", "page.note=Gate 2").note == "Gate 2"
    assert page("--set", "page=null") is None
    assert page("--source", str(own), "--set", "page=null") is None
