"""The dart log: what a run puts on the page. A fake engine, no models."""

import json
import math
import random

import cv2
import numpy as np
import pytest
from conftest import load_project_module

from core.logbook import LogbookPage
from core.paths import ASSETS_DIR
from core.runner import run_pipeline
from core.video import VideoWriter

logic = load_project_module("dart-replay")
log = load_project_module("dart-replay", "logbook_page")
SAMPLE = ASSETS_DIR / "dart-replay/sample.mp4"


def page_data(path):
    text = path.read_text(encoding="utf-8")
    line = next(line for line in text.splitlines() if '"entries"' in line and '"key"' in line)
    return json.JSONDecoder().raw_decode(line[line.index("{"):])[0]


class Engine:
    """Every frame gets the next list of tips, the same for each camera or one list per camera."""

    info = {"provider": "test"}

    def __init__(self, *frames, offline=()):
        self.tiles = iter([tips for frame in frames for tips in
                           (frame if isinstance(frame, tuple) else (frame,) * 3)])
        self.boards = 0
        self.offline = offline

    def board(self, image):
        self.boards += 1
        if (self.boards - 1) % 3 in self.offline:
            return None
        return np.array([[1.0, 0.0, -160.0], [0.0, 1.0, -90.0], [0.0, 0.0, 1.0]])

    def tips(self, H, image):
        return next(self.tiles)


def run(tmp_path, engine, count, page=True):
    module = load_project_module("dart-replay", "pipeline")
    source = tmp_path / "stills.mp4"
    with VideoWriter(source, 1) as writer:
        for i in range(count):
            writer.write(np.full((360, 640, 3), 40 + 20 * i, np.uint8))
    config = module.DartConfig(source=source, output_dir=tmp_path,
                               page=LogbookPage(title="Dart log") if page else None)
    return run_pipeline(module.DartPipeline(config, engine), source, tmp_path)


A, B = (0.0, -50.0), (40.0, -60.0)


def test_one_record_per_dart_with_points_doubts_and_a_picture_per_camera(tmp_path):
    engine = Engine([], [A], ([A, B], [A, B], [A]), ([A, B], [A, B, (0, 60)], [A]), [],
                    [], [(0.0, 104.0)])
    result = run(tmp_path, engine, 7)
    data = page_data(result.extras["logbook"])
    first, second, third, other = data["entries"]
    assert [e["title"] for e in data["entries"]] == [
        "Dart 1, single 20", "Dart 2, single 18", "Dart 3", "Dart 1, treble 3"]
    assert [e["value"] for e in data["entries"]] == [20, 18, None, 9]
    assert [e["group"] for e in data["entries"]] == ["Turn 1"] * 3 + ["Turn 2"]
    assert [e["start"] for e in data["entries"]] == [1, 2, 3, 6] and data["length"] == 7
    assert not first["doubt"] and not second["doubt"] and not other["doubt"]
    assert third["doubt"] == "only camera 1 found a single new tip"
    captions = [caption for caption, _ in second["pictures"]]
    assert captions == ["Camera 0: S18", "Camera 1: S18", "Camera 2: no single new tip",
                        "On the board"]
    assert third["facts"]["In the CSV"] == "group 0, frame 3"
    assert data["value"]["fixable"] and data["value"]["digits"] == 0
    totals = {t["label"]: t for t in data["totals"]}
    assert totals["Points of the decided darts"]["how"] == "sum"
    assert totals["Decided by the cameras"]["fixed"] == "3 of 4"
    assert totals["Best turn with all its points"]["how"] == "best_group" and data["addable"]


def test_no_new_tip_and_no_page_section(tmp_path):
    result = run(tmp_path, Engine([], [], offline=(1,)), 2)
    entry, = page_data(result.extras["logbook"])["entries"]
    assert entry["value"] is None and entry["title"] == "Dart 1"
    assert entry["doubt"] == "no camera found a single new tip, not aligned: camera 1"
    assert [caption for caption, _ in entry["pictures"]] == [
        "Camera 0: no single new tip", "Camera 1: not aligned", "Camera 2: no single new tip"]
    assert "logbook" not in run(tmp_path, Engine([], [A]), 2, page=False).extras


def test_a_recording_without_a_throw(tmp_path):
    data = page_data(run(tmp_path, Engine([]), 1).extras["logbook"])
    assert data["entries"] == [] and [t["how"] for t in data["totals"]] == ["sum", "count"]


@pytest.mark.parametrize("tips, words", [
    ([(9, -60), (10, -60), (9, -60)], "the cameras disagree: S20, S1, S20"),
    ([(0, -60), (0, -67), None], "the cameras place the tip 7.0 mm apart (limit 6 mm)"),
    ([(0, -95.5)] * 3, "the tip is 1.50 mm from a wire (limit 2 mm)"),
    ([(0, -60)] * 3, ""),
])
def test_reasons(tips, words):
    reading = logic.decide(tips)
    row = dict(reason=reading.reason, wire_mm=reading.wire,
               **{f"cam{i}": logic.score(p)[0] if p else "" for i, p in enumerate(tips)})
    assert log.why(row, tips) == words


def test_points_and_names_of_every_bed():
    assert [log.points(bed) for bed in ("OUT", "B25", "B50", "S7", "D16", "T20")] == [
        0, 25, 50, 7, 32, 60]
    assert log.words("D16") == "Double 16" and log.words("B50") == "Bull"
    assert all(log.points(bed) <= 60 and log.words(bed) for bed in logic.MARKS[2:])


def test_the_drawn_board_follows_the_rules_that_name_the_bed():
    half, size = 180.0, (720, 720)
    _, beds = log.board((0.0, 0.0), half, size)
    rng = random.Random(3)
    checked = 0
    while checked < 300:
        x, y = rng.uniform(-179, 179), rng.uniform(-179, 179)
        name, gap = logic.score((x, y))
        if gap < 1 or math.hypot(x, y) > 178:  # a pixel is half a millimetre
            continue
        pixel = beds[int((y + half) * 2), int((x + half) * 2)]
        assert log.bed_name(pixel) == name
        checked += 1
    drawn = log.board_map([None, (0.0, -50.0), None])
    assert drawn.shape == (405, 720, 3)
    assert np.any(np.all(drawn == log.CAMERA_INKS[1], axis=2)), "the tip in its camera's colour"


def test_the_ring_marks_the_tip_and_the_corner_shows_the_throw_before():
    before, after = (np.full((720, 1280, 3), v, np.uint8) for v in (10, 200))
    shot = log.close_up(before, after, (300, 200), log.CAMERA_INKS[0])
    assert tuple(shot[405 // 2, 360 + 34]) == log.CAMERA_INKS[0]
    assert tuple(shot[405 // 2, 360]) == (200, 200, 200), "the tip itself stays free"
    assert tuple(shot[340, 600]) == (10, 10, 10)
    plain = log.close_up(before, after, None)
    assert cv2.countNonZero(cv2.inRange(plain, log.CAMERA_INKS[0], log.CAMERA_INKS[0])) == 0


def test_the_note_about_the_sample_is_dropped_for_other_videos(monkeypatch, tmp_path, capsys):
    program = load_project_module("dart-replay", "run")
    seen = []

    class Stop(Exception):
        pass

    def stop(pipeline, *args, **kwargs):
        seen.append(pipeline.config.page)
        raise Stop

    monkeypatch.setattr(program, "Engine", lambda *a, **kw: Engine([]))
    monkeypatch.setattr(program, "run_pipeline", stop)
    other = tmp_path / "match.mp4"
    other.write_bytes(b"x")
    mine = ["--source", str(other), "--set", "page.note=Club night"]
    gone = ["--source", str(other), "--set", "page=null"]
    for flags in ([], ["--source", str(other)], mine, gone):
        monkeypatch.setattr("sys.argv", ["run.py", *flags])
        with pytest.raises(Stop):
            program.main()
    assert "Dartscribe" in seen[0].note and seen[1].note == ""
    assert seen[2].note == "Club night" and seen[3] is None
    app = load_project_module("dart-replay", "app")
    assert app.page_for(SAMPLE).note and app.page_for(other).note == ""
