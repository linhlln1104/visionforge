"""The lesson of paper-geometry: its answers, lengths, net and cube against ``logic.cut``."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from conftest import load_project_module

from core.config import load_config
from core.paths import ASSETS_DIR, REPO_ROOT
from core.runner import run_pipeline
from core.video import VideoInfo

logic = load_project_module("paper-geometry", "logic")
lesson = load_project_module("paper-geometry", "lesson_page")
pipeline = load_project_module("paper-geometry", "pipeline")
runner = load_project_module("paper-geometry", "run")
CUTS = lesson.all_cuts()
TASKS = {task["id"]: task for task in lesson.tasks()}


def page_data(path):
    line = next(line for line in path.read_text(encoding="utf-8").splitlines()
                if '"cuts"' in line and '"key"' in line)
    return json.JSONDecoder().raw_decode(line[line.index("{"):])[0]


def answer(key):
    return TASKS[key]["options"][TASKS[key]["right"]]


def film(path, frames, fps=10):
    height, width = frames[0].shape[:2]
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for frame in frames:
        out.write(frame)
    out.release()
    return path


def card():
    """The printable marker, small, on a grey table."""
    marker = cv2.resize(cv2.imread(str(ASSETS_DIR / "paper-geometry/marker-37.png")), (150, 150))
    frame = np.full((360, 480, 3), 120, np.uint8)
    frame[110:260, 170:320] = marker
    return frame


def config(source, folder, page):
    return pipeline.PaperConfig(source=source, output_dir=folder, page=page)


@pytest.mark.parametrize("key", list(CUTS))
def test_every_section_on_the_page_is_the_one_of_the_project(key):
    row = CUTS[key]
    assert len(row["steps"]) == round(row["top"] / lesson.STEP) + 1
    for k, (_, size, xyz, uv) in enumerate(row["steps"]):
        points, planar = logic.cut(round(k * lesson.STEP, 10), row["normal"])
        assert np.allclose(xyz, points, atol=6e-5) and np.allclose(uv, planar, atol=6e-5)
        assert size == pytest.approx(logic.area(planar) if len(planar) > 2 else 0, abs=1e-7)


def test_the_number_of_sides_only_changes_where_the_page_draws_a_tick():
    for row in CUTS.values():
        marks = [round(level / lesson.STEP) for level in row["turns"]]
        for a, b in zip(marks, marks[1:], strict=False):
            assert len({len(step[2]) for step in row["steps"][a + 1:b]}) == 1


def test_names_of_shapes():
    def called(*points):
        return lesson.shape(np.array(points, float))

    assert called() == "nothing" and called((0, 0)) == "point" and called((0, 0), (1, 0)) == "line"
    assert called((0, 0), (2, 0), (1, 3)) == "isosceles triangle"
    assert called((0, 0), (2, 0), (0.3, 1)) == "triangle"
    assert called((0, 0), (1, 0), (1, 1), (0, 1)) == "square"
    assert called((0, 0), (2, 0), (2, 1), (0, 1)) == "rectangle"
    assert called((0, 0), (2, 1), (4, 0), (2, -1)) == "rhombus"
    assert called((0, 0), (3, 0), (4, 1), (1, 1)) == "parallelogram"
    assert called((0, 0), (4, 0), (3, 1), (1, 1)) == "quadrilateral"
    at = [CUTS["corner"]["steps"][k][0] for k in (0, 50, 100, 101, 150, 200, 300)]
    assert at == ["point", "equilateral triangle", "equilateral triangle", "hexagon",
                  "regular hexagon", "equilateral triangle", "point"]
    assert CUTS["level"]["steps"][40][0] == "square" and CUTS["tilted"]["steps"][150][0] == \
        "pentagon"


def test_right_answers_follow_from_the_geometry():
    assert [answer(key) for key in TASKS] == [
        "Triangle", "Hexagon", "1.00", "1.41", "4 times", "1.50", "No", "Rectangle"]
    corner = CUTS["corner"]["steps"]
    assert max(corner, key=lambda step: step[1]) is corner[150]
    assert corner[100][1] / corner[50][1] == pytest.approx(4, abs=1e-6)
    assert all(len(step[2]) != 5 for step in corner)
    then = TASKS["five"]["then"]
    assert len(CUTS[then["direction"]]["steps"][round(then["level"] / lesson.STEP)][2]) == 5
    for task in TASKS.values():
        assert len(set(task["options"])) == len(task["options"])
        assert all(0 <= level <= CUTS[task["direction"]]["top"] for level in task["path"])


def test_a_question_without_exactly_one_right_option_is_refused():
    with pytest.raises(ValueError, match="0 times"):
        lesson.choice([1, 2], 3)
    with pytest.raises(ValueError, match="2 times"):
        lesson.choice([1, 1], 1)
    with pytest.raises(ValueError, match="fits 0"):
        lesson.names(("Square", "Hexagon"), "equilateral triangle")


def test_the_net_folds_into_the_cube_with_the_print_outside():
    faces = lesson.net_faces()
    assert len({tuple(face["at"]) for face in faces}) == 6
    for face in faces:
        outward = np.cross(face["right"], face["up"])
        centre = face["origin"] + (face["right"] + face["up"]) / 2
        assert np.allclose(centre - 0.5, outward / 2)
    net = lesson.net()
    assert (len(net["folds"]), len(net["tabs"]), len(net["outline"])) == (5, 7, 14)


@pytest.mark.parametrize("key, level", [("corner", 0.5), ("corner", 1.0), ("corner", 1.5),
                                        ("tilted", 1.5), ("upright", 1.0)])
def test_the_line_on_the_net_is_the_outline_of_the_cut(key, level):
    normal = CUTS[key]["normal"]
    lines = np.array(lesson.cut_on_net(level, normal))
    sides = lesson.side_lengths(logic.cut(level, normal)[1])
    lengths = np.linalg.norm(lines[:, 0] - lines[:, 1], axis=1)
    if key == "upright":  # two sides are edges of the cube and lie on two faces each
        sides = np.append(sides, [1, 1])
    assert np.allclose(np.sort(lengths), np.sort(sides), atol=2e-4)


def test_the_cube_on_the_close_up_is_the_cube_of_the_video():
    camera = np.array([[500, 0, 240], [0, 500, 180], [0, 0, 1.0]])
    view = (np.array([[0.3], [2.8], [0.2]]), np.array([[0.2], [-0.1], [6.0]]))
    window, size = (np.array([250.0, 170.0]), 90.0), 300
    matrix = lesson.cube_camera(view, camera, window, size)
    shown = matrix @ np.column_stack([logic.POINTS, np.ones(8)]).T
    seen = cv2.projectPoints(lesson.on_marker(logic.POINTS), *view, camera, None)[0].reshape(-1, 2)
    assert np.allclose((shown[:2] / shown[2]).T, (seen - window[0]) * (size / 180) + size / 2)


def test_the_lesson_is_written_with_a_place_per_frame(tmp_path):
    blank = np.full((360, 480, 3), 120, np.uint8)
    source = film(tmp_path / "in.mp4", [card()] * 6 + [blank] * 3)
    page = {"title": "A card", "note": "Mine", "width": 200}
    result = run_pipeline(pipeline.PaperPipeline(config(source, tmp_path / "out", page)), source,
                          tmp_path / "out")
    path = result.extras["page"]
    assert path.name == "in_lesson.html"
    data = page_data(path)
    assert (data["title"], data["note"], data["size"], data["fps"]) == ("A card", "Mine", 200, 10)
    found = [place is not None for place in data["places"]]
    assert len(found) == result.frames == 9
    assert sum(found) == result.summary["anchored_frames"] == 6 and found[:6] == [True] * 6
    for place in data["places"][:6]:
        assert len(place) == 12
        spots = np.reshape(place, (3, 4)) @ np.column_stack([logic.POINTS, np.ones(8)]).T
        assert ((spots[:2] / spots[2] >= 0) & (spots[:2] / spots[2] <= 200)).all()
    assert [task["id"] for task in data["tasks"]] == list(TASKS)
    assert len(data["net"]["cuts"]) == 5


def test_a_recording_without_the_marker_still_gives_the_lesson(tmp_path):
    source = film(tmp_path / "in.mp4", [np.full((120, 160, 3), 90, np.uint8)] * 3)
    result = run_pipeline(pipeline.PaperPipeline(config(source, tmp_path, {})), source, tmp_path)
    data = page_data(result.extras["page"])
    assert data["places"] == [None] * 3 and len(data["tasks"]) == 8


def test_no_page_section_no_page(tmp_path):
    source = film(tmp_path / "in.mp4", [card()] * 3)
    result = run_pipeline(pipeline.PaperPipeline(config(source, tmp_path, None)), source, tmp_path)
    assert "page" not in result.extras and not list(tmp_path.glob("*.html"))
    live = pipeline.PaperPipeline(config(source, tmp_path, {}))
    live.start(VideoInfo(480, 360, 0, None, realtime=True))
    assert live.lesson is None


def test_an_own_recording_does_not_carry_the_words_of_the_sample(tmp_path, monkeypatch, capsys):
    seen = []

    def stop(paper, *args, **kwargs):
        seen.append(paper.config.page)
        summary = dict(anchored_frames=1, lost_frames=0, unstable_frames=0)
        return SimpleNamespace(summary=summary, frames=1, seconds=1, fps=1, video_path="v",
                               summary_path="s", table_path="t", extras={"page": Path("p.html")})

    monkeypatch.setattr(runner, "run_pipeline", stop)
    own = film(tmp_path / "own.mp4", [card()])
    for flags in ([], ["--source", str(own)], ["--source", str(own), "--set", "page.note=Mine"],
                  ["--source", str(own), "--set", "page=null"]):
        monkeypatch.setattr(sys, "argv", ["run.py", *flags])
        runner.main()
    sample, without, mine, none = seen
    assert sample.title and "CC BY 4.0" in sample.note
    assert (without.title, without.note) == ("", "")
    assert (mine.title, mine.note) == ("", "Mine")
    assert none is None
    assert "open p.html" in capsys.readouterr().out


def test_the_sample_config_writes_a_page():
    path = REPO_ROOT / "projects/paper-geometry/config.yaml"
    assert load_config(path, pipeline.PaperConfig).page.title == "Sections of a cube"
