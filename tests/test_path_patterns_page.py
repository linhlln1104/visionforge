"""The route editor of path-patterns without a model: what the page knows about every vehicle, that
its script judges paths exactly as ``logic.py`` does, and that the routes a person edited on it go
back into the program with the same result."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from conftest import load_project_module
from test_path_patterns import (
    COLOURS,
    FPS,
    FRAMES,
    SETTINGS,
    e2e_config,
    east,
    learn,
    line,
    pipeline,
    polyline_track,
    write_video,
)

from core.config import NULL, load_config
from core.projects import PROJECTS_DIR
from core.runner import run_pipeline
from core.video import VideoInfo

page = load_project_module("path-patterns", "routes_page")
logic = load_project_module("path-patterns", "logic")
NODE = shutil.which("node")
NOTHING = {"names": {}, "into": {}, "out": {}, "normal": {}, "answers": {}, "notes": {}}


def page_data(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    line = next(line for line in text.splitlines() if line.startswith("const DATA="))
    return json.JSONDecoder().raw_decode(line[line.index("{"):])[0]


def stopping(track_id: int, y: float) -> logic.Track:
    """West to east with a stop of 5 s half way."""
    x = np.r_[np.linspace(20, 200, 30), np.full(125, 200.0), np.linspace(200, 380, 30)]
    return logic.Track(track_id, np.arange(len(x)), np.c_[x, np.full(len(x), y)])


def scene():
    """Two routes (east, and south from the same road), and one vehicle of every other kind."""
    south = [polyline_track([(20, 200), (200, 200), (200, 380)], 30, track_id=10 + k, seed=k)
             for k in range(3)]
    others = [line((380, 200), (20, 200), 60, track_id=20),          # east driven backwards
              line((60, 40), (340, 60), 60, track_id=21),            # nobody else goes there
              stopping(22, 200.0),                                   # stops where nobody does
              line((100, 100), (104, 100), 40, track_id=23)]         # hardly moves
    tracks = [*east(), *south, *others]
    model = learn(tracks[:7])
    return model, tracks, {t.track_id: logic.judge(t, model) for t in tracks[:-1]}


def recorded(tracks) -> page.RoutesRecorder:
    recorder = page.RoutesRecorder(page.RoutesPage(width=200, fps=5),
                                   VideoInfo(400, 400, FPS, None))
    frame = np.full((400, 400, 3), 60, np.uint8)
    for index in range(int(max(t.last_frame for t in tracks)) + 1):
        there = [(t.track_id, t.points[index - t.first_frame]) for t in tracks
                 if t.first_frame <= index <= t.last_frame]
        recorder.add(frame, index, [i for i, _ in there],
                     np.array([[x - 10, y - 10, x + 10, y + 10] for _, (x, y) in there]))
    return recorder


@pytest.fixture(scope="module")
def junction():
    model, tracks, verdicts = scene()
    data = recorded(tracks).data(model, tracks, verdicts, {0: "car"}, True)
    return model, tracks, verdicts, json.loads(json.dumps(data))


def test_every_vehicle_is_a_record_with_its_time_picture_and_path(junction):
    model, tracks, verdicts, data = junction
    assert [v["id"] for v in data["vehicles"]] == [t.track_id for t in tracks]
    first = data["vehicles"][0]
    assert (first["kind"], first["from"], first["to"]) == ("car", 0.0, tracks[0].last_frame / FPS)
    assert first["picture"] and first["flags"] == [] and len(first["path"]) == SETTINGS.points
    shown = data["fps"]
    assert first["boxes"][0][0] == 0 and first["boxes"][-1][0] == int(first["to"] * shown)
    x0, y0, x1, y1 = first["boxes"][0][1:]
    assert (x1 - x0, y1 - y0) == (10, 10)  # 20 px of the source, in the page's half size
    still = data["vehicles"][-1]
    assert still["path"] is None and still["flags"] == []
    assert data["start"] == min(f.frame for v in verdicts.values() for f in v.flags) / FPS
    reasons = {v["id"]: [f["reason"] for f in v["flags"]] for v in data["vehicles"] if v["flags"]}
    assert reasons == {20: ["wrong_way"], 21: ["off_route"], 22: ["stopped"]}
    assert [r["name"] for r in data["file"]["routes"]] == [r.name for r in model.routes]


def script() -> str:
    text = page.TEMPLATE.read_text(encoding="utf-8")
    return re.search(r"/\* <rule>.*?/\* </rule> \*/", text, re.DOTALL).group(0)


def asked(code: str):
    done = subprocess.run([NODE, "-"], input=(script() + code).encode(), capture_output=True,
                          check=True)
    return json.loads(done.stdout)


def edited(data: dict, **changes) -> tuple[dict, dict, dict]:
    """The page's own answer after some edits: vehicles per route, what is flagged, the file."""
    return asked(f"""
const D={json.dumps(data)}, w=work(D,{json.dumps({**NOTHING, **changes})});
console.log(JSON.stringify([Object.fromEntries(w.groups.map(g=>[g.file,g.cars.map(c=>c.id)])),
  Object.fromEntries([...w.fits].filter(([,f])=>f.reason).map(([id,f])=>[id,f.reason])),
  fileOf(D,w)]));""")


def by_program(file: dict, tracks, left_out=()) -> tuple[dict, dict]:
    """The same from a run with the edited file."""
    model = logic.model_from_dict(json.loads(json.dumps(file)), 400, 400, FPS)
    names = [model.routes[group[0]].name for group in logic.route_groups(model.routes)]
    on, flagged = {name: [] for name in names}, {}
    for track in tracks[:-1]:
        if track.track_id in left_out:
            continue
        verdict = logic.judge(track, model)
        if verdict.fit.route is not None:
            on[model.routes[verdict.fit.route].name].append(track.track_id)
        if verdict.flags:
            flagged[str(track.track_id)] = verdict.flags[0].reason
    return on, flagged


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_page_judges_a_path_exactly_as_the_program(junction):
    model, tracks, verdicts, data = junction
    found = asked(f"""
const D={json.dumps(data)};
console.log(JSON.stringify(D.vehicles.filter(c=>c.path).map(c=>{{
  const f=judge(c,D.file.routes,D.file.settings);
  return [c.id,f.route,f.score,f.on,f.reason]; }})));""")
    for number, route, score, candidates, reason in found:
        fit, flags = verdicts[number].fit, verdicts[number].flags
        assert (route, candidates) == (fit.route, fit.candidates)
        assert score == pytest.approx(fit.score, rel=1e-9)
        assert reason == (flags[0].reason if flags else "")


@pytest.mark.skipif(NODE is None, reason="node is not installed")
@pytest.mark.parametrize("changes, routes, flagged", [
    ({}, {"A", "B"}, {"20", "21", "22"}),
    ({"names": {"A": "Main road"}}, {"Main road", "B"}, {"20", "21", "22"}),
    ({"into": {"B": "A"}}, {"A"}, {"20", "21", "22"}),
    ({"out": {"B": True}}, {"A"}, {"10", "11", "12", "20", "21", "22"}),
    ({"normal": {"21": "C"}}, {"A", "B", "C"}, {"20", "22"}),
    ({"normal": {"20": "C"}, "names": {"v20": "Way back"}, "into": {"B": "v20"}},
     {"A", "Way back"}, {"21", "22"}),
    ({"answers": {"21": "error"}}, {"A", "B"}, {"20", "22"}),
])
def test_edited_routes_give_the_same_result_in_the_program(junction, changes, routes, flagged):
    _, tracks, _, data = junction
    on, wrong, file = edited(data, **changes)
    assert set(on) == routes and set(wrong) == flagged
    left_out = {int(k) for k, v in changes.get("answers", {}).items() if v == "error"}
    assert by_program(file, tracks, left_out) == (on, wrong)
    assert sum(r["count"] for r in file["routes"]) == sum(map(len, on.values()))


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_a_way_drawn_on_the_picture_finds_the_vehicles_that_took_it(junction):
    *_, data = junction
    found = asked(f"""
const D={json.dumps(data)}, s=D.file.settings, way=[...Array(24)].map((_,i)=>[60+4*i,204]);
const took=w=>D.vehicles.filter(c=>c.path&&apart(w,c.path,s)<=s.threshold).map(c=>c.id);
console.log(JSON.stringify([took(way),took([...way].reverse())]));""")
    assert found == [[0, 1, 2, 3, 10, 11, 12, 22], [20]]


def test_paths_joined_under_one_name_are_one_route():
    model, tracks, _ = scene()
    data = logic.model_to_dict(model)
    for route in data["routes"]:
        route["name"] = "Road"
    joined = logic.model_from_dict(data)
    assert logic.route_groups(joined.routes) == [[0, 1]]
    assert logic.route_groups(model.routes) == [[0], [1]]
    start = logic.Track(1, tracks[0].frames[:25], tracks[0].points[:25])  # both begin like this
    assert logic.live_route(start, model.routes, SETTINGS) is None
    assert logic.live_route(start, joined.routes, SETTINGS) is not None


def test_a_run_writes_the_editor_and_reads_joined_routes(tmp_path: Path):
    source = tmp_path / "road.mp4"
    write_video(source, backwards_last=True)
    config = e2e_config(tmp_path, source, "learn")
    config.page = page.RoutesPage(title="Test road", fps=10)
    project = pipeline.PathPatternsPipeline(config)
    project.detect(source)
    result = run_pipeline(project, source, config.output_dir)
    out = result.extras["route editor"]
    data = page_data(out)
    assert out.name == "road_editor.html" and data["title"] == "Test road" and data["learned"]
    assert [v["id"] for v in data["vehicles"]] == [r["object"] for r in project.trajectory_rows()]
    assert [f["reason"] for v in data["vehicles"] for f in v["flags"]] == ["wrong_way"]
    assert all(v["picture"] and v["boxes"] for v in data["vehicles"])
    assert data["parts"] == [[0, FRAMES / FPS, 0]]

    file = json.loads(result.extras["routes"].read_text(encoding="utf-8"))
    back = {**file["routes"][0], "path": file["routes"][0]["path"][::-1]}
    file["routes"].append(back)  # both directions, joined under one name
    config.output_dir = tmp_path / "score"
    scorer = pipeline.PathPatternsPipeline(config, routes=file)
    result = run_pipeline(scorer, source, config.output_dir)
    assert [(row["route"], row["objects"]) for row in result.table] == [("A", len(COLOURS))]
    assert result.summary["routes"][0]["joined_paths"] == 2
    assert result.summary["unusual"]["total"] == 0
    assert not page_data(result.extras["route editor"])["learned"]


def test_a_video_with_no_vehicle_still_gives_a_page():
    recorder = page.RoutesRecorder(page.RoutesPage(), VideoInfo(320, 240, FPS, None))
    recorder.add(np.zeros((240, 320, 3), np.uint8), 0, [], np.zeros((0, 4)))
    data = recorder.data(learn([]), [], {}, {}, True)
    assert data["vehicles"] == [] and data["file"]["routes"] == [] and data["start"] == 0


def test_the_sample_has_the_page_and_it_can_be_left_out():
    path = PROJECTS_DIR / "path-patterns" / "config.yaml"
    sample = load_config(path, pipeline.PathPatternsConfig)
    assert "CC0" in sample.page.note
    assert load_config(path, pipeline.PathPatternsConfig, {"page": NULL}).page is None
