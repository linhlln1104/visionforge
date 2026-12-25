"""The junction log: the records, their doubts and the counts per movement from synthetic tracks,
the pictures of a join, and the page written by a run with the fake model of
``test_turning_counts`` (no weights)."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from conftest import REPO_ROOT, load_project_module
from test_finder import page_data
from test_turning_counts import (
    CENTRE,
    E2E_GATES,
    FPS,
    FRAMES,
    NAMES,
    counter,
    drive,
    path,
    write_synthetic_video,
)

from core.config import NULL, load_config
from core.logbook import LogbookPage
from core.runner import run_pipeline

logic = load_project_module("turning-counts", "logic")
pages = load_project_module("turning-counts", "logbook_page")
project = load_project_module("turning-counts", "pipeline")

CONFIG = REPO_ROOT / "projects/turning-counts/config.yaml"
CLASSES = {2: "car", 7: "truck"}
WEST_TO_EAST = path(((10, 150), (290, 150), 40))
WEST_TO_NORTH = path(((10, 150), CENTRE, 20), (CENTRE, (150, 10), 20))
PAIRS = [f"{a} to {b}" + (" (U-turn)" if a == b else "") for a in NAMES for b in NAMES]


def driven(tracks, starts=None):
    tc = counter()
    drive(tc, tracks, starts)
    return tc


def write(tmp_path: Path, tc, frames: int = 200, views=None, note: str = "") -> dict:
    """The page of a recording that goes on after the last vehicle has gone."""
    results = tc.results(frames - 1, 5)
    out = pages.write_page(tmp_path / "a_logbook.html", LogbookPage(title="Log", note=note), tc,
                           results, views or pages.Views(30), tmp_path / "missing.mp4", frames,
                           CLASSES)
    return page_data(out)


def follow(tracks, starts=None, size: int = 20):
    """Drive the tracks frame by frame as the pipeline does, keeping the pictures."""
    tc, views, starts = counter(), pages.Views(30), starts or {}
    for index in range(80):
        here = {number: points[index - starts.get(number, 0)] for number, points in tracks.items()
                if 0 <= index - starts.get(number, 0) < len(points)}
        vehicles = tc.update(index, list(here), [2] * len(here),
                             np.array(list(here.values())).reshape(-1, 2))
        boxes = np.array([[x - size, y - size, x + size, y] for x, y in here.values()])
        views.add(index, np.full((300, 300, 3), index, np.uint8), vehicles, list(here),
                  boxes.reshape(-1, 4))
    return tc, views


def test_a_vehicle_is_a_record_with_its_movement_and_its_time_inside(tmp_path):
    tc = driven({1: WEST_TO_EAST, 2: WEST_TO_NORTH}, starts={2: 5})
    data = write(tmp_path, tc, note="A junction.")
    assert [entry["result"] for entry in data["entries"]] == ["west to east", "west to north"]
    for entry, (vehicle, movement) in zip(data["entries"], tc.results(), strict=True):
        assert entry["title"] == f"Vehicle #{vehicle.vehicle_id}" and not entry["doubt"]
        assert entry["start"] == pytest.approx(movement.entry_frame / tc.fps, abs=0.001)
        assert entry["end"] == pytest.approx(movement.exit_frame / tc.fps, abs=0.001)
        assert set(entry["facts"]) == {"Class", "In the picture"}
    assert data["note"] == "A junction." and data["addable"] and data["lanes"] == "result"
    totals = [(total["label"], total["how"], total["result"]) for total in data["totals"]]
    assert totals == [("Movements", "count", ""), ("West to east", "count", "west to east"),
                      ("West to north", "count", "west to north"),
                      ("In the junction, mean", "mean_time", "")]
    names = {result["name"]: result for result in data["results"]}
    assert list(names)[:16] == PAIRS and all(names[name]["counts"] for name in PAIRS)
    assert not any(names[name]["counts"] for name in pages.UNFINISHED.values())
    assert max(map(len, pages.UNFINISHED.values())) <= 12, "the chart cuts longer row labels"


@pytest.mark.parametrize(("points", "frames", "result", "doubt", "waits"), [
    (path(((10, 150), CENTRE, 25)), 200, "exit unseen",
     "came in from west, then lost: where did it go, or is it a piece of another vehicle?", True),
    (path((CENTRE, (290, 150), 25)), 200, "entry unseen",
     "left to east, but nobody saw it come in: from where?", True),
    (path(((120, 150), (180, 150), 25)), 200, "no arm seen",
     "only seen between the arms: where did it come from, and where did it go?", True),
    (path(((10, 150), CENTRE, 25)), 26, "still inside", "", False),
])
def test_a_vehicle_without_a_movement_is_not_counted_until_somebody_says(
        tmp_path, points, frames, result, doubt, waits):
    data = write(tmp_path, driven({1: points}), frames)
    (entry,) = data["entries"]
    assert (entry["result"], entry["doubt"]) == (result, doubt)
    assert entry["end"] > entry["start"]
    kind = next(r for r in data["results"] if r["name"] == result)
    assert kind["open"] is waits and kind["counts"] is False
    assert [total["label"] for total in data["totals"]] == ["Movements", "In the junction, mean"]


def test_a_u_turn_has_its_own_name(tmp_path):
    there, back = path(((10, 130), (200, 130), 40)), path(((200, 170), (10, 170), 40))
    (entry,) = write(tmp_path, driven({1: there + back}))["entries"]
    assert entry["result"] == "west to west (U-turn)"


def test_a_join_is_doubted_and_shown_from_both_sides(tmp_path):
    first, second = WEST_TO_EAST[:20], WEST_TO_EAST[26:]
    tc, views = follow({1: first, 9: second}, starts={9: 26})
    assert tc.links == [(1, 9)]
    ((number, (join,)),) = views.joins.items()
    assert number == 1 and (join.before.index, join.after.index, join.gap) == (19, 26, 7)
    assert isinstance(join.before.image, bytes) and isinstance(join.after.image, bytes)
    (entry,) = write(tmp_path, tc, views=views)["entries"]
    gap = f"{7 / tc.fps:.1f} s"
    assert entry["result"] == "west to east"
    assert entry["doubt"] == f"2 tracks joined over a gap of {gap}: is it the same vehicle?"
    assert entry["facts"]["Tracks joined"] == "#1, #9"
    assert [caption for caption, _ in entry["pictures"]] == ["The vehicle", "Its way",
                                                             "Before and after the gap"]


def test_two_vehicles_are_no_join_and_the_best_view_is_not_cut_by_the_edge():
    tc, views = follow({1: WEST_TO_EAST, 2: WEST_TO_NORTH})
    assert not tc.links and not views.joins
    best = views.best[1]
    assert best.box[0] > 2 and best.box[2] < 297, "the box at the edge shows half a vehicle"
    assert isinstance(best.image, bytes) and not views._last, "both are gone"


def test_the_curve_counts_who_is_between_two_arms(tmp_path):
    tc = driven({1: WEST_TO_EAST, 2: WEST_TO_EAST, 3: path(((10, 150), CENTRE, 25))},
                starts={2: 10, 3: 60})
    data = write(tmp_path, tc)
    ((curve,),) = data["charts"]
    points = curve["points"]
    assert points[0] == [0, 0] and points[-1][1] == 0
    assert max(count for _, count in points) == 2
    assert [t for t, _ in points] == sorted(t for t, _ in points)
    spans = [(entry["start"], entry["end"]) for entry in data["entries"][:2]]
    assert {t for t, _ in points} >= {t for span in spans for t in span}


def test_an_empty_road_is_an_empty_log(tmp_path):
    data = write(tmp_path, counter())
    assert data["entries"] == [] and data["note"] == ""
    assert data["charts"][0][0]["points"] == [[0, 0], [pytest.approx(200 / counter().fps, abs=.001),
                                                       0]]


def run(tmp_path: Path, **overrides):
    source = tmp_path / "junction.mp4"
    write_synthetic_video(source)
    config = load_config(CONFIG, project.TurningCountsConfig, {
        "source": str(source), "output_dir": str(tmp_path / "out"), "gates": E2E_GATES,
        "model.backend": "fake-turning", **overrides})
    return run_pipeline(project.TurningCountsPipeline(config), source, config.output_dir)


def test_a_run_writes_the_log_with_pictures_and_the_counts_of_the_matrix(tmp_path):
    result = run(tmp_path)
    page = result.extras["logbook"]
    assert page.name == "junction_logbook.html"
    text = page.read_text(encoding="utf-8")
    assert 'id="clip-0"' in text and "\r" not in text
    data = page_data(page)
    assert data["length"] == pytest.approx(FRAMES / FPS, abs=0.001) and "ManuelB701" in data["note"]
    found = Counter(entry["result"] for entry in data["entries"])
    counts = {f"{row['origin']} to {row['destination']}": row["count"]
              for row in result.table if row["count"]}
    assert counts == {"west to east": 1, "east to south": 1}
    assert found == {**counts, "exit unseen": 1}
    with result.extras["vehicles"].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for entry, row in zip(data["entries"], rows, strict=True):
        assert entry["id"] == f"v{row['vehicle']}" and entry["facts"]["Class"] == row["class"]
        assert len(entry["pictures"]) == 2 and entry["clip"] == 0
        if row["status"] == "complete":
            assert entry["end"] - entry["start"] == pytest.approx(float(row["seconds_inside"]),
                                                                  abs=0.006)


def test_without_the_page_section_no_log_is_written(tmp_path):
    result = run(tmp_path, page=NULL)
    assert set(result.extras) == {"vehicles"}
    assert not list((tmp_path / "out").glob("*.html"))


@pytest.mark.parametrize(("arguments", "note"), [
    ([], "ManuelB701"),
    (["--source", "mine.mp4"], ""),
    (["--source", "mine.mp4", "--set", "page.note=My junction"], "My junction"),
    (["--source", "mine.mp4", "--set", "page=null"], None),
])
def test_the_note_about_the_sample_is_only_for_the_sample(monkeypatch, arguments, note):
    command, seen = load_project_module("turning-counts", "run"), []

    def stop(config):
        seen.append(config.page)
        raise SystemExit

    monkeypatch.setattr(command, "TurningCountsPipeline", stop)
    monkeypatch.setattr("sys.argv", ["run.py", *arguments])
    with pytest.raises(SystemExit):
        command.main()
    if note is None:
        assert seen == [None]
    else:
        assert note in seen[0].note and bool(note) == bool(seen[0].note)
