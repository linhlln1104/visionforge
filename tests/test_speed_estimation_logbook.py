"""The speed log: the records, their doubts and the totals from synthetic tracks of known speed, and
the page written by a run with the fake model of ``test_speed_estimation`` (no weights)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from conftest import REPO_ROOT, load_project_module
from test_finder import page_data
from test_speed_estimation import SYN_FPS, SYN_FRAMES, ColourSegmenter, write_synthetic_video

from core.config import NULL, load_config
from core.logbook import LogbookPage
from core.runner import run_pipeline

logic = load_project_module("speed-estimation", "logic")
pages = load_project_module("speed-estimation", "logbook_page")
project = load_project_module("speed-estimation", "pipeline")

CONFIG = REPO_ROOT / "projects/speed-estimation/config.yaml"
FPS, CAR, TRUCK = 30, 2, 7
NAMES = {CAR: "car", TRUCK: "truck"}
KINDS = [f"{name} {way}" for name in ("car", "truck") for way in ("away", "towards")]
# Seen from above: 10 pixels per metre, the road goes up the picture.
PLANE = logic.RoadPlane([[0, 1000], [100, 1000], [100, 0], [0, 0]], 10, 100)


def measure(tracks: dict[int, tuple[int, list[float]]], limit: float | None = 110
            ) -> logic.SpeedEstimator:
    """``tracks``: id -> class and km/h on each frame; negative = towards the camera."""
    estimator = logic.SpeedEstimator(PLANE, FPS, limit_kmh=limit)
    places = {number: 1000.0 if speeds[0] >= 0 else 0.0 for number, (_, speeds) in tracks.items()}
    for index in range(max((len(speeds) for _, speeds in tracks.values()), default=0)):
        here = [number for number, (_, speeds) in tracks.items() if index < len(speeds)]
        for number in here:
            places[number] -= tracks[number][1][index] / 3.6 / FPS * 10
        estimator.update(index, here, [tracks[number][0] for number in here],
                         np.array([[50, places[number]] for number in here]), [True] * len(here))
    return estimator


def write(tmp_path: Path, estimator, note: str = "", views=None, frames: int = 120) -> dict:
    out = pages.write_page(tmp_path / "a_logbook.html", LogbookPage(title="Log", note=note),
                           estimator, views or {}, tmp_path / "missing.mp4", frames, NAMES,
                           ["car", "truck"], ("away", "towards"))
    return page_data(out)


def test_a_vehicle_is_a_record_with_the_numbers_of_the_program(tmp_path):
    estimator = measure({3: (CAR, [120.0] * 75), 5: (TRUCK, [-50.0] * 75), 8: (CAR, [90.0] * 75)})
    data = write(tmp_path, estimator, note="A road.")
    for entry, vehicle in zip(data["entries"], estimator.vehicles(), strict=True):
        assert entry["title"] == f"Vehicle #{vehicle.tracker_id}"
        assert entry["value"] == pytest.approx(vehicle.mean_kmh, abs=1e-5)
        assert entry["start"] == pytest.approx(vehicle.first_frame / FPS, abs=0.001)
        assert entry["end"] == pytest.approx(vehicle.last_frame / FPS, abs=0.001)
        assert entry["start"] <= entry["at"] <= entry["end"] and not entry["doubt"]
    fast, truck, slow = data["entries"]
    assert [e["result"] for e in data["entries"]] == ["car away", "truck towards", "car away"]
    assert fast["facts"]["Above 110 km/h"] == "by 10.0 km/h" and len(truck["facts"]) == 3
    assert slow["facts"] == {"Median": "90.0 km/h", "Along the way": "90.0 to 90.0 km/h",
                             "Measured over": "53.3 m in 2.1 s"}
    assert data["note"] == f"{pages.CAVEAT} A road."
    assert not data["value"]["fixable"], "nobody can read a speed off a picture"


def test_the_means_follow_a_correction_and_every_vehicle_is_a_dot_of_its_own(tmp_path):
    data = write(tmp_path, measure({1: (CAR, [120.0] * 75), 2: (TRUCK, [-50.0] * 75),
                                    3: (CAR, [111.0] * 75)}))
    totals = [(total["label"], total["how"], total["result"]) for total in data["totals"]]
    assert totals[:4] == [("Vehicles measured", "count", ""),
                          ("Car away, mean", "mean", "car away"),
                          ("Truck towards, mean", "mean", "truck towards"), ("Fastest", "max", "")]
    assert data["totals"][-1] == {"label": "Above 110 km/h", "how": "above", "result": "",
                                  "fixed": "", "limit": 110}
    assert [result["name"] for result in data["results"]] == KINDS
    (away, towards), = data["charts"]
    assert away["marks"] == [[110, "Threshold 110"]] and not towards["marks"]
    speeds, breaks = away["points"][::2], away["points"][1::2]
    assert sorted(v for _, v in speeds) == pytest.approx([111, 120], abs=0.001)
    assert breaks == [[t, None] for t, _ in speeds], "no line from one vehicle to the next"
    assert towards["points"][0][1] == pytest.approx(50, abs=0.001) and len(towards["points"]) == 2


CLOSE = "too close to the threshold of 110 km/h to say on which side it is"


@pytest.mark.parametrize(("speeds", "doubt"), [
    ([90.0] * 75, ""),
    ([113.0] * 75, CLOSE),
    ([107.0] * 75, CLOSE),
    ([114.0] * 75, ""),
    ([90.0] * 40, "measured for only 1.0 s"),
    ([50.0] * 60 + [5.0] * 60, "reads from 5 to 50 km/h along the way: look whether something "
                               "covered its wheels"),
])
def test_doubts_come_from_the_measurement(tmp_path, speeds, doubt):
    (entry,) = write(tmp_path, measure({1: (CAR, speeds)}))["entries"]
    assert entry["doubt"] == doubt


def test_without_a_threshold_nothing_is_said_about_one(tmp_path):
    data = write(tmp_path, measure({1: (CAR, [110.0] * 75)}, limit=None))
    (entry,), ((curve,),) = data["entries"], data["charts"]
    assert not entry["doubt"] and not curve["marks"]
    assert [total["label"] for total in data["totals"]] == ["Vehicles measured", "Car away, mean",
                                                            "Fastest"]


def test_nothing_measured_is_an_empty_log(tmp_path):
    data = write(tmp_path, measure({1: (CAR, [90.0] * 12)}))  # too short for a speed
    assert data["entries"] == data["charts"] == []
    assert data["note"] == pages.CAVEAT
    assert [total["how"] for total in data["totals"]] == ["count", "max", "above"]


def test_the_largest_view_of_a_vehicle_is_kept_and_packed_once_it_is_gone():
    views = pages.Views(patience=5)
    frames = [np.full((90, 160, 3), 10 * index, np.uint8) for index in range(20)]
    for index, frame in enumerate(frames):
        size = {0: 20, 1: 40, 2: 30}.get(index)
        boxes = np.array([[10, 10, 10 + size, 10 + size]] if size else []).reshape(-1, 4)
        views.add(index, frame, [7] if size else [], boxes)
    view = views.views[7]
    assert view.index == 1 and view.box == (10, 10, 50, 50) and isinstance(view.image, bytes)
    assert view.frame().shape == (90, 160, 3) and abs(int(view.frame().mean()) - 10) <= 2
    assert not views._seen
    views.add(20, frames[3], [7], np.array([[0, 0, 60, 60]]))  # back again, and nearer
    assert views.views[7].index == 20


def test_the_close_up_stays_inside_the_picture():
    frame = np.zeros((720, 1280, 3), np.uint8)
    for box in ((0, 0, 30, 20), (1200, 600, 1279, 719), (100, 100, 1200, 700)):
        height, width = pages.close_up(frame, box).shape[:2]
        assert height >= 100 and width / height == pytest.approx(1.6, abs=0.03)


def run(tmp_path: Path, **overrides):
    source = tmp_path / "synthetic.mp4"
    write_synthetic_video(source)
    config = load_config(CONFIG, project.SpeedEstimationConfig, {
        "source": str(source), "output_dir": str(tmp_path / "out"), "measure_zone": NULL,
        "calibration.points": [[40, 200], [280, 200], [280, 40], [40, 40]],
        "calibration.units": "pixel", "calibration.width_m": 12, "calibration.length_m": 8,
        "speed.limit_kmh": 15, "speed.skip_frames": 3, "speed.min_track_frames": 10, **overrides})
    pipeline = project.SpeedEstimationPipeline(config, segmenter=ColourSegmenter())
    return run_pipeline(pipeline, source, config.output_dir)


def test_a_run_writes_the_log_with_pictures_and_the_numbers_of_the_table(tmp_path):
    result = run(tmp_path)
    path = result.extras["logbook"]
    assert path.name == "synthetic_logbook.html"
    text = path.read_text(encoding="utf-8")
    assert 'id="clip-0"' in text and "\r" not in text
    data = page_data(path)
    assert data["length"] == pytest.approx(SYN_FRAMES / SYN_FPS, abs=0.001)
    assert "Kathinka Engels" in data["note"] and data["note"].startswith(pages.CAVEAT)
    with result.extras["vehicles"].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    for entry, row in zip(data["entries"], rows, strict=True):
        assert entry["id"] == f"v{row['tracker_id']}"
        assert entry["result"] == f"{row['class']} {row['direction']}"
        assert entry["value"] == pytest.approx(float(row["mean_kmh"]), abs=0.051)
        assert entry["start"] == pytest.approx(float(row["first_time_s"]), abs=0.006)
        assert [caption for caption, _ in entry["pictures"]] == [
            "The vehicle", "Its way, a dot each half second"]
        assert entry["clip"] == 0
    limit = data["totals"][-1]["limit"]
    assert sum(entry["value"] > limit for entry in data["entries"]) == 1
    assert result.summary["over_limit"] == 1


def test_without_the_page_section_no_log_is_written(tmp_path):
    result = run(tmp_path, page=NULL)
    assert set(result.extras) == {"vehicles"}
    assert not list((tmp_path / "out").glob("*.html"))


@pytest.mark.parametrize(("arguments", "note"), [
    ([], "Kathinka Engels"),
    (["--source", "mine.mp4"], ""),
    (["--source", "mine.mp4", "--set", "page.note=My road"], "My road"),
    (["--source", "mine.mp4", "--set", "page=null"], None),
])
def test_the_note_about_the_sample_is_only_for_the_sample(monkeypatch, arguments, note):
    command, seen = load_project_module("speed-estimation", "run"), []

    def stop(config):
        seen.append(config.page)
        raise SystemExit

    monkeypatch.setattr(command, "SpeedEstimationPipeline", stop)
    monkeypatch.setattr("sys.argv", ["run.py", *arguments])
    with pytest.raises(SystemExit):
        command.main()
    if note is None:
        assert seen == [None]
    else:
        assert note in seen[0].note and bool(note) == bool(seen[0].note)
