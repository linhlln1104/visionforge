"""The count sheet of vehicle-counting, from the synthetic road of its other tests."""

from __future__ import annotations

from conftest import PROJECTS_DIR, load_project_module
from test_tally import sheet_data
from test_vehicle_counting import ColourSegmenter, write_synthetic_video

from core.config import NULL, ModelConfig, load_config
from core.runner import run_pipeline
from core.tally import TallyPage

project = load_project_module("vehicle-counting", "pipeline")


def run(tmp_path, page):
    source = tmp_path / "road.mp4"
    write_synthetic_video(source)
    config = project.VehicleCountingConfig(
        source=source, output_dir=tmp_path / "out", model=ModelConfig(backend="fake-colour"),
        line={"start": (1.0, 0.5), "end": (0.0, 0.5)}, page=page)
    segmenter = ColourSegmenter(config.model)
    return run_pipeline(project.VehicleCountingPipeline(config, segmenter=segmenter), source,
                        config.output_dir)


def test_every_crossing_is_on_the_sheet(tmp_path):
    result = run(tmp_path, TallyPage(kinds=["van"], ways={"in": "towards us"}))
    data = sheet_data(result.extras["count sheet"])
    assert result.extras["count sheet"].name == "road_sheet.html"
    counted = [t for t in data["things"] if t["counted"]]
    assert sorted((t["kind"], t["way"]) for t in counted) == [("car", "in"), ("truck", "out")]
    assert len(counted) == result.table[-1]["total"]
    events = {(e["class"], round(e["frame_index"] / 25, 2)) for e in result.summary["events"]}
    assert {(t["kind"], round(t["at"], 2)) for t in counted} == events
    assert data["kinds"][-1] == "van" and data["noun"] == ["vehicle", "vehicles"]
    assert data["fields"] == ["Place"] and data["line"]["ahead"] == [0.0, 1.0]
    assert all(not t["doubt"] for t in counted)


def test_no_section_no_page(tmp_path):
    result = run(tmp_path, None)
    assert "count sheet" not in result.extras
    assert not list((tmp_path / "out").glob("*_sheet.html"))


def test_the_config_of_the_sample():
    path = PROJECTS_DIR / "vehicle-counting" / "config.yaml"
    page = load_config(path, project.VehicleCountingConfig).page
    assert "creativecommons.org" in page.note and page.kinds == ["van", "pickup"]
    assert load_config(path, project.VehicleCountingConfig, {"page": NULL}).page is None
