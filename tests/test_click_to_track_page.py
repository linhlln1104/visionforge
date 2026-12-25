"""The mask check of click-to-track with a scripted model: a record per object, the places the
program flagged, and corrections that come back as the lines the project takes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from conftest import PROJECTS_DIR, load_project_module

from core.config import load_config
from core.runner import run_pipeline
from core.video import VideoWriter

logic = load_project_module("click-to-track", "logic")
review = load_project_module("click-to-track", "review_page")
project = load_project_module("click-to-track", "pipeline")

FPS, FRAMES, WH = 10, 40, (160, 120)


class Scripted:
    """Squares at known places: object 1 is hidden on frames 10 to 14 and comes back elsewhere,
    object 2 jumps on frame 30, object 3 never moves."""

    device = "cpu"

    def start(self, objects, num_frames) -> None:
        self.count, self.objects = 0, len(objects)

    def step(self, frame, corrections=()):
        n, self.count = self.count, self.count + 1
        places = [None if 10 <= n <= 14 else (20 + 2 * n, 30), (40, 90) if n < 30 else (110, 90),
                  (140, 20)][:self.objects]
        masks = np.zeros((len(places), *frame.shape[:2]), bool)
        for mask, place in zip(masks, places, strict=True):
            if place:
                mask[place[1] - 8:place[1] + 8, place[0] - 8:place[0] + 8] = True
        return masks


@pytest.fixture(scope="module")
def film(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("click") / "pond.mp4"
    with VideoWriter(path, fps=FPS) as writer:
        for _ in range(FRAMES):
            writer.write(np.full((WH[1], WH[0], 3), 90, np.uint8))
    return path


def page_data(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    line = next(line for line in text.splitlines() if line.startswith("const D="))
    return json.JSONDecoder().raw_decode(line[line.index("{"):])[0]


BOXES = [[12, 22, 28, 38], [32, 82, 48, 98], [132, 12, 148, 28]]


def run(film: Path, out: Path, count: int = 2, **changes):
    config = project.ClickToTrackConfig(**{
        "source": film, "output_dir": out, "page": {"title": "Masks"},
        "objects": {"units": "pixel", "boxes": BOXES[:count], "names": ["left", "right"][:count]},
        **changes})
    pipeline = project.ClickToTrackPipeline(config, model=Scripted())
    return run_pipeline(pipeline, film, out), pipeline


def test_every_object_has_a_record_that_agrees_with_the_table(film, tmp_path):
    result, _ = run(film, tmp_path)
    data = page_data(result.extras["page"])
    assert [group["name"] for group in data["groups"]] == ["left", "right"]
    for group, row in zip(data["groups"], result.table, strict=True):
        assert group["facts"]["Seen on"] == row["visible"].replace("/", " of ") + " frames"
        assert group["facts"]["Usual size"] == f"{row['median_area_px']:,} px"
        assert group["facts"]["Path"] == f"{row['path_px']:,} px"
        assert group["pictures"]
    assert data["groups"][0]["facts"]["Lost"] == "1 time, 0.50 s"
    assert data["groups"][1]["facts"]["Lost"] == "never"
    values = [value for _, value in data["curves"][0]["points"]]
    assert values[10:15] == [None] * 5 and values.count(None) == 5 and values[0] == 256


def test_flags_of_one_object_close_in_time_are_one_place(film, tmp_path):
    data = page_data(run(film, tmp_path)[0].extras["page"])
    lost, jump = data["stretches"]
    assert (lost["first"], lost["last"], lost["group"], lost["title"]) == (10, 15, "1", "Place 1")
    assert lost["doubt"].startswith("lost for 0.5 s; back 12 px from where it was")
    assert "(frame" not in lost["doubt"] and lost["at"] == 10
    assert [label for _, label in lost["moments"]] == ["lost", "back"]
    # From where it was last seen to where it came back.
    assert [entry[0] for entry in lost["where"]] == [9, 15]
    assert (jump["first"], jump["last"], jump["group"]) == (29, 30, "2")
    assert jump["doubt"] == "the mask moved 70 px in one frame"


def test_an_object_lost_until_the_end_and_one_never_seen(film, tmp_path):
    log = logic.ObjectLog(1)
    for frame in range(20):
        log.update(frame, None)
    log.close()
    (trouble,) = review.troubles(log, FPS)
    assert trouble.reason(FPS) == "lost for 2.0 s, until the end"
    assert review.beside({}, {}, trouble, FPS) == [] and review.telling({}, {}) == []


def test_the_place_is_shown_where_the_object_was_still_whole():
    trouble = review.Trouble(20, 30)
    boxes = {n: (n, 0, n + 10, 10) for n in range(60) if not 20 <= n <= 30}
    areas = {n: 100 for n in boxes} | {18: 40, 19: 5, 31: 12}
    assert [frame for frame, _ in review.beside(boxes, areas, trouble, FPS)] == [17, 32]
    # Small for longer than a second: the nearest box, not one from another time.
    areas |= {n: 5 for n in range(20)}
    assert [frame for frame, _ in review.beside(boxes, areas, trouble, FPS)] == [19, 32]


def test_four_objects_need_two_layers_of_masks(film, tmp_path):
    boxes = [*BOXES, [60, 40, 80, 60]]

    class Four(Scripted):
        def step(self, frame, corrections=()):
            masks = super().step(frame)
            return np.concatenate([masks, masks[:1]])

    config = project.ClickToTrackConfig(source=film, output_dir=tmp_path, page={},
                                        objects={"units": "pixel", "boxes": boxes})
    result = run_pipeline(project.ClickToTrackPipeline(config, model=Four()), film, tmp_path)
    data = page_data(result.extras["page"])
    assert data["layer"]["count"] == 3 and len(data["masks"]["parts"]) == 4
    assert [group["curve"] for group in data["groups"]] == [0, 1, 2, 3]


def test_the_page_gives_lines_the_project_takes(film, tmp_path):
    """A box pulled on the page, written by the recipe, is the same box in the config."""
    correction = {"frame": 25, "object": 2, "box": [102, 82, 118, 98]}
    result, _ = run(film, tmp_path, corrections=[correction])
    data = page_data(result.extras["page"])
    assert data["boxes"] == [{"kind": "correction", "first": 25, "last": 25, "target": "2",
                              "boxes": [[25, 102, 82, 118, 98]], "note": ""}]
    config, command = data["recipes"]
    line = config["line"]
    for key, value in {"frame": 25, "target": 2, "x0": 102, "y0": 82, "x1": 118, "y1": 98}.items():
        line = line.replace("{" + key + "}", str(value))
    assert config["units"] == "pixel"
    assert yaml.safe_load(config["head"] + line)["corrections"] == [correction]
    # Other objects than the default config's: the command has to name them.
    assert command["head"].startswith('python projects/click-to-track/run.py --source "pond.mp4"')
    assert command["head"].count("--box") == 2


def test_corrections_by_points_stay_in_the_config_text(film, tmp_path):
    by_point = {"frame": 20, "object": 1, "include": [[60, 30]]}
    result, pipeline = run(film, tmp_path, corrections=[by_point])
    recipes = page_data(result.extras["page"])["recipes"]
    assert [recipe["title"] for recipe in recipes] == ["For the config"]
    assert yaml.safe_load(recipes[0]["head"])["corrections"] == [by_point]


def test_objects_picked_in_the_app_get_a_command_only(film, tmp_path):
    config = project.ClickToTrackConfig(source=film, output_dir=tmp_path, page={},
                                        objects={"boxes": [[0, 0, 0.5, 0.5]]})
    prompts = [logic.PixelPrompt(box=tuple(BOXES[0]))]
    config.model.imgsz = 1024
    pipeline = project.ClickToTrackPipeline(config, model=Scripted(), prompts=prompts,
                                            corrections=[])
    recipes = page_data(run_pipeline(pipeline, film, tmp_path).extras["page"])["recipes"]
    assert [recipe["title"] for recipe in recipes] == ["For the command line"]
    assert "--box" in recipes[0]["head"] and recipes[0]["head"].endswith("--imgsz 1024")


def test_the_sample_needs_no_flags_for_its_objects():
    config = load_config(PROJECTS_DIR / "click-to-track" / "config.yaml",
                         project.ClickToTrackConfig)
    prompts = [spec.to_pixels("relative", *WH) for spec in config.objects.specs()]
    command = review.recipes(config, prompts, WH, from_app=False)[1]
    assert command.head == "python projects/click-to-track/run.py"
    assert "personal use only" in config.page.note


def test_without_a_page_section_there_is_no_page(film, tmp_path):
    result, _ = run(film, tmp_path, page=None)
    assert "page" not in result.extras and not list(tmp_path.glob("*.html"))
