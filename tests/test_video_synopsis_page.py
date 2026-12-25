"""The review page of video-synopsis without a model: every tracked vehicle with its real time, the
composite without burnt-in labels, the original beside it, and no page without a composite."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import PROJECTS_DIR
from test_video_synopsis import movie, p, setup

from core.config import NULL, load_config
from core.runner import run_pipeline
from core.video import VideoInfo, VideoWriter, read_frame, video_info


def script_data(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    line = next(line for line in text.splitlines() if line.startswith("const DATA="))
    data, end = json.JSONDecoder().raw_decode(line[len("const DATA="):])
    data["clip"] = line[len("const DATA=") + end:].split('CLIP="')[1].split('"')[0]
    return data


def video(tmp_path: Path, name: str, code: str) -> Path:
    path = tmp_path / name
    path.write_bytes(base64.b64decode(code))
    return path


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("synopsis")
    result = run_pipeline(setup(), movie(tmp_path), tmp_path / "out")
    return tmp_path, result, script_data(result.extras["review page"])


def test_the_page_lists_the_vehicles_of_the_table_with_their_real_times(run):
    _, result, data = run
    assert result.extras["review page"].name == "test_synopsis.html"
    assert len(data["vehicles"]) == len(result.table) == 2
    for vehicle, row in zip(data["vehicles"], result.table, strict=True):
        assert (vehicle["id"], vehicle["from"], vehicle["to"], vehicle["offset"]) == (
            row["vehicle"], row["first_seen_s"], row["last_seen_s"], row["offset_frames"])
        assert (vehicle["origin"], vehicle["destination"]) == ("west", "east")
        assert [place[0] for place in vehicle["places"]] == list(
            range(row["first_frame"], row["last_frame"] + 1))
        assert vehicle["picture"]
    assert data["length"] == 8.8 and data["parts"] == [
        [0, result.summary["replay_frames"] / 10, 0]]


def test_both_videos_show_a_vehicle_where_the_page_says_it_is(run):
    tmp_path, result, data = run
    composite = video(tmp_path, "composite.mp4", data["clip"])
    original = video(tmp_path, "original.mp4", data["original"])
    assert video_info(composite).total_frames == result.summary["replay_frames"]
    assert video_info(original).total_frames == 88
    for vehicle in data["vehicles"]:
        source, x0, y0, x1, y1, _ = vehicle["places"][10]
        for path, index in ((composite, source - vehicle["offset"]), (original, source)):
            red = read_frame(path, index)[:, :, 2] > 120
            assert red[y0 + 3:y1 - 3, x0 + 3:x1 - 3].mean() > 0.95
    # no labels, bars or lines: apart from the vehicles the page's composite is the empty road
    frame = read_frame(composite, 5)
    for vehicle in data["vehicles"]:
        for source, x0, y0, x1, y1, _ in vehicle["places"]:
            if source - vehicle["offset"] == 5:
                frame[max(0, y0 - 6):y1 + 6, max(0, x0 - 6):x1 + 6] = 0
    assert frame.max() < 40


def test_an_unfinished_vehicle_is_kept_for_the_not_shown_list(tmp_path):
    """The first vehicle crosses, the second one stops half way until the end."""
    source = tmp_path / "road.mp4"
    with VideoWriter(source, fps=10) as writer:
        for i in range(88):
            frame = np.zeros((180, 320, 3), np.uint8)
            x = 7 + 9 * (i - 6) if i < 44 else 7 + 9 * min(i - 50, 15)
            if 6 <= i < 38 or i >= 50:
                cv2.rectangle(frame, (x, 75), (x + 27, 99), (0, 0, 255), -1)
            writer.write(frame)
    result = run_pipeline(setup(), source, tmp_path / "out")
    shown, left = script_data(result.extras["review page"])["vehicles"]
    assert shown["status"] == "complete" and shown["offset"] is not None
    assert left["status"] == "in_progress" and left["offset"] is None
    assert left["picture"] and len(left["places"]) == left["seen"]


def test_no_page_without_a_composite_or_without_the_section(tmp_path):
    source = movie(tmp_path)
    short = run_pipeline(setup(), source, tmp_path / "short", max_frames=16)
    assert short.summary["mode"] == "original" and set(short.extras) == {"frame index"}
    off = run_pipeline(setup(page=NULL), source, tmp_path / "off")
    assert off.summary["mode"] == "composite" and set(off.extras) == {"frame index"}


def test_large_videos_go_next_to_the_page(tmp_path):
    result = run_pipeline(setup(**{"page.embed_mb": 0}), movie(tmp_path), tmp_path / "out")
    data = script_data(result.extras["review page"])
    assert data["original"] == "file:test_synopsis_original.mp4"
    assert data["clip"] == "file:test_synopsis.mp4"
    assert result.extras["review page original"].is_file()
    assert result.extras["review page video"].is_file()


def test_a_whole_vehicle_is_the_picture_and_a_hidden_one_only_if_there_is_no_other():
    page = p.SynopsisRecorder(p.SynopsisPage(), VideoInfo(320, 180, 10, 10))

    def view(value, size, partial=""):
        return p.Patch(0, 40, 40, np.full((size, size, 3), value, np.uint8),
                       np.ones((size, size), np.uint8), partial)

    page.keep({1: [view(200, 20), view(90, 30, "mask_gap")], 2: [view(90, 30, "mask_gap")],
               3: []}, [1, 2, 3])
    shade = {key: cv2.imdecode(np.frombuffer(base64.b64decode(code), np.uint8), 0).mean()
             for key, code in page.pictures.items()}
    assert shade == {1: pytest.approx(200, abs=3), 2: pytest.approx(90, abs=3)}
    assert page.places[3] == []


def test_the_sample_names_its_source_and_says_what_a_composite_is():
    config = load_config(PROJECTS_DIR / "video-synopsis" / "config.yaml", p.SynopsisConfig)
    assert "CC0" in config.page.note and "different moments" in config.page.note
    template = (PROJECTS_DIR / "video-synopsis" / "synopsis.html").read_text(encoding="utf-8")
    assert "Composite: these vehicles were not here together" in template
