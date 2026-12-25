"""The clerk's page of document-capture, from drawn pages and without weights."""

import base64
import json
import sys

import cv2
import numpy as np
import pytest
from conftest import load_project_module

from core.config import load_config
from core.paths import REPO_ROOT
from core.runner import run_pipeline
from core.video import VideoWriter

logic = load_project_module("document-capture")
case_page = load_project_module("document-capture", "case_page")
pipeline = load_project_module("document-capture", "pipeline")
runner = load_project_module("document-capture", "run")
CORNERS = np.float32([[270, 60], [689, 60], [689, 653], [270, 653]])


def page_data(path):
    line = next(line for line in path.read_text(encoding="utf-8").splitlines()
                if '"sheets"' in line and '"key"' in line)
    return json.JSONDecoder().raw_decode(line[line.index("{"):])[0]


def scene(desk=45):
    frame = np.full((720, 960, 3), desk, np.uint8)
    cv2.rectangle(frame, (270, 60), (689, 653), (220, 220, 220), -1)
    for y in range(119, 620, 30):
        cv2.putText(frame, "VisionForge  284", (315, y), 0, 1, (12, 12, 12), 2, cv2.LINE_AA)
    return frame


def record(path, frames, fps=10):
    with VideoWriter(path, fps=fps, crf=16) as writer:
        for frame in frames:
            writer.write(frame)
    return path


def run(tmp_path, frames, **page):
    video = record(tmp_path / "input.mp4", frames)
    config = pipeline.DocumentConfig(source=video, output_dir=tmp_path / "out",
                                     page=page)
    return run_pipeline(pipeline.DocumentCapturePipeline(config), video, config.output_dir)


def decoded(text, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.frombuffer(base64.b64decode(text), np.uint8), flags)


def test_the_page_shows_the_saved_picture_and_the_measurements_of_every_frame(tmp_path):
    result = run(tmp_path, [scene(level) for level in (80, 76, 72, 74, 78, 76, 74, 72)],
                 title="One page", others=2, apart_s=0.2)
    data, summary = page_data(result.extras["page"]), result.summary
    assert result.extras["page"].name == "input_case.html"
    assert data["chosen"] == summary["frame"] and data["title"] == "One page"
    assert len(data["state"]) == len(data["quad"]) == len(data["sharpness"]) == 8
    names = [data["states"][i] for i in data["state"]]
    assert names.count("candidate") == summary["candidates"]
    chosen, *others = data["sheets"]
    assert chosen["frame"] == summary["frame"] and len(others) == 2
    margin, (width, height) = data["margin"], data["size"]
    wide = decoded(chosen["png"])
    inner = wide[margin:margin + height, margin:margin + width]
    np.testing.assert_array_equal(inner, cv2.imread(str(result.extras["result"])))
    assert wide[margin // 2, :].max() < 110  # the table around it stays in the picture
    assert len(chosen["sides"]) == 4 and min(chosen["sides"]) >= data["limits"]["edge"]
    assert chosen["spots"] and all(0 < x < width and 0 < y < height for x, y in chosen["spots"])


def test_other_frames_passed_and_lie_apart():
    def reading(rank):
        return logic.Observation(CORNERS, 4.5, rank, "clear")

    ranks = [0.1, 0.5, 0.9, 0.8, 0.7, 0.2, 0.6, 0.1]
    observations = [reading(rank) for rank in ranks]
    decision = logic.decide(observations)
    times = [i / 10 for i in range(8)]
    assert decision.chosen == 2
    picked = case_page.offers(observations, decision, times, 3, 0.2)
    assert picked == [2, 4, 6]  # 3 is right beside the chosen one, 0 and 7 are at the ends
    assert case_page.offers(observations, decision, times, 1, 0.2) == [2, 4]
    assert case_page.offers(observations, decision, times, 0, 0.2) == [2]


def test_a_recording_without_a_good_frame_offers_no_page_to_approve(tmp_path):
    result = run(tmp_path, [np.full((720, 960, 3), 128, np.uint8)] * 4)
    data = page_data(result.extras["page"])
    assert result.summary["status"] == "retake"
    assert data["chosen"] is None and data["sheets"] == []
    assert data["states"] == ["no_outline"] and data["quad"] == [None] * 4


def test_the_share_of_each_side_is_the_one_the_choice_uses():
    frame = scene()
    frame[653:, 270:480] = 220  # half of the lower edge has no colour step any more
    sides = logic.side_support(frame, CORNERS)
    assert sides.min() == logic.edge_support(frame, CORNERS)
    assert int(sides.argmin()) == 2 and sides[[0, 1, 3]].min() == 1


def test_no_page_section_writes_no_page(tmp_path):
    video = record(tmp_path / "input.mp4", [scene()] * 3)
    config = pipeline.DocumentConfig(source=video, output_dir=tmp_path)
    result = run_pipeline(pipeline.DocumentCapturePipeline(config), video, tmp_path)
    assert "page" not in result.extras and not list(tmp_path.glob("*.html"))


@pytest.mark.parametrize("flags, title, note", [
    ([], "Magazine page on a table", "CC BY 4.0"),
    (["--source", "OWN"], "", ""),
    (["--source", "OWN", "--set", "page.title=Claim 17"], "Claim 17", ""),
    (["--source", "OWN", "--set", "page=null"], None, None),
])
def test_own_recordings_do_not_carry_the_words_of_the_sample(tmp_path, monkeypatch, flags, title,
                                                             note):
    seen = []

    class Stop(Exception):
        pass

    def stop(pipe, *args, **kwargs):
        seen.append(pipe.config.page)
        raise Stop

    own = record(tmp_path / "own.mp4", [scene()] * 3)
    monkeypatch.setattr(runner, "run_pipeline", stop)
    monkeypatch.setattr(sys, "argv", ["run.py", *(str(own) if f == "OWN" else f for f in flags)])
    with pytest.raises(Stop):
        runner.main()
    if title is None:
        assert seen == [None]
    else:
        assert seen[0].title == title and (note in seen[0].note if note else not seen[0].note)


def test_the_sample_config_has_the_page():
    config = load_config(REPO_ROOT / "projects" / "document-capture" / "config.yaml",
                         pipeline.DocumentConfig)
    assert config.page.others == 5 and "zenodo.org/records/1230218" in config.page.note
