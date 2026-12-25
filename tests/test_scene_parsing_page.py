"""The street sheet of ``scene-parsing``: exact counts, the label map as runs, jumps to check, and
what is dropped for another video. A fake parser labels a small synthetic street."""

from __future__ import annotations

import base64
import json
import re
import zlib

import numpy as np
import pytest
from conftest import PROJECTS_DIR, load_project_module

from core.config import NULL, load_config
from core.runner import run_pipeline
from core.video import VideoInfo, VideoWriter

NAME = "scene-parsing"
street = load_project_module(NAME, "street_page")
CONFIG = PROJECTS_DIR / NAME / "config.yaml"
WIDTH, HEIGHT, FPS, FRAMES = 320, 240, 20, 50
COUNTED = 215  # rows above the ignored bonnet, whose outline starts in row 215


def page_data(path):
    text = path.read_text(encoding="utf-8")
    line = next(line for line in text.splitlines() if line.startswith("const DATA="))
    return json.JSONDecoder().raw_decode(line[len("const DATA="):])[0]


def unpack(code, kind):
    return np.frombuffer(zlib.decompress(base64.b64decode(code)), kind)


def label_maps(data):
    """The label map of every picture, the way the page rebuilds it."""
    labels = data["labels"]
    kinds, lengths = unpack(labels["kinds"], "u1"), unpack(labels["lengths"], "<u2")
    width, height = labels["size"]
    ends = np.cumsum(unpack(labels["runs"], "<u4"))
    return [np.repeat(kinds[end - count:end], lengths[end - count:end]).reshape(height, width)
            for count, end in zip(unpack(labels["runs"], "<u4"), ends, strict=True)]


class Parser:
    """Sky above, road below, and a green band of ``30 + index`` rows. In frame 30 everything
    green is called a car, and row 0 has no label."""

    device = "cpu"
    class_names = {0: "road", 2: "building", 8: "vegetation", 9: "terrain", 10: "sky", 13: "car"}

    def __init__(self):
        self.index = 0

    def predict(self, frame):
        labels = np.zeros(frame.shape[:2], np.uint8)
        labels[:60] = 10
        labels[60:90 + self.index] = 13 if self.index == 30 else 8
        labels[0] = 255
        self.index += 1
        return labels


def run(tmp_path, **changes):
    project = load_project_module(NAME, "pipeline")
    source = tmp_path / "street.mp4"
    with VideoWriter(source, fps=FPS) as writer:
        for _ in range(FRAMES):
            writer.write(np.full((HEIGHT, WIDTH, 3), 90, np.uint8))
    config = project.SceneParsingConfig(**({
        "source": source, "output_dir": tmp_path,
        "ignore_regions": [{"name": "bonnet", "points": [(0, 0.9), (1, 0.9), (1, 1), (0, 1)]}],
        "groups": {"sky": {"classes": ["sky"]}, "vehicles": {"classes": ["car"]},
                   "green": {"classes": ["vegetation", "terrain"]},
                   "paved": {"classes": ["road"], "color": "#123456"}},
        "bin_seconds": 1, "page": {"headline": "green"}} | changes))
    return run_pipeline(project.SceneParsingPipeline(config, parser=Parser()), source, tmp_path)


def test_counts_labels_and_groups_are_the_measured_ones(tmp_path):
    result = run(tmp_path)
    data = page_data(result.extras["street sheet"])
    counts = unpack(data["counts"], "<u4").reshape(data["frames"], data["columns"])
    assert data["frames"] == FRAMES and data["total"] == WIDTH * COUNTED
    assert counts[7, 8] == WIDTH * 37 and counts[7, 10] == WIDTH * 59 and counts[30, 8] == 0
    green = 100 * counts[:, [8, 9]].sum(axis=1).mean() / data["total"]
    assert green == pytest.approx(result.summary["groups"]["green"]["mean_pct"], abs=0.006)
    maps = label_maps(data)
    assert len(maps) == FRAMES and maps[0].shape == (HEIGHT, WIDTH)
    assert (maps[7][60:97] == 8).all() and (maps[7][97:COUNTED] == 0).all()
    assert (maps[7][0] == 255).all() and (maps[7][COUNTED:] == street.NOT_COUNTED).all()
    groups = {group["name"]: group for group in data["groups"]}
    assert list(groups) == ["sky", "vehicles", "green", "paved"] and data["headline"] == "green"
    assert groups["green"]["ids"] == [8, 9] and groups["paved"]["color"] == "#123456"
    assert groups["green"]["color"] == street.COLOURS["green"]
    assert {c["name"]: c["group"] for c in data["classes"]}["building"] == ""
    assert np.shape(data["ignored"]) == (1, 4, 2) and data["missing"] == []


def test_a_wrong_frame_is_listed_to_be_checked(tmp_path):
    data = page_data(run(tmp_path).extras["street sheet"])
    share = round(100 * 60 / COUNTED, 1)
    assert len(data["jumps"]) == 1
    jump = data["jumps"][0]
    assert (jump["start"], jump["end"], jump["times"]) == (30, 31, 2)
    assert abs(jump["moved"]["vehicles"]) == share and set(jump["moved"]) == {"green", "vehicles"}


def test_jumps_join_within_half_a_second():
    shares = np.zeros((60, 2))
    shares[10:12, 0] = 40  # there and back
    shares[40:, 1] = 25  # stays
    found = street.find_jumps(shares, ["a", "b"], 20, 10)
    assert [(j["start"], j["end"], j["moved"]) for j in found] == [
        (10, 12, {"a": 40.0}), (40, 40, {"b": 25.0})]
    assert street.find_jumps(shares, ["a", "b"], 20, 45) == []
    assert street.find_jumps(shares[:1], ["a", "b"], 20, 10) == []


def test_runs_longer_than_two_bytes_are_split():
    labels = np.zeros((400, 500), np.uint8)
    labels[-1, -3:] = 7
    kinds, lengths = street.runs(labels)
    assert kinds.tolist() == [0, 0, 0, 0, 7] and lengths.sum() == labels.size
    np.testing.assert_array_equal(np.repeat(kinds, lengths), labels.ravel())
    exact = street.runs(np.zeros((1, 65535), np.uint8))
    assert exact[1].tolist() == [65535]


def test_fewer_pictures_keep_every_count_and_skipped_frames_do_not_count():
    page = street.StreetPage(fps=5, label_width=80, width=160)
    recorder = street.StreetRecorder(page, VideoInfo(160, 120, 20, 40), {0: "road", 1: "tree"},
                                     None)
    frame, labels = np.zeros((120, 160, 3), np.uint8), np.zeros((120, 160), np.uint8)
    for index in [*range(10), *range(14, 40)]:  # four frames lost
        recorder.add(frame, index, labels, np.array([1.0, 0.0]))
    data = recorder.page_data({"road": [0], "tree": [1]}, {"road": "#111111", "tree": "#222222"}, 2)
    recorder.clip.take()
    assert data["every"] == 4 and data["fps"] == 5 and data["frames"] == 40
    assert data["missing"] == [10, 11, 12, 13] and data["jumps"] == []
    counts = unpack(data["counts"], "<u4").reshape(40, 2)
    assert counts[:, 0].tolist() == [0 if 10 <= i < 14 else 19200 for i in range(40)]
    assert len(label_maps(data)) == 10 and label_maps(data)[0].shape == (60, 80)
    assert data["headline"] == "road"


def test_a_long_video_gets_fewer_pictures():
    info = VideoInfo(160, 120, 30, 30 * 600)
    recorder = street.StreetRecorder(street.StreetPage(width=160), info, {0: "road"}, None)
    assert recorder.clip.every == 3  # 18,000 frames, 6,000 pictures


def test_an_unknown_headline_group_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="no group 'trees'"):
        run(tmp_path, page={"headline": "trees"})


def test_no_page_section_means_no_page(tmp_path):
    assert "street sheet" not in run(tmp_path, page=None).extras
    project = load_project_module(NAME, "pipeline")
    assert load_config(CONFIG, project.SceneParsingConfig, {"page": NULL}).page is None


def test_the_sample_note_is_dropped_for_another_video():
    project = load_project_module(NAME, "pipeline")
    page = load_config(CONFIG, project.SceneParsingConfig).page
    assert "CC BY 3.0" in page.note and "Lozinšek" in page.note
    other = page.for_other_video()
    assert other.title == other.note == "" and other.limit_pct == page.limit_pct
    assert page.for_other_video({"page.note"}).note == page.note


def test_the_template_has_every_element_it_looks_for():
    text = (PROJECTS_DIR / NAME / "street.html").read_text(encoding="utf-8")
    player = (PROJECTS_DIR.parent / "core/player.js").read_text(encoding="utf-8")
    ids = set(re.findall(r'\bid="([\w-]+)"', text + player))
    assert set(re.findall(r'\$\("([\w-]+)"\)', text + player)) <= ids
    assert "\r" not in text and not re.search(r"""(src|href)=["']https?://""", text)
