"""``core/recording.py``: the clock with breaks and the pages that replay a recording."""

from __future__ import annotations

import re

import numpy as np
import pytest
from conftest import PROJECTS_DIR, REPO_ROOT

from core.recording import Clock, ClockPoint, PageClip, data_key, hms, write_page
from core.video import VideoInfo, video_info

CLOCK = [ClockPoint(at=0, time="14:50:00"), ClockPoint(at=1800, time="15:30:00")]


def test_the_clock_jumps_over_a_break():
    clock = Clock(CLOCK)
    assert [clock.part(t) for t in (0, 1799.9, 1800, 3000)] == [0, 0, 1, 1]
    assert hms(clock.day_time(1799)) == "15:19:59"
    assert hms(clock.day_time(1800)) == "15:30:00"
    assert clock.parts(2000) == [[53400, 55200, 0], [55800, 56000, 1800]]
    assert clock.parts(100) == [[53400, 53500, 0]]


def test_a_clock_must_begin_at_the_start_and_move_forward():
    with pytest.raises(ValueError, match="must be at 0"):
        Clock([ClockPoint(at=5, time="10:00:00")])
    with pytest.raises(ValueError, match="move forward"):
        Clock([CLOCK[0], ClockPoint(at=1800, time="15:00:00")])


def test_a_time_lapse_is_shorter_by_its_pace(tmp_path):
    info = VideoInfo(width=320, height=240, fps=10, total_frames=80)
    clip = PageClip(info, width=160, fps=5, crf=30, pace=4)
    for index in range(80):
        clip.add(np.zeros((240, 320, 3), np.uint8), index)
    path = tmp_path / "clip.mp4"
    path.write_bytes(clip.take())
    assert not clip.path.exists()
    stored = video_info(path)
    assert (stored.width, stored.height, clip.fps) == (160, 120, 5)
    assert stored.total_frames / stored.fps == pytest.approx(2, abs=0.1)  # 8 s, 4 times faster


def test_a_page_holds_the_shared_parts_and_its_data(tmp_path):
    template = tmp_path / "t.html"
    template.write_text("/*THEME*/|/*PLAYER.CSS*/|/*PLAYER.JS*/|/*DATA*/null|/*CLIP*/",
                        encoding="utf-8")
    written = write_page(template, tmp_path / "out.html", {"title": "</script>"}, b"abc", 1)
    page = written["page"].read_text(encoding="utf-8")
    assert "--violet" in page and "function player(" in page and page.endswith("|YWJj")
    assert "/*PLAYER" not in page and '"</script>"' not in page
    assert data_key({"a": 1}) != data_key({"a": 2})
    beside = write_page(template, tmp_path / "out.html", {}, b"abc", 0)
    assert beside["video"].read_bytes() == b"abc"


@pytest.mark.parametrize("name", ["zone-dwell-time/tables.html", "footfall-heatmap/floor.html"])
def test_the_pages_have_the_elements_the_player_looks_for(name):
    page = (PROJECTS_DIR / name).read_text(encoding="utf-8")
    player = (REPO_ROOT / "core/player.js").read_text(encoding="utf-8")
    ids = set(re.findall(r'\bid="([\w-]+)"', page + player))
    wanted = set(re.findall(r'\$\("([\w-]+)"\)', page + player))
    assert wanted <= ids
    for mark in ("/*THEME*/", "/*PLAYER.CSS*/", "/*PLAYER.JS*/", "/*DATA*/null", "/*CLIP*/"):
        assert page.count(mark) == 1
