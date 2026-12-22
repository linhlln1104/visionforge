"""Real video round trips and artificial presentation clocks. No model needed."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from core import app, runner
from core.config import EventsConfig
from core.offline import OfflinePipeline, replay_frames, write_window
from core.runner import run_pipeline
from core.video import FrameStream, LiveSource, VideoInfo, VideoWriter, video_info


class Edit(OfflinePipeline):
    def start(self, info):
        self.times = []
        self.levels = []

    def observe(self, frame, index, time_s):
        assert index == len(self.times)
        self.times.append(time_s)
        self.levels.append(int(frame.mean()))

    def render_fps(self, info):
        assert self.levels
        return 5.0

    def render(self, source):
        assert isinstance(source, Path)
        for mean in self.levels[::-2]:
            yield np.full((48, 64, 3), mean, np.uint8)

    def summary(self):
        return {"times": self.times}

    def table(self):
        return [{"index": i, "time_s": s} for i, s in enumerate(self.times)]

    def finish(self, output_dir, stem):
        path = output_dir / (stem + "_extra.txt")
        path.write_text(f"{len(self.levels)} frames")
        return {"extra": path}


@pytest.fixture
def video(tmp_path):
    src = tmp_path / "short.mp4"
    with VideoWriter(src, fps=10) as writer:
        for i in range(10):
            writer.write(np.full((40, 80, 3), 20 * i, np.uint8))
    return src


def test_analysis_and_output_have_separate_clocks(video, tmp_path):
    calls = []
    job = Edit()
    result = run_pipeline(job, video, tmp_path, max_frames=6, stem="reversed",
                          progress=lambda i, n: calls.append((i, n)))
    assert result.frames == 6
    assert calls == [(i + 1, 6) for i in range(6)]
    assert job.times == pytest.approx(np.arange(6) / 10)
    assert result.info.resolution_wh == (80, 40)
    assert video_info(result.video_path) == VideoInfo(64, 48, 5.0, 3)
    assert result.extras["extra"].read_text() == "6 frames"
    assert len(result.table) == 6
    assert result.table_path.read_text().startswith("index,time_s")
    assert json.loads(result.summary_path.read_text())["render"] == {
        "frames": 3, "fps": 5.0, "duration_s": .6, "last_input_s": .5,
        "timestamps_repaired": 0,
    }
    # Reuse on a shorter clip, without carrying state between runs.
    assert run_pipeline(job, video, tmp_path, max_seconds=.15).frames == 2


def test_dismissing_preview_does_not_truncate_the_edit(video, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(runner, "_open_window", lambda: seen.append("open"))
    monkeypatch.setattr(runner, "_show", lambda frame: seen.append("frame") or False)
    monkeypatch.setattr(runner, "_close_window", lambda: seen.append("close"))
    result = run_pipeline(Edit(), video, tmp_path, show=True)
    assert seen == ["open", "frame", "close"]
    assert video_info(result.video_path).total_frames == 5


def clock(monkeypatch, pts):
    current = None
    closed = []

    def frames():
        nonlocal current
        try:
            for timestamp in pts:
                current = timestamp
                yield np.zeros((32, 32, 3), np.uint8)
        finally:
            closed.append(True)

    def open_stream(*args, **kwargs):
        stream = FrameStream(frames(), timestamp=lambda: current)
        return VideoInfo(32, 32, 10.0, None), stream

    monkeypatch.setattr(runner, "open_frames", open_stream)
    return closed


def test_clock_origin_repeats_missing_and_backwards_pts(monkeypatch, tmp_path):
    closed = clock(monkeypatch, [2., 2.08, 2.08, float("nan"), 2.15, 2.61])
    result = run_pipeline(Edit(), "toy.mp4", tmp_path)
    assert result.summary["times"] == pytest.approx([0., .08, .18, .28, .38, .61])
    assert result.summary["render"]["timestamps_repaired"] == 3
    assert closed == [True]


def test_first_valid_timestamp_after_missing_leading_frames(monkeypatch, tmp_path):
    clock(monkeypatch, [None, None, 25., 25.05, 25.05])
    result = run_pipeline(Edit(), "toy.mp4", tmp_path, max_seconds=.3)
    assert result.summary["times"] == pytest.approx([0., .1, .2, .25])
    assert result.summary["render"]["timestamps_repaired"] == 2


def test_gradio_duration_uses_timestamps_not_nominal_fps(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "_remove_old_runs", lambda: None)
    monkeypatch.setattr(app.tempfile, "mkdtemp", lambda **kwargs: str(tmp_path))
    monkeypatch.setattr(app, "video_info", lambda path: VideoInfo(32, 32, 30., 4))
    closed = clock(monkeypatch, [0., .08, .5, .6])
    assert app.run_upload(Edit(), "toy.mp4", max_seconds=.5).frames == 2
    assert closed == [True]


def test_offline_input_errors(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="recorded"):
        run_pipeline(Edit(), LiveSource(0), tmp_path)
    with pytest.raises(ValueError, match="Event clips"):
        run_pipeline(Edit(), "file.mp4", tmp_path, events=EventsConfig())
    with pytest.raises(ValueError, match="max_seconds"):
        run_pipeline(Edit(), "file.mp4", tmp_path, max_seconds=-1)
    closed = clock(monkeypatch, [])
    with pytest.raises(RuntimeError, match="No frames"):
        run_pipeline(Edit(), "file.mp4", tmp_path)
    assert closed == [True]


def test_exception_releases_stream_before_render(monkeypatch, tmp_path):
    closed = clock(monkeypatch, [0., .1])
    job = Edit()

    def abort(*args):
        raise ValueError("analysis failed")

    monkeypatch.setattr(job, "observe", abort)
    with pytest.raises(ValueError, match="analysis failed"):
        run_pipeline(job, "test.mp4", tmp_path)
    assert closed == [True]
    assert not list(tmp_path.iterdir())


def test_invalid_output_is_an_error(video, tmp_path, monkeypatch):
    job = Edit()
    monkeypatch.setattr(job, "render", lambda source: iter(()))
    with pytest.raises(RuntimeError, match="no output frames"):
        run_pipeline(job, video, tmp_path)
    monkeypatch.setattr(job, "render_fps", lambda info: float("nan"))
    with pytest.raises(ValueError, match="frame rate"):
        run_pipeline(job, video, tmp_path)
    assert not (tmp_path / "short_summary.json").exists()


def test_replay_limits_to_observations_and_rejects_truncation(video):
    levels = [float(frame.mean()) for frame in replay_frames(video, 3)]
    assert levels == pytest.approx([0, 20, 40], abs=5)
    assert list(replay_frames(video, 0)) == []
    with pytest.raises(ValueError, match="negative"):
        list(replay_frames(video, -1))
    with pytest.raises(ValueError, match="Decoded 10 of 11"):
        list(replay_frames(video, 11))


def test_half_open_review_window_and_no_partial_replacement(video, tmp_path):
    target = tmp_path / "review" / "one.mp4"
    assert write_window(video, target, 7, 10, fps=5) == target
    assert video_info(target) == VideoInfo(80, 40, 5, 3)
    assert [float(f.mean()) for f in replay_frames(target, 3)] == pytest.approx(
        [140, 160, 180], abs=9
    )
    original = target.read_bytes()
    with pytest.raises(ValueError, match="Decoded 10 of 11"):
        write_window(video, target, 8, 11, fps=5)
    assert target.read_bytes() == original
    assert list(target.parent.iterdir()) == [target]
    with pytest.raises(ValueError, match="overwrite"):
        write_window(video, video, 0, 5, fps=10)


@pytest.mark.parametrize("start,stop,fps", [(-1, 1, 10), (4, 4, 10), (0, 2, float("nan"))])
def test_invalid_review_window_rejected_before_decoding(tmp_path, start, stop, fps):
    with pytest.raises(ValueError, match="start < stop"):
        write_window(tmp_path / "missing.mp4", tmp_path / "out.mp4", start, stop, fps=fps)
