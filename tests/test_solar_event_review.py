"""The power rule and clock alignment need no video model."""

from datetime import datetime, timedelta

import pytest
from conftest import load_project_module

logic = load_project_module("solar-event-review")


def series(values):
    start = datetime(2017, 12, 25, 23, 58)
    return [logic.Reading(start + timedelta(minutes=i), kw) for i, kw in enumerate(values)]


def test_adjacent_origins_merge_choose_largest_and_keep_earliest_tie():
    readings = series([10, 10, 10, 10, 10, 7, 5, 5, 9, 6])
    losses, drops = logic.measure(readings, 3)
    assert losses == [3, 5, 5, 1, 4]
    assert drops == [logic.Drop(0, 2, 1), logic.Drop(4, 4, 4)]
    assert drops[0].after == 6


def test_needs_six_valid_points_and_detects_at_threshold_across_midnight():
    assert logic.measure(series([8] * 5), 3) == ([], [])
    assert logic.measure(series([8] * 5 + [5]), 3) == ([3], [logic.Drop(0, 0, 0)])
    assert logic.measure(series([5] * 5 + [8]), 3) == ([-3], [])
    assert logic.measure(series([8] * 2 + [None] + [8] * 2 + [5]), 3) == ([None], [])


def test_missing_minutes_not_compressed():
    readings = series([10] * 7 + [4])
    del readings[1]
    losses, drops = logic.measure(readings, 3)
    assert losses == [None, 6]
    assert drops == [logic.Drop(1, 1, 1)]


def test_gap_spans_are_inclusive_and_distinguish_absent_rows_from_blank_cells():
    readings = series([None, None, 2, None, None, 0, 3, None])
    del readings[2]
    intervals = logic.gaps(readings)
    assert [
        (g.start.strftime("%H:%M"), g.end.strftime("%H:%M"), g.minutes, g.reason) for g in intervals
    ] == [
        ("23:58", "23:59", 2, "Blank kW"),
        ("00:00", "00:00", 1, "Missing timestamp"),
        ("00:01", "00:02", 2, "Blank kW"),
        ("00:05", "00:05", 1, "Blank kW"),
    ]
    assert logic.gaps(series([0, 1, 2])) == []


def test_camera_timestamps_signed_at_midnight_and_unknown_when_absent(tmp_path):
    path = tmp_path / "meter.csv"
    path.write_text(
        "frame,timestamp,kw,camera_timestamp\n"
        "0,2025-01-01 23:59,5,2025-01-02T00:00:01\n"
        "1,2025-01-02 00:00,4,2025-01-01 23:59:57\n"
        "2,2025-01-02 00:01,3,\n"
        "3,2025-01-02 00:02,2,2025-01-02 00:02:00\n"
    )
    readings, digest = logic.load_meter(path)
    assert digest is None and [r.offset_s for r in readings] == [61, -3, None, 0]
    display = load_project_module("solar-event-review", "display")
    assert "+61 s" in display.clock(readings[0])
    assert "-3 s" in display.clock(readings[1])
    assert "Unknown" in display.clock(readings[2])
    assert "+0 s" in display.clock(readings[3])


@pytest.mark.parametrize("camera", ["2025-01-02 12:50", "12:00:59", "2025-01-02T25:00:00"])
def test_never_guess_camera_seconds(tmp_path, camera):
    path = tmp_path / "meter.csv"
    path.write_text(f"frame,timestamp,kw,camera_timestamp\n0,2025-01-02 12:50,9,{camera}\n")
    with pytest.raises(ValueError, match="camera_timestamp"):
        logic.load_meter(path)


@pytest.mark.parametrize("threshold", [0, -1, float("inf"), float("nan")])
def test_no_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        logic.measure([], threshold)


@pytest.mark.parametrize(
    "bad",
    [
        "1,2017-12-25 12:00,8",
        "1,2017-12-25 11:59,8",
        "1,2017-12-25 12:01:20,8",
        "2,2017-12-25 12:01,8",
        "1,2017-12-25 12:01,-3",
        "1,2017-12-25 12:01,inf",
        "1,2017-12-25 12:01,nan",
        "1,2017-12-25 12:01",
        "1,2017-12-25 12:01,2,3",
    ],
)
def test_bad_inputs_fail_at_import(tmp_path, bad):
    path = tmp_path / "meter.csv"
    path.write_text(f"frame,timestamp,kw\n0,2017-12-25 12:00,2\n{bad}\n")
    with pytest.raises(ValueError):
        logic.load_meter(path)


def test_blank_is_missing_and_zero_is_valid(tmp_path):
    path = tmp_path / "meter.csv"
    path.write_text("frame,timestamp,kw\n0,2017-12-25 12:00,\n1,2017-12-25T12:01:00,0\n")
    readings, digest = logic.load_meter(path)
    assert [r.kw for r in readings] == [None, 0]
    assert digest is None


def test_reject_mixed_file_hashes(tmp_path):
    path = tmp_path / "meter.csv"
    path.write_text(
        "frame,timestamp,kw,video_sha256\n"
        + f"0,2017-12-25 12:00,8,{'e' * 64}\n1,2017-12-25 12:01,4,{'a' * 64}\n"
    )
    with pytest.raises(ValueError, match="video_sha256"):
        logic.load_meter(path)


def defaults():
    from conftest import REPO_ROOT

    from core.config import load_config

    module = load_project_module("solar-event-review", "pipeline")
    config = load_config(REPO_ROOT / "projects/solar-event-review/config.yaml", module.SolarConfig)
    return module, config


def test_bundled_csv_matches_exact_recording_and_hand_checked_events():
    from core.review import matches_sample

    _, config = defaults()
    rows, digest = logic.load_meter(config.meter)
    assert matches_sample(config.source, digest)
    assert len(rows) == 94 and rows[-1].stamp - rows[0].stamp == timedelta(minutes=93)
    assert [sum(r.offset_s == offset for r in rows) for offset in (0, 1, 2)] == [10, 66, 18]
    assert [r.offset_s for r in rows[64:68]] == [1, 2, 1, 2]
    losses, drops = logic.measure(rows, config.threshold_kw)
    assert len(losses) == 89 and losses.count(None) == 0
    assert sum(drop.last - drop.first + 1 for drop in drops) == 14
    assert [(d.peak, d.after) for d in drops] == [(35, 40), (43, 48), (50, 55), (55, 60), (71, 76)]
    assert [(rows[d.peak].offset_s, rows[d.after].offset_s) for d in drops] == [
        (1, 1),
        (1, 1),
        (1, 1),
        (1, 1),
        (2, 2),
    ]
    assert [losses[d.peak] for d in drops] == pytest.approx(
        [4.441606, 3.809814, 5.645959, 4.781344, 11.468968]
    )


def test_old_four_column_csv_keeps_signature_and_all_measurements(tmp_path):
    _, cfg = defaults()
    rows, expected = logic.load_meter(cfg.meter)
    path = tmp_path / "legacy.csv"
    path.write_text("\n".join(s.rsplit(",", 1)[0] for s in cfg.meter.read_text().splitlines()))
    old_rows, digest = logic.load_meter(path)
    assert digest and digest == expected
    assert all(r.offset_s is None for r in old_rows)
    assert logic.measure(old_rows, 3) == logic.measure(rows, 3)


def test_wrong_recording_rejected_even_with_right_frame_count(tmp_path):
    from core.video import VideoInfo

    module, config = defaults()
    pipe = module.SolarEventPipeline(config)
    with pytest.raises(ValueError, match="one CSV row"):
        pipe.start(VideoInfo(96, 96, 4, 93))
    pipe.start(VideoInfo(96, 96, 4, 94))
    wrong_video = tmp_path / "sample.mp4"
    wrong_video.write_bytes(b"same name but different recording")
    with pytest.raises(ValueError, match="different video"):
        next(pipe.render(wrong_video))


def test_real_file_partial_run_cannot_peek_at_future_event(tmp_path):
    from core.runner import run_pipeline

    module, cfg = defaults()
    cfg = cfg.model_copy(update={"max_frames": 6})
    result = run_pipeline(
        module.SolarEventPipeline(cfg), cfg.source, tmp_path, max_frames=cfg.max_frames
    )
    assert result.frames == 6
    assert result.summary["events"] == 0
    assert result.summary["video_checksum_verified"]
    assert result.summary["valid_windows"] == 1
    assert result.summary["last_timestamp"] == "2017-12-25T11:42:00"
    assert result.table == [] and set(result.extras) == {"readings", "logbook"}


def test_own_recording_meter_missing_and_matched_card(tmp_path):
    import cv2
    import numpy as np

    from core.runner import run_pipeline
    from core.video import VideoWriter

    module, _ = defaults()
    source = tmp_path / "custom.mp4"
    meter = tmp_path / "measurements.csv"
    rows = ["frame,timestamp,kw"]
    with VideoWriter(source, fps=3) as writer:
        for i, kw in enumerate(["", 9, 9, 7, 6, 5, 4]):
            rows.append(f"{i},2021-06-03T12:0{i},{kw}")
            writer.write(np.full((60, 80, 3), i * 36, np.uint8))
    meter.write_text("\n".join(rows))
    config = module.SolarConfig(source=source, meter=meter, output_dir=tmp_path)
    result = run_pipeline(module.SolarEventPipeline(config), source, tmp_path)
    assert result.summary["valid_windows"] == 1
    assert result.summary["skipped_windows"] == 1
    assert result.summary["blank_readings"] == 1
    assert result.summary["camera_timestamps"] == 0
    assert result.summary["min_offset_s"] is result.summary["max_offset_s"] is None
    assert result.summary["missing_minutes"] == 1
    assert result.summary["gaps"] == [
        {
            "start": "2021-06-03T12:00:00",
            "end": "2021-06-03T12:00:00",
            "minutes": 1,
            "reason": "Blank kW",
        }
    ]
    assert "Blank kW" in result.extras["gaps"].read_text()
    assert result.table[0]["before_offset_s"] is None
    assert result.table[0]["after_camera_timestamp"] is None
    assert not result.summary["video_checksum_verified"]
    assert result.table[0]["before_frame"] == 1
    assert result.table[0]["after_frame"] == 6
    assert result.table[0]["loss_kw"] == 5
    comparison = cv2.imdecode(
        np.frombuffer(result.extras["drop_01"].read_bytes(), np.uint8), cv2.IMREAD_COLOR
    )
    assert comparison[380, 330].mean() == pytest.approx(36, abs=5)
    assert comparison[380, 950].mean() == pytest.approx(216, abs=5)


def test_app_build_and_event_selection(tmp_path):
    app = load_project_module("solar-event-review", "app")
    assert app.build_demo().blocks
    cards = {"Drop 1": "left.jpg", "Drop 2": "right.jpg"}
    assert app.choose_event("Drop 2", cards) == "right.jpg"
    assert app.choose_event(None, cards) is None
    assert app.choose_event("Drop 1", {}) is None
    path = tmp_path / "simulated.csv"
    path.write_text("frame,timestamp,kw\n0,2025-01-01T12:10,6\n1,2025-01-01T12:13,\n")
    message = app.preview_meter(path)[1]
    assert "3 min" in message
    assert "2025-01-01 12:11|2025-01-01 12:12|Missing timestamp" in message
    assert "2025-01-01 12:13|2025-01-01 12:13|Blank kW" in message
    assert app.preview_meter(None)[1] == ""
