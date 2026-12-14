"""Gauge reading: model-free tests on dials drawn with OpenCV at known angles (both needle
polarities, an off-centre pivot, noise), the calibration maths, the alarm hysteresis, the
pivot estimate, the shift tracker, the circle finder and one end-to-end run of the pipeline
on a synthetic video. No model, no sample video."""

from __future__ import annotations

import csv
import json
import math

import cv2
import numpy as np
import pytest
from conftest import load_project_module

from core.config import load_config
from core.runner import run_pipeline
from core.video import VideoWriter

logic = load_project_module("gauge-reading", "logic")
pipeline_mod = load_project_module("gauge-reading", "pipeline")

W, H = 480, 360
CX, CY, R = 240.0, 180.0, 140.0
"""The synthetic dial: centre and tick-circle radius, pixels."""


# --------------------------------------------------------------------------- a synthetic dial


def dial_image(clock_deg: float, *, polarity: str = "bright",
               pivot: tuple[float, float] | None = None, noise: float = 0.0,
               seed: int = 0, needle: bool = True) -> np.ndarray:
    """A dial face with ticks every 30 degrees, a hub and a needle at ``clock_deg``.

    The needle turns about ``pivot`` (default the dial centre) and points in the direction
    ``clock_deg``; it runs from just behind the pivot to 0.9 R.
    """
    face, ink = ((25, 25, 25), (235, 235, 235)) if polarity == "bright" else \
        ((235, 235, 230), (20, 20, 20))
    image = np.full((H, W, 3), face, np.uint8)
    for clock in range(0, 360, 30):
        a = math.radians(logic.clock_to_image(clock))
        p0 = (round(CX + 0.93 * R * math.cos(a)), round(CY + 0.93 * R * math.sin(a)))
        p1 = (round(CX + 1.05 * R * math.cos(a)), round(CY + 1.05 * R * math.sin(a)))
        cv2.line(image, p0, p1, ink, 3, cv2.LINE_AA)
    # a "numeral" blob at 0.8 R next to every other tick (print the ring must skip)
    for clock in range(0, 360, 60):
        a = math.radians(logic.clock_to_image(clock + 8))
        cv2.circle(image, (round(CX + 0.8 * R * math.cos(a)), round(CY + 0.8 * R * math.sin(a))),
                   7, ink, -1, cv2.LINE_AA)
    px, py = pivot if pivot is not None else (CX, CY)
    cv2.circle(image, (round(px), round(py)), 22, (70, 70, 70), -1, cv2.LINE_AA)
    if needle:
        a = math.radians(logic.clock_to_image(clock_deg))
        tail = (px - 0.1 * R * math.cos(a), py - 0.1 * R * math.sin(a))
        tip = (px + 0.9 * R * math.cos(a), py + 0.9 * R * math.sin(a))
        shift = 4  # sub-pixel drawing
        cv2.line(image, (round(tail[0] * 16), round(tail[1] * 16)),
                 (round(tip[0] * 16), round(tip[1] * 16)), ink, 4, cv2.LINE_AA, shift)
    if noise:
        rng = np.random.default_rng(seed)
        image = np.clip(image + rng.normal(0, noise, image.shape), 0, 255).astype(np.uint8)
        image = cv2.GaussianBlur(image, (3, 3), 0)
    return image


def crossing_clock(clock_deg: float, pivot: tuple[float, float]) -> float:
    """Ground truth: where a needle from ``pivot`` pointing at ``clock_deg`` crosses the tick
    circle, as a clock angle about the dial centre (solved independently of ``logic``)."""
    a = math.radians(logic.clock_to_image(clock_deg))
    dx, dy = math.cos(a), math.sin(a)
    px, py = pivot[0] - CX, pivot[1] - CY
    b = px * dx + py * dy
    t = -b + math.sqrt(b * b - (px * px + py * py - R * R))
    return logic.image_to_clock(math.degrees(math.atan2(py + t * dy, px + t * dx)))


def reader(**settings) -> object:
    return logic.NeedleReader(logic.Dial(CX, CY, R), None, logic.ReaderSettings(**settings))


ANGLES = [0.0, 17.3, 45.0, 90.0, 133.7, 180.0, 211.75, 260.4, 300.0, 345.5]


# --------------------------------------------------------------------------- reading a needle


@pytest.mark.parametrize("polarity", ["bright", "dark"])
def test_needle_angle_both_polarities(polarity):
    r = reader(polarity=polarity)
    for clock in ANGLES:
        reading = r.read(dial_image(clock, polarity=polarity))
        assert reading.found
        assert abs(logic.angle_diff(reading.clock_deg, clock)) < 0.4, (polarity, clock)
        assert abs(logic.angle_diff(reading.direction_clock_deg, clock)) < 0.6
        assert reading.confidence > 0.8


def test_wrong_polarity_does_not_read_confidently():
    reading = reader(polarity="dark").read(dial_image(100.0, polarity="bright"))
    assert not reading.found or reading.confidence < 0.5 or \
        abs(logic.angle_diff(reading.clock_deg, 100.0)) > 5


def test_off_centre_pivot_is_read_at_the_tick_circle():
    pivot = (CX + 12.0, CY - 7.0)
    r = reader()
    for clock in ANGLES:
        reading = r.read(dial_image(clock, pivot=pivot))
        truth = crossing_clock(clock, pivot)
        assert abs(logic.angle_diff(reading.clock_deg, truth)) < 0.4, clock
        # the line's own direction is the needle's direction, whatever the pivot
        assert abs(logic.angle_diff(reading.direction_clock_deg, clock)) < 0.6, clock
    # the offset matters: at 0 degrees the crossing differs from the needle direction
    assert abs(logic.angle_diff(crossing_clock(0.0, pivot), 0.0)) > 4


def test_fixed_pivot_fits_through_it():
    pivot = (CX + 12.0, CY - 7.0)
    r = logic.NeedleReader(logic.Dial(CX, CY, R), None, logic.ReaderSettings(), pivot=pivot)
    for clock in (30.0, 200.0, 290.0):
        reading = r.read(dial_image(clock, pivot=pivot))
        assert abs(logic.angle_diff(reading.clock_deg, crossing_clock(clock, pivot))) < 0.4


def test_noise_and_blur():
    r = reader()
    errors = [abs(logic.angle_diff(r.read(dial_image(c, noise=12, seed=i)).clock_deg, c))
              for i, c in enumerate(ANGLES)]
    assert max(errors) < 1.0


def test_shifted_dial_read_with_the_shift():
    clock = 123.0
    image = dial_image(clock)
    moved = cv2.warpAffine(image, np.float32([[1, 0, 6.5], [0, 1, -4.0]]), (W, H),
                           borderMode=cv2.BORDER_REPLICATE)
    tracker = logic.ShiftTracker(logic.Dial(CX, CY, R).box(1.3), scale=0.5)
    assert tracker.update(image) == (0.0, 0.0)
    dx, dy = tracker.update(moved)
    assert abs(dx - 6.5) < 0.6 and abs(dy + 4.0) < 0.6
    reading = reader().read(moved, (dx, dy))
    assert abs(logic.angle_diff(reading.clock_deg, clock)) < 0.5


def test_no_needle_is_not_confident():
    reading = reader().read(dial_image(0.0, needle=False))
    assert not reading.found or reading.confidence < 0.5


def test_red_needle_channel():
    image = dial_image(0.0, needle=False)
    a = math.radians(logic.clock_to_image(250.0))
    cv2.line(image, (round(CX), round(CY)),
             (round(CX + 0.9 * R * math.cos(a)), round(CY + 0.9 * R * math.sin(a))),
             (30, 30, 220), 4, cv2.LINE_AA)
    reading = reader(channel="red").read(image)
    assert abs(logic.angle_diff(reading.clock_deg, 250.0)) < 0.6


def test_signal_neutral_ignores_coloured_print():
    frame = np.zeros((4, 4, 3), np.uint8)
    frame[0, 0] = (255, 255, 255)   # white needle
    frame[0, 1] = (0, 0, 255)       # red print
    signal = logic.needle_signal(frame, "bright", "neutral")
    assert signal[0, 0] == 255 and signal[0, 1] == 0
    dark = logic.needle_signal(255 - frame, "dark", "neutral")
    assert dark[0, 0] == 255 and dark[0, 1] == 0


# --------------------------------------------------------------------------- calibration


def test_two_point_calibration_linear_and_extrapolated():
    # the tachometer of the sample: "1" at 211.75 and "8" at 82 degrees, clockwise
    cal = logic.Calibration([logic.Mark(211.75, 1000), logic.Mark(82.0, 8000)])
    assert cal.span_deg == pytest.approx(230.25)
    assert cal.value(211.75) == pytest.approx(1000)
    assert cal.value(82.0) == pytest.approx(8000)
    mid = (211.75 + 230.25 / 2) % 360
    assert cal.value(mid) == pytest.approx(4500)
    # below the first mark (the needle at rest) extrapolates below 1000
    assert cal.value(211.75 - 230.25 / 7 / 4) == pytest.approx(750)
    # inverse
    for v in (750, 1000, 3333, 8000):
        assert cal.value(cal.angle(v)) == pytest.approx(v)


def test_calibration_dead_zone_and_direction():
    cal = logic.Calibration([logic.Mark(225, 0), logic.Mark(135, 100)])  # 270-degree sweep
    assert cal.value(0) == pytest.approx(50)
    assert cal.value(170) == pytest.approx(100 + 35 / 2.7)     # nearer the end: above
    assert cal.value(200) == pytest.approx(-25 / 2.7)          # nearer the start: below
    ccw = logic.Calibration([logic.Mark(135, 0), logic.Mark(225, 100)], "counterclockwise")
    assert ccw.value(0) == pytest.approx(50)
    assert ccw.value(90) == pytest.approx(100 * 45 / 270)
    assert ccw.value(ccw.angle(70)) == pytest.approx(70)


def test_calibration_table_piecewise():
    marks = [logic.Mark(180, 0), logic.Mark(270, 10), logic.Mark(0, 40), logic.Mark(90, 50)]
    cal = logic.Calibration(marks)
    assert cal.value(315) == pytest.approx(25)
    assert cal.value(45) == pytest.approx(45)
    assert cal.value(125) == pytest.approx(50 + 35 / 9)  # extrapolated, last segment
    assert cal.angle(25) == pytest.approx(315)


def test_calibration_rejects_bad_marks():
    with pytest.raises(ValueError):
        logic.Calibration([logic.Mark(10, 0)])
    with pytest.raises(ValueError):  # out of order clockwise
        logic.Calibration([logic.Mark(0, 0), logic.Mark(90, 20), logic.Mark(45, 10)])
    with pytest.raises(ValueError):  # values not monotonic
        logic.Calibration([logic.Mark(0, 0), logic.Mark(90, 20), logic.Mark(180, 10)])


def test_angle_conventions():
    assert logic.clock_to_image(0) == 270
    assert logic.clock_to_image(90) == 0
    assert logic.image_to_clock(90) == 180
    assert logic.angle_diff(1, 359) == pytest.approx(2)
    assert logic.angle_diff(359, 1) == pytest.approx(-2)


# --------------------------------------------------------------------------- alarms


def run_alarm(alarm, values, fps=10.0):
    for i, v in enumerate(values):
        alarm.update(i / fps, v)
    return alarm.finish((len(values) - 1) / fps)


def test_alarm_hold_time():
    alarm = logic.Alarm("g", "high", above=100, hold_s=0.3)
    # 3 frames over (0.2 s) is not enough; then 5 frames (0.4 s) is
    events = run_alarm(alarm, [90, 110, 120, 110, 90, 90, 101, 105, 110, 120, 130, 90])
    assert len(events) == 1
    e = events[0]
    assert e.start_s == pytest.approx(0.6) and e.raised_s == pytest.approx(0.9)
    assert e.end_s == pytest.approx(1.1) and e.peak == 130 and not e.open


def test_alarm_hysteresis_does_not_chatter():
    noisy = [90, 105, 99, 104, 98, 103, 97, 102, 96, 89, 80, 104, 98]
    plain = run_alarm(logic.Alarm("g", "high", above=100), noisy)
    assert len(plain) > 3                          # chatters around the level
    hyst = run_alarm(logic.Alarm("g", "high", above=100, clear=90), noisy)
    assert len(hyst) == 2                          # 0.1-0.9 s, then 1.1 s to the end
    assert hyst[0].start_s == pytest.approx(0.1) and hyst[0].end_s == pytest.approx(0.9)
    assert hyst[1].open


def test_alarm_release_time_and_below():
    alarm = logic.Alarm("g", "low", below=10, clear=15, release_s=0.3)
    events = run_alarm(alarm, [20, 5, 5, 16, 16, 8, 16, 16, 16, 16, 20])
    assert len(events) == 1                        # the 0.2 s clear spell does not end it
    assert events[0].start_s == pytest.approx(0.1)
    assert events[0].end_s == pytest.approx(0.6)
    assert events[0].peak == 5


def test_alarm_ignores_missing_readings():
    alarm = logic.Alarm("g", "high", above=100, hold_s=0.2)
    events = run_alarm(alarm, [110, None, None, 120, 130, None, 90])
    assert len(events) == 1 and events[0].start_s == 0 and events[0].end_s == pytest.approx(0.6)


def test_alarm_validation():
    with pytest.raises(ValueError):
        logic.Alarm("g", "x")
    with pytest.raises(ValueError):
        logic.Alarm("g", "x", above=10, below=5)
    with pytest.raises(ValueError):
        logic.Alarm("g", "x", above=10, clear=12)
    with pytest.raises(ValueError):
        logic.Alarm("g", "x", below=10, clear=8)


# --------------------------------------------------------------------------- pivot, circles


def test_pivot_estimate_from_lines():
    est = logic.PivotEstimator()
    pivot = np.array([8.0, -3.0])
    for deg in range(200, 330, 10):
        d = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
        est.add(tuple(pivot + 50 * d), tuple(d))
    x, y = est.estimate()
    assert x == pytest.approx(8.0, abs=1e-6) and y == pytest.approx(-3.0, abs=1e-6)
    static = logic.PivotEstimator()
    for _ in range(10):
        static.add((0.0, 50.0), (0.0, 1.0))
    assert static.estimate() is None and static.spread_deg() == 0


def test_find_dials_on_a_synthetic_dial():
    image = dial_image(40.0)
    cv2.circle(image, (round(CX), round(CY)), round(1.08 * R), (200, 200, 200), 2, cv2.LINE_AA)
    found = logic.find_dials(image, min_radius=100, max_radius=170)
    assert found
    cx, cy, r = found[0]
    assert abs(cx - CX) < 3 and abs(cy - CY) < 3 and abs(r - 1.08 * R) < 5


# --------------------------------------------------------------------------- the pipeline


def gauge_config(tmp_path, video, **extra) -> object:
    data = {
        "source": str(video), "output_dir": str(tmp_path / "out"),
        "gauges": [{
            "name": "boiler", "unit": "bar",
            "dial": {"start": [CX, CY], "end": [CX, CY - R], "units": "pixel"},
            "calibration": [{"angle": 225, "value": 0}, {"angle": 135, "value": 10}],
            "decimals": 2,
            "alarms": [{"name": "over pressure", "above": 7, "clear": 6, "hold_seconds": 0.2}],
        }],
        **extra,
    }
    path = tmp_path / "config.yaml"
    import yaml
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return load_config(path, pipeline_mod.GaugeReadingConfig)


def test_pipeline_end_to_end(tmp_path):
    cal = logic.Calibration([logic.Mark(225, 0), logic.Mark(135, 10)])
    fps = 10.0
    truth = [2 + 6.5 * math.sin(math.pi * i / 39) for i in range(40)]  # 2 -> 8.5 -> 2 bar
    video = tmp_path / "dial.mp4"
    with VideoWriter(video, fps=fps) as writer:
        for value in truth:
            writer.write(dial_image(cal.angle(value), noise=4, seed=len(str(value))))
    config = gauge_config(tmp_path, video)
    pipe = pipeline_mod.GaugeReadingPipeline(config)
    result = run_pipeline(pipe, config.source, config.output_dir)
    with result.extras["readings"].open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 40
    errors = [abs(float(row["boiler_value"]) - v) for row, v in zip(rows, truth, strict=True)]
    assert max(errors) < 0.1                     # 0.1 bar = 2.7 degrees of a 270-degree dial
    events = pipe.event_rows()
    assert len(events) == 1 and events[0]["alarm"] == "over pressure"
    over = [i / fps for i, v in enumerate(truth) if v > 7]
    assert events[0]["start_s"] == pytest.approx(over[0], abs=0.11)
    assert events[0]["peak"] == pytest.approx(8.5, abs=0.1)
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["gauges"]["boiler"]["readings"]["confident"] == 40
    assert summary["gauges"]["boiler"]["pivot"]["distance_px"] < 2
    for key in ("readings", "events", "chart"):
        assert result.extras[key].is_file()
    assert result.table[0]["alarms"] == 1


def test_config_validation(tmp_path):
    video = tmp_path / "x.mp4"
    with pytest.raises(ValueError):  # values decrease along the scale
        load_config_from(tmp_path, video, calibration=[{"angle": 225, "value": 10},
                                                       {"angle": 300, "value": 5},
                                                       {"angle": 135, "value": 7}])
    with pytest.raises(ValueError):  # clear on the wrong side
        load_config_from(tmp_path, video, alarms=[{"name": "x", "above": 5, "clear": 6}])
    with pytest.raises(ValueError):  # relative dial outside the frame
        load_config_from(tmp_path, video, dial={"start": [0.5, 0.5], "end": [1.2, 0.5]})


def load_config_from(tmp_path, video, **gauge_overrides):
    import yaml
    gauge = {"name": "g", "dial": {"start": [0.5, 0.5], "end": [0.5, 0.2]},
             "calibration": [{"angle": 225, "value": 0}, {"angle": 135, "value": 10}]}
    gauge.update(gauge_overrides)
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"source": str(video), "output_dir": str(tmp_path),
                                    "gauges": [gauge]}), encoding="utf-8")
    return load_config(path, pipeline_mod.GaugeReadingConfig)


def test_bundled_config_loads():
    from conftest import PROJECTS_DIR

    config = load_config(PROJECTS_DIR / "gauge-reading" / "config.yaml",
                         pipeline_mod.GaugeReadingConfig)
    assert [g.name for g in config.gauges] == ["tachometer", "speedometer"]
    tach = config.gauges[0].calibrate()
    assert tach.value(211.75) == pytest.approx(1000)
