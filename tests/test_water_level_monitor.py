"""Synthetic printed staff, independent of camera footage or model weights."""

import cv2
import numpy as np
import pytest
from conftest import load_project_module

logic = load_project_module("water-level-monitor")


def staff():
    return logic.Staff((125, 20), (125, 645), 200, 100, 44)


def scene(y=467, dx=0, dy=0):
    a = np.full((700, 250, 3), 105, np.uint8)
    x = 125 + dx
    a[20 + dy : y + dy, x - 30 : x + 30] = 225
    for j in range(24, y - 4, 9):
        a[j + dy : j + dy + 4, x - 24 : x + (16 if j % 5 else -4)] = 15
    cv2.circle(a, (x + 20, 65 + dy), 7, (40, 40, 40), -1)
    return a


def test_interpolation_and_physical_coordinates():
    s = staff()
    assert s.level(0.25) == 175
    assert s.point(0.4) == (125, 270)
    assert s.level(logic.TOP) > s.level(logic.BOTTOM)
    with pytest.raises(ValueError, match="inside"):
        s.check(110, 700)


@pytest.mark.parametrize(
    "args",
    [
        ((20, 10), (20, 50), 200, 100, 20),
        ((20, 10), (20, 250), 100, 120, 20),
        ((20, 10), (20, 250), 200, 120, 2),
        ((20, 10), (20, 250), float("inf"), 120, 20),
    ],
)
def test_invalid_gauge(args):
    with pytest.raises(ValueError):
        logic.Staff(*args)


def test_contrast_and_no_texture():
    assert logic.boundary(np.zeros(450)) is None
    energy = np.r_[np.ones(275), np.zeros(175)]
    assert logic.boundary(energy) == pytest.approx(449 / 625)
    assert logic.boundary(energy * 45) == logic.boundary(energy)


def test_translation_dropout_and_recovery():
    probe = logic.Reader(staff())
    a = probe.read(scene())
    assert a.status == "estimated"
    assert a.cm == pytest.approx(128.5, abs=2)
    b = probe.read(scene(dx=5, dy=-3))
    assert b.cm == pytest.approx(a.cm)
    assert b.point == (a.point[0] + 5, a.point[1] - 3)
    dropout = probe.read(np.zeros_like(scene()))
    assert dropout.cm is None and dropout.point is None
    assert dropout.status == "weak match"
    assert probe.read(scene()) == a


def test_censored_estimates_never_clamp_to_limit():
    assert logic.Reader(staff()).read(np.zeros_like(scene())).status == "no dry pattern"
    for y in (270, 630):
        r = logic.Reader(staff()).read(scene(y))
        assert r.status == "outside band" and r.cm is None


def test_wrong_reference_size():
    with pytest.raises(ValueError, match="Reference size"):
        logic.Reader(staff(), np.zeros((4, 4), np.uint8)).read(scene())


def test_pattern_locates_edge_even_when_a_mirror_preserves_contrast():
    y = 432
    frame = scene(y)
    mirror = frame.copy()
    mirror[y:640] = frame[2 * y - 640 : y][::-1]
    reference = scene(645)[:, :, 0]
    reader = logic.Reader(staff(), dry_frame=reference)
    supported = reader.read(frame)
    assert supported.confidence == "strong"
    result = reader.read(mirror)
    assert result.cm == pytest.approx(staff().level((y - 20) / 625), abs=1)
    assert result.contrast_cm is None
    assert result.confidence == "review" and result.reason == "possible reflection"


def test_too_low_even_if_contrast_suggests_a_number():
    reader = logic.Reader(staff(), dry_frame=scene(645)[:, :, 0], dry_to_cm=134)
    assert reader.low_cm > 134
    result = reader.read(scene(467))
    assert result.cm is None and result.contrast_cm is not None
    assert result.status == "dry to limit" and result.confidence == "none"
    assert result.point is None


def test_reference_must_cover_a_useful_span():
    with pytest.raises(ValueError, match="dry"):
        logic.Reader(staff(), dry_frame=scene(645)[:, :, 0], dry_to_cm=190)
    with pytest.raises(ValueError, match="between"):
        logic.Reader(staff(), dry_frame=scene(645)[:, :, 0], dry_to_cm=50)
    reading = logic.Reader(staff()).read(scene())
    assert reading.confidence == "review" and reading.cm == reading.contrast_cm


def test_dry_file_and_scale_checks(tmp_path):
    mod = load_project_module("water-level-monitor", "pipeline")
    gauge = mod.Gauge(
        start=[125, 20], end=[125, 645], units="pixel", upper_cm=200, lower_cm=100, width_px=44
    )
    settings = dict(gauge=gauge, source="0", output_dir=tmp_path)
    with pytest.raises(ValueError, match="requires"):
        mod.WaterConfig(**settings, dry_to_cm=102)
    ref = tmp_path / "ref.png"
    assert cv2.imwrite(str(ref), scene(645))
    config = mod.WaterConfig(**settings, dry_reference=ref)
    assert config.reader(250, 700).read(scene()).confidence == "strong"
    with pytest.raises(ValueError, match="same dimensions"):
        config.reader(260, 700)


def test_pipeline_and_outputs(tmp_path):
    import csv

    from core.runner import run_pipeline
    from core.video import VideoWriter

    module = load_project_module("water-level-monitor", "pipeline")
    src = tmp_path / "fixture.mp4"
    with VideoWriter(src, fps=2) as out:
        out.write(scene())
        out.write(np.zeros_like(scene()))
        out.write(scene(y=420))
    config = module.WaterConfig(
        source=src,
        output_dir=tmp_path,
        review_frames=2,
        gauge=dict(
            units="pixel", start=[125, 20], end=[125, 645], upper_cm=200, lower_cm=100, width_px=44
        ),
    )
    pipe = module.WaterLevelPipeline(config)
    result = run_pipeline(pipe, src, tmp_path)
    assert result.summary["estimated"] == 2
    assert result.summary["review_frames"] == 2
    assert result.summary["missing"] == 1
    with result.extras["readings"].open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert rows[1]["level_cm"] == rows[1]["x_px"] == ""
    assert rows[2]["captured_at"] == "" and float(rows[2]["time_s"]) == 1
    assert float(rows[0]["level_cm"]) < float(rows[2]["level_cm"])
    for key in ("chart", "review"):
        assert cv2.imread(str(result.extras[key])) is not None
    with pytest.raises(ValueError, match="only match"):
        module.sample_clock(src)


def test_time_index_and_empty_measurements():
    from core.video import VideoInfo

    mod = load_project_module("water-level-monitor", "pipeline")
    config = mod.WaterConfig(
        source="0",
        output_dir=".",
        gauge=dict(start=[0.5, 0.1], end=[0.5, 0.95], upper_cm=200, lower_cm=100, width_px=24),
    )
    pipe = mod.WaterLevelPipeline(config)
    info = VideoInfo(250, 700, 25, None, True)
    pipe.start(info)
    pipe.process(np.zeros_like(scene()), 150)
    assert pipe.summary()["median_cm"] is None
    assert pipe.rows[0]["elapsed_s"] == 6
    pipe.start(info)
    assert not pipe.rows and not pipe.tiles
