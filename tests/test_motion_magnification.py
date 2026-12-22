"""Analytic signals, synthetic bright features and a video generated in a temporary directory."""

from __future__ import annotations

import csv
import json

import cv2
import numpy as np
import pytest
from conftest import load_project_module

from core.runner import run_pipeline
from core.video import VideoWriter

NAME = "motion-magnification"
logic = load_project_module(NAME)


def stripe(x, width=11):
    """Eight rows of light centred at x, with a slight tilt."""
    yy, xx = np.mgrid[:8, :width]
    return np.rint(28 + 95 * np.exp(-0.5 * ((xx - x - (yy - 3.5) * 0.15) / 0.95)**2)).astype(
        np.uint8
    )


def test_crop_and_row_background():
    assert logic.order_box((9, 8, 3, 1), 10, 9) == (3, 1, 9, 8)
    with pytest.raises(ValueError, match="within"):
        logic.order_box((-1, 0, 12, 3), 20, 20)
    with pytest.raises(ValueError, match="at least"):
        logic.order_box((0, 0, 3, 1), 20, 20)
    rows = np.arange(8)[:, None]
    assert logic.position(stripe(5.4) + rows) == pytest.approx(5.4, abs=0.03)
    assert logic.position(np.broadcast_to(rows, (8, 12))) is None


@pytest.mark.parametrize("hz,peak", [(2.37, 0.15), (6.23, 0.45)])
def test_frequency_uses_timestamps_even_with_dropped_frames(hz, peak):
    t = np.delete(np.arange(180) / 30, np.arange(0, 180, 5))
    x = [logic.position(stripe(5 + peak * np.sin(2 * np.pi * hz * sec))) for sec in t]
    result = logic.measure(t, x, 11, hz - 0.5, hz + 0.5, 6)
    assert result.hz == pytest.approx(hz, abs=0.003)
    assert result.peak_px == pytest.approx(peak, abs=0.01)
    assert result.gain == 6
    assert result.reason is None


def test_gain_only_changes_display_and_is_capped_at_edges():
    t = np.arange(100) / 20
    x = 2 + np.cos(2 * np.pi * t)
    low = logic.measure(t, x, 11, 0.75, 1.25, 1)
    high = logic.measure(t, x, 11, 0.75, 1.25, 12)
    assert low.hz == high.hz
    assert high.peak_px == low.peak_px
    assert 1 < high.gain < 12
    assert np.min(x + (high.gain - 1) * high.wave) >= -1e-6


def test_refuse_bad_data_instead_of_magnifying_noise():
    t = np.arange(120) / 20
    signal = np.cos(2 * np.pi * t)
    cases = [(np.ones(120), "motion too small"),
             (5 + signal * 0.003, "motion too small"),
             (np.random.default_rng(1).normal(5, 0.4, 120), "weak spectral peak"),
             ([3] * 119 + [None], "lost contrast")]
    for x, reason in cases:
        result = logic.measure(t, x, 11, 0.45, 1.5, 6)
        assert result.reason == reason
        assert not result.wave.any()
        assert result.gain == 1 and result.hz is None
    assert logic.measure(t[:8], signal[:8], 11, 1, 2, 6).reason == "too few frames"
    assert logic.measure(t, signal, 11, 10, 11, 6).reason == "sampling too slow"
    assert logic.measure(t[:40], signal[:40], 11, 0.7, 1.2, 6).reason == "fewer than 3 cycles"
    with pytest.raises(ValueError, match="timestamps"):
        logic.measure(t[::-1], signal, 11, 0.4, 1.5, 1)


def test_small_signal_needs_consistency_not_just_reduced_amplitude_threshold():
    t = np.arange(240) / 30
    tiny = 0.035 * np.cos(2 * np.pi * 2.8 * t)
    noise = np.random.default_rng(3407).normal(0, 0.012, len(t))
    x = 5 + tiny + noise
    fit = logic.measure(t, x, 11, 2.2, 3.3, 6)
    assert fit.split_check
    assert fit.hz == pytest.approx(2.8, abs=0.015)
    assert fit.peak_px == pytest.approx(0.035, abs=0.005)
    assert logic.measure(t, x, 11, 2.2, 3.3, 6, small_floor_px=0.04).hz is None
    for control in [noise, noise + tiny * (t < 4), noise + tiny * (t > 4)]:
        refused = logic.measure(t, 5 + control, 11, 2.2, 3.3, 6)
        assert refused.hz is None
        assert refused.gain == 1


def test_split_check_uses_shared_phase_and_both_halves():
    t = np.arange(240) / 24
    basis = np.column_stack((np.cos(2 * np.pi * t), np.sin(2 * np.pi * t)))
    signal = 0.04 * basis[:, 0]
    assert logic.coherent_halves(t, signal, basis, 1.0)
    assert not logic.coherent_halves(t, signal * np.sign(t - 5), basis, 1.0)
    assert not logic.coherent_halves(t, signal * np.where(t < 5, 0.2, 1), basis, 1.0)
    assert not logic.coherent_halves(t[:72], signal[:72], basis[:72], 1.0)


def test_rendering_uses_nearest_source_time():
    assert logic.display_counts(np.array([0.0, 0.03, 0.04, 0.3])).tolist() == [1, 0, 1, 2]
    assert logic.display_counts(np.array([0.0])).tolist() == [1]


def test_alias_is_not_resolvable_from_frames_alone():
    t = np.arange(120) / 30
    x = 5 + np.sin(2 * np.pi * 24 * t)
    result = logic.measure(t, x, 11, 5.5, 6.5, 6)
    assert result.hz == pytest.approx(6, abs=0.01)
    assert "15.00 Hz" in result.sampling_warning(6.5)
    assert "cannot rule" in result.sampling_warning(6.5)
    assert "excludes" in result.sampling_warning(20)


def test_rejects_realtime_bad_boxes_and_frequency_band(tmp_path):
    mod = load_project_module(NAME, "pipeline")
    settings = dict(source=tmp_path / "clip.mp4", output_dir=tmp_path, roi=(0.1, 0.2, 0.3, 0.4))
    assert mod.MotionConfig(**settings).pixels(101, 101) == (10, 20, 30, 40)
    for overrides in ({"source": 0}, {"low_hz": 30}, {"gain": 0}, {"roi": [0, 1, 2, 3]}):
        with pytest.raises(ValueError):
            mod.MotionConfig(**(settings | overrides))


@pytest.mark.parametrize("moving", [True, False])
def test_full_file_passes_and_exports(tmp_path, moving):
    mod = load_project_module(NAME, "pipeline")
    source = tmp_path / "wire.mp4"
    with VideoWriter(source, fps=16, crf=12) as writer:
        for i in range(42):
            image = np.full((64, 96), 28, np.uint8)
            if moving:
                image[20:28, 40:51] = stripe(5 + 0.65 * np.cos(np.pi * i / 4))
            writer.write(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))

    cfg = mod.MotionConfig(source=source, output_dir=tmp_path, roi=(40, 20, 50, 27),
                           low_hz=1.6, high_hz=2.4, units="pixel")
    pipeline = mod.MotionMagnificationPipeline(cfg)
    result = run_pipeline(pipeline, source, tmp_path, max_frames=40)
    summary = json.loads(result.summary_path.read_text())
    assert summary["frames_processed"] == summary["render"]["frames"] == 40
    assert summary["render"]["fps"] == pytest.approx(16)
    assert summary["roi_px_inclusive"] == [40, 20, 50, 27]
    assert "Aliasing" in summary["warning"]
    assert summary["half_rate_hz"] == 8
    assert not summary["band_limited_by_sampling"]
    assert result.video_path.is_file() and result.extras["charts"].is_file()
    with result.extras["motion"].open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 40
    assert float(rows[-1]["time_s"]) == pytest.approx(39 / 16)
    if moving:
        assert summary["frequency_hz"] == pytest.approx(2, abs=0.03)
        assert summary["peak_px"] == pytest.approx(0.65, abs=0.1)
        assert max(float(row["extra_shift_px"]) for row in rows) > 2
        assert result.extras["spectrum"].is_file()
    else:
        assert summary["frequency_hz"] is None
        assert summary["applied_gain"] == 1
        assert all(float(row["extra_shift_px"]) == 0 for row in rows)
