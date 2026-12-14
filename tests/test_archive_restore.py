"""Archive restore: model-free tests of the shot, repeat and keyframe logic, the colour handling
(including the tame step for dark clothes), the measurements, and end-to-end runs with fake
colour and upscale models.

No network is loaded: a fake colouriser returns a fixed chroma per shot (or a grey one, to test
the rescue of grey shots), and a fake upscaler repeats pixels.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import PROJECTS_DIR, load_project_module

from core.config import load_config
from core.runner import run_pipeline
from core.video import VideoInfo, VideoWriter, read_frames

logic = load_project_module("archive-restore", "logic")
pipeline_module = load_project_module("archive-restore", "pipeline")

RNG = np.random.default_rng(7)


def texture(seed: int, size=(120, 160)) -> np.ndarray:
    """A grey picture with structure at several scales (a 'scene')."""
    rng = np.random.default_rng(seed)
    coarse = cv2.resize(rng.uniform(0, 255, (6, 8)).astype(np.float32), size[::-1],
                        interpolation=cv2.INTER_CUBIC)
    fine = rng.normal(0, 12, size).astype(np.float32)
    return np.clip(coarse + fine, 0, 255).astype(np.uint8)


def shifted(image: np.ndarray, dx: int) -> np.ndarray:
    return np.roll(image, dx, axis=1)


# -- shots, repeats, keyframes ---------------------------------------------------------------


def test_first_frame_starts_a_shot_and_a_new_scene_is_a_cut():
    detector = logic.ShotDetector()
    a, b = texture(1), texture(2)
    assert detector.update(a).cut
    for dx in range(1, 7):  # a slow pan: no cuts
        assert not detector.update(shifted(a, dx)).cut
    assert detector.update(b).cut


def test_flicker_of_brightness_and_contrast_is_not_a_cut():
    detector = logic.ShotDetector()
    a = texture(3).astype(np.float32)
    detector.update(a.astype(np.uint8))
    for gain, offset in [(1.3, -20), (0.7, 30), (1.1, 5), (0.8, 10)]:
        frame = np.clip(a * gain + offset, 0, 255).astype(np.uint8)
        assert not detector.update(frame).cut


def test_repeated_film_frames_are_found_in_a_doubled_sequence():
    detector = logic.ShotDetector()
    base = texture(4)
    flags = []
    for k in range(12):  # film frames shown twice each, with a little codec noise
        picture = shifted(base, 3 * k)
        for _ in range(2):
            noisy = np.clip(picture + RNG.normal(0, 0.5, picture.shape), 0, 255).astype(np.uint8)
            flags.append(detector.update(noisy).repeat)
    # after a few frames of history every second showing is a repeat, no first showing is
    assert flags[8::2] == [False] * len(flags[8::2])
    assert all(flags[9::2])


def test_a_fade_to_black_does_not_start_shots():
    detector = logic.ShotDetector()
    a = texture(5).astype(np.float32)
    detector.update(a.astype(np.uint8))
    cuts = [detector.update((a * level).astype(np.uint8)).cut for level in (0.6, 0.3, 0.02, 0.01)]
    assert cuts == [False, False, False, False]


def test_keyframes_about_eight_a_second_never_on_repeats():
    scheduler = logic.KeyframeScheduler(fps=8)
    fps = 30.0
    keys = []
    for i in range(60):
        change = logic.FrameChange(cut=i == 0, repeat=i % 2 == 1)
        keys.append(scheduler.is_keyframe(i / fps, change))
    assert keys[0]
    assert not any(keys[1::2])
    assert 14 <= sum(keys) <= 16  # 2 s at 8 a second (every 4th frame here: 7.5)


def test_a_cut_or_a_surge_is_coloured_at_once():
    scheduler = logic.KeyframeScheduler(fps=8)
    assert scheduler.is_keyframe(0.0, logic.FrameChange(cut=True))
    assert not scheduler.is_keyframe(0.033, logic.FrameChange())
    assert scheduler.is_keyframe(0.066, logic.FrameChange(surge=True))
    assert scheduler.is_keyframe(0.1, logic.FrameChange(cut=True))


# -- colour -----------------------------------------------------------------------------------


def test_model_input_is_grey_rgb_in_zero_to_one():
    frame = cv2.cvtColor(texture(6, (480, 640)), cv2.COLOR_GRAY2BGR)
    x = logic.model_input(frame)
    assert x.shape == (1, 3, 256, 256) and x.dtype == np.float32
    assert 0.0 <= x.min() and x.max() <= 1.0
    assert np.allclose(x[0, 0], x[0, 1], atol=2e-3) and np.allclose(x[0, 1], x[0, 2], atol=2e-3)


def test_compose_keeps_the_full_resolution_lightness():
    grey = texture(7, (240, 320))
    full_l = logic.lightness(cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR))
    ab = np.zeros((256, 256, 2), np.float32)
    ab[..., 0], ab[..., 1] = 20.0, 30.0  # warm
    colour = logic.compose(full_l, ab)
    assert colour.shape == (240, 320, 3)
    assert np.abs(logic.lightness(colour) - full_l).mean() < 1.5
    b, g, r = (colour[..., i].astype(float).mean() for i in range(3))
    assert r > g > b


def test_tamer_tones_down_dark_pixels_linearly_and_keeps_light_ones():
    tamer = logic.ChromaTamer(dark_l=15, full_l=50, dark_scale=0.35, max_chroma=28)
    lum = np.array([[0.0, 15.0, 32.5, 50.0, 80.0]], np.float32)
    ab = np.zeros((1, 5, 2), np.float32)
    ab[..., 0], ab[..., 1] = 6.0, 8.0  # chroma 10, below the cap
    out = tamer(ab, lum)
    chroma = np.hypot(out[..., 0], out[..., 1])[0]
    # k = clip((L - 15) / 35, 0.35, 1): 0.35, 0.35, 0.5, 1, 1
    assert chroma == pytest.approx([3.5, 3.5, 5.0, 10.0, 10.0], abs=1e-4)
    assert out[0, 2, 0] / out[0, 2, 1] == pytest.approx(0.75)  # hue unchanged


def test_tamer_caps_strong_chroma_and_keeps_its_hue():
    tamer = logic.ChromaTamer(max_chroma=28)
    lum = np.full((2, 2), 80.0, np.float32)
    ab = np.zeros((2, 2, 2), np.float32)
    ab[0, 0] = (30.0, 40.0)  # chroma 50: capped
    ab[1, 1] = (-12.0, 16.0)  # chroma 20: left alone
    out = tamer(ab, lum)
    assert out[0, 0] == pytest.approx([16.8, 22.4], abs=1e-4)
    assert out[1, 1] == pytest.approx([-12.0, 16.0], abs=1e-4)
    assert out.shape == ab.shape and out.dtype == np.float32


def test_tamer_can_be_turned_off():
    ab = np.full((3, 3, 2), 50.0, np.float32)
    out = logic.ChromaTamer(enabled=False)(ab, np.zeros((3, 3), np.float32))
    assert np.array_equal(out, ab)


def test_compose_with_tamer_keeps_lightness_and_removes_red_from_a_dark_suit():
    suit = np.full((60, 80), 40, np.uint8)  # a dark suit, L about 16
    full_l = logic.lightness(cv2.cvtColor(suit, cv2.COLOR_GRAY2BGR))
    ab = np.zeros((256, 256, 2), np.float32)
    ab[..., 0], ab[..., 1] = 45.0, 15.0  # strong red, as DDColor paints dark clothes
    plain = logic.compose(full_l, ab)
    tamed = logic.compose(full_l, ab, logic.ChromaTamer())
    assert np.abs(logic.lightness(tamed) - full_l).mean() < 1.5
    assert logic.colourfulness(tamed) < 0.5 * logic.colourfulness(plain)
    assert np.array_equal(logic.compose(full_l, ab, logic.ChromaTamer(enabled=False)), plain)


def test_grey_shot_preparation_stretches_contrast_and_keeps_the_size():
    flat = (100 + texture(8, (120, 160)) * 0.2).astype(np.uint8)
    out = logic.prepare_grey_shot(cv2.cvtColor(flat, cv2.COLOR_GRAY2BGR))
    assert out.shape == (120, 160, 3)
    assert np.ptp(out) > 3 * np.ptp(flat) * 0.8


def test_smoother_averages_still_pixels_lets_moving_ones_through_and_resets():
    smoother = logic.ChromaSmoother(strength=0.3, motion_gate=8.0)
    still_l = np.full((4, 4), 50.0, np.float32)
    smoother.update(np.zeros((4, 4, 2), np.float32), still_l)
    moved_l = still_l.copy()
    moved_l[0, 0] = 70.0  # this pixel's picture changed a lot
    out = smoother.update(np.full((4, 4, 2), 10.0, np.float32), moved_l)
    assert out[1, 1, 0] == pytest.approx(3.0)  # 0.7 * 0 + 0.3 * 10
    assert out[0, 0, 0] == pytest.approx(10.0)  # taken as it is
    smoother.reset()
    assert smoother.update(np.full((4, 4, 2), 5.0, np.float32), still_l)[1, 1, 0] == 5.0


def test_one_grey_frame_does_not_switch_a_colourful_shot():
    policy = logic.GreyShotPolicy(threshold=8.0, window=3)
    assert [policy.check(c) for c in (30, 25, 5, 28, 24, 6)] == [False] * 6
    assert not policy.prepared


def test_grey_policy_switches_once_per_shot_and_resets_at_a_cut():
    policy = logic.GreyShotPolicy(threshold=8.0, window=3)
    assert [policy.check(c) for c in (20.0, 6.0, 5.0)] == [False, False, True]
    assert policy.prepared
    assert not policy.check(2.0)  # already prepared: no second rerun
    policy.on_cut()
    assert not policy.prepared
    assert not policy.check(3.0)  # a new shot needs three keyframes of its own
    disabled = logic.GreyShotPolicy(threshold=8.0, enabled=False)
    assert not any(disabled.check(1.0) for _ in range(5))


# -- measurements -----------------------------------------------------------------------------


def test_colourfulness_is_zero_for_grey_and_grows_with_colour():
    grey = cv2.cvtColor(texture(9), cv2.COLOR_GRAY2BGR)
    assert logic.colourfulness(grey) == pytest.approx(0.0, abs=1e-6)
    tinted = grey.copy()
    tinted[..., 2] = np.clip(tinted[..., 2].astype(int) + 40, 0, 255)
    assert logic.colourfulness(tinted) > 10


def test_noise_estimate_finds_the_added_noise():
    flat = np.full((240, 320), 128.0)
    for sigma in (2.0, 5.0, 10.0):
        noisy = np.clip(flat + RNG.normal(0, sigma, flat.shape), 0, 255)
        assert logic.noise_sigma(noisy) == pytest.approx(sigma, rel=0.1)


def test_sharpness_drops_with_blur():
    image = texture(10, (240, 320))
    assert logic.sharpness(cv2.GaussianBlur(image, (0, 0), 2)) < logic.sharpness(image) / 4


def test_chroma_flicker_only_counts_still_pixels():
    l0 = np.full((10, 10), 50.0)
    l1 = l0.copy()
    l1[:, :5] = 80.0  # left half moved
    a0 = np.zeros((10, 10, 2))
    a1 = a0.copy()
    a1[:, :5] = 30.0  # colour changed where it moved: not flicker
    a1[:, 5:, 0] = 2.0  # small change where still: flicker 2
    assert logic.chroma_flicker(a1, a0, l1, l0) == pytest.approx(2.0)
    assert logic.chroma_flicker(a1, a0, l0 + 50, l0) is None  # nothing still


def test_psnr_and_upscaling_helpers():
    image = cv2.cvtColor(texture(11), cv2.COLOR_GRAY2BGR)
    assert logic.psnr(image, image) == float("inf")
    up = logic.bicubic_unsharp(image, 4)
    assert up.shape == (480, 640, 3)
    rgb = image.astype(np.float32) / 255

    def fake_tile(tile):  # a "model" that repeats every pixel 4 x 4
        assert tile.shape == (128, 128, 3)
        return np.repeat(np.repeat(tile, 4, axis=0), 4, axis=1)

    tiled = logic.tile_upscale(rgb, fake_tile, tile=128, scale=4, pad=10)
    assert np.allclose(tiled, np.repeat(np.repeat(rgb, 4, axis=0), 4, axis=1))


def test_wipe_moves_and_splits_the_picture():
    assert logic.wipe_position(0.0, 100) == 50
    assert logic.wipe_position(2.0, 100, period=8.0) == 92
    assert logic.wipe_position(3.0, 100, fixed=0.25) == 25
    before, after = np.zeros((4, 10, 3), np.uint8), np.full((4, 10, 3), 100, np.uint8)
    out = logic.wipe(before, after, 5)
    assert out[0, 0, 0] == 0 and out[0, 9, 0] == 100 and out[0, 4, 0] == 255


def test_evenly_and_thin_out():
    assert logic.evenly(list(range(10)), 3) == [0, 4, 9]
    assert logic.evenly([1, 2], 5) == [1, 2]
    assert logic.thin_out(list(range(10)), 4) == [0, 4, 8]


# -- end to end with fake models --------------------------------------------------------------


class FakeColouriser:
    """Warm chroma for bright scenes, a grey result for the dark scene unless the input was
    prepared (stretched), like DDColor on the hard shots."""

    def __init__(self):
        self.calls = 0

    def predict(self, bgr):
        self.calls += 1
        mean = float(bgr.mean())
        ab = np.zeros((256, 256, 2), np.float32)
        if mean > 60:
            ab[..., 0], ab[..., 1] = 15.0, 25.0
        return ab


class FakeUpscaler:
    scale = 4

    def upscale(self, bgr):
        return cv2.resize(bgr, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)


def write_film(path: Path, fps: float = 30.0) -> None:
    """Two shots, each film frame shown twice: a bright panning scene, then a dark one."""
    bright, dark = texture(20, (240, 320)), (texture(21, (240, 320)) * 0.18 + 10)
    with VideoWriter(path, fps=fps) as writer:
        for k in range(20):
            frame = cv2.cvtColor(shifted(bright, 2 * k), cv2.COLOR_GRAY2BGR)
            writer.write(frame)
            writer.write(frame)
        for k in range(20):
            frame = cv2.cvtColor(shifted(dark.astype(np.uint8), 2 * k), cv2.COLOR_GRAY2BGR)
            writer.write(frame)
            writer.write(frame)


def make_config(tmp_path: Path, **updates):
    config = load_config(PROJECTS_DIR / "archive-restore" / "config.yaml",
                         pipeline_module.ArchiveRestoreConfig)
    config = config.model_copy(update={"output_dir": tmp_path / "out"})
    for section, values in updates.items():
        config = config.model_copy(update={
            section: getattr(config, section).model_copy(update=values)})
    return config


def test_end_to_end_with_fake_models(tmp_path: Path):
    source = tmp_path / "film.mp4"
    write_film(source)
    config = make_config(tmp_path, upscale={"enabled": True, "stills": 2},
                         colour={"grey_window": 3}, output={"sheet_frames": 4})
    colouriser = FakeColouriser()
    pipeline = pipeline_module.ArchiveRestorePipeline(config, colouriser=colouriser,
                                                      upscaler=FakeUpscaler())
    result = run_pipeline(pipeline, source, config.output_dir)
    s = result.summary
    assert s["frames"] == 80 and s["shots"] == 2
    assert s["cuts_s"] == [pytest.approx(40 / 30, abs=0.01)]
    assert 26 <= s["repeated_frames"] <= 40  # every second frame once history is filled
    assert s["prepared_shots"] == [2]  # the dark shot came out grey and was redone
    assert s["model_calls"]["prepared"] >= 2
    assert 6 <= s["keyframes_per_second"] <= 9
    assert colouriser.calls == s["model_calls"]["plain"] + s["model_calls"]["prepared"]
    assert 0 < s["grey_frames"] <= 12  # until three keyframes of the dark shot were grey
    assert [row["shot"] for row in result.table] == [1, 2]
    assert result.table[1]["model_input"].startswith("prepared")

    for label in ("colour", "frames", "json", "sheet", "upscale", "still1_compare",
                  "still1_esrgan", "still2_bicubic_unsharp"):
        assert result.extras[label].exists(), label
    rows = list(csv.DictReader(open(result.extras["frames"], encoding="utf-8")))
    assert len(rows) == 80 and {"time_s", "sharpness", "noise", "flicker_raw",
                                "flicker_smoothed", "colourfulness", "grey"} <= set(rows[0])
    assert len(json.loads(result.extras["json"].read_text(encoding="utf-8"))) == 80
    frames = list(read_frames(result.extras["colour"]))
    assert len(frames) == 80
    b, g, r = (frames[10][..., i].mean() for i in range(3))
    assert r > b  # the warm chroma is in the clean colour video
    assert cv2.imread(str(result.extras["sheet"])).shape[1] > 600
    upscale_rows = list(csv.DictReader(open(result.extras["upscale"], encoding="utf-8")))
    assert len(upscale_rows) == 2


def test_without_rescue_the_dark_shot_stays_grey(tmp_path: Path):
    source = tmp_path / "film.mp4"
    write_film(source)
    config = make_config(tmp_path, colour={"rescue_grey": False},
                         output={"colour_video": False, "show_panel": False})
    pipeline = pipeline_module.ArchiveRestorePipeline(config, colouriser=FakeColouriser())
    result = run_pipeline(pipeline, source, config.output_dir)
    assert result.summary["prepared_shots"] == []
    assert result.summary["grey_frames"] == 40
    assert "colour" not in result.extras


class DimColouriser(FakeColouriser):
    """Like FakeColouriser, but the dark scene gets a modest colour: clearly not grey as the
    model gives it (colourfulness about 12), below the grey threshold once tamed (about 5)."""

    def predict(self, bgr):
        ab = super().predict(bgr)
        if float(bgr.mean()) <= 60:
            ab[..., 0], ab[..., 1] = 8.0, 12.0
        return ab


def test_grey_test_looks_at_the_colour_before_the_tame_step(tmp_path: Path):
    source = tmp_path / "film.mp4"
    write_film(source)
    config = make_config(tmp_path, colour={"grey_window": 3},
                         output={"colour_video": False, "show_panel": False})
    pipeline = pipeline_module.ArchiveRestorePipeline(config, colouriser=DimColouriser())
    result = run_pipeline(pipeline, source, config.output_dir)
    s = result.summary
    assert s["prepared_shots"] == [] and s["model_calls"]["prepared"] == 0
    assert s["grey_frames"] == 0
    dark = [row for row in pipeline.rows if row["shot"] == 2]
    assert all(row["colourfulness"] < 8 <= row["colourfulness_untamed"] for row in dark)
    assert s["colourfulness_mean"] < s["colourfulness_untamed_mean"]


def test_without_tame_the_output_is_the_models_colour(tmp_path: Path):
    source = tmp_path / "film.mp4"
    write_film(source)
    config = make_config(tmp_path, tame={"enabled": False},
                         output={"colour_video": False, "show_panel": False})
    pipeline = pipeline_module.ArchiveRestorePipeline(config, colouriser=DimColouriser())
    result = run_pipeline(pipeline, source, config.output_dir)
    assert all(row["colourfulness"] == row["colourfulness_untamed"] for row in pipeline.rows)
    s = result.summary
    assert s["keyframe_colourfulness_tamed"] == s["keyframe_colourfulness_smoothed"]


def test_pipeline_start_resets_state_between_videos(tmp_path: Path):
    config = make_config(tmp_path, output={"colour_video": False})
    pipeline = pipeline_module.ArchiveRestorePipeline(config, colouriser=FakeColouriser())
    info = VideoInfo(width=320, height=240, fps=30.0, total_frames=4)
    for _ in range(2):
        pipeline.start(info)
        for i in range(4):
            out = pipeline.process(cv2.cvtColor(texture(30, (240, 320)), cv2.COLOR_GRAY2BGR), i)
            assert out.shape == (240, 320, 3)
        assert pipeline.summary()["frames"] == 4 and len(pipeline.shots) == 1


def test_default_config_loads_with_the_approved_settings():
    config = load_config(PROJECTS_DIR / "archive-restore" / "config.yaml",
                         pipeline_module.ArchiveRestoreConfig)
    assert config.model.weights == "ddcolor"
    assert config.colour.keyframe_fps == 8 and config.colour.smoothing == 0.3
    assert config.colour.rescue_grey and not config.upscale.enabled
    assert config.tame.enabled and config.tame.max_chroma == 28
    assert (config.tame.dark_l, config.tame.full_l, config.tame.dark_scale) == (15, 50, 0.35)
    assert config.upscale.weights == "real_esrgan_general_x4v3"
