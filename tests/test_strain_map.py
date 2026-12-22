"""Synthetic geometry and tracking tests, independent of any model or download."""

import numpy as np
import pytest
from conftest import load_project_module

logic = load_project_module("strain-map")


@pytest.fixture
def grid():
    image = np.zeros((1000, 400), np.uint8)
    image[:, 100:300] = 100
    p = logic.initial_grid(image)
    return p, np.ones(len(p), bool)


@pytest.mark.parametrize("scale", [1.0, 1.01, 1.25, 0.99])
def test_lengths_ignore_translation_and_rotation(grid, scale):
    p, good = grid
    q = (p * (1, scale)) @ np.array([[0, -1], [1, 0]]) + (2, 7)
    r = logic.measure(p, q, good, False)
    assert r.valid == 207 and r.spans == 9 and r.status == "measured"
    assert r.gauge == pytest.approx((scale - 1) * 100, abs=1e-5)
    np.testing.assert_allclose(r.local, (scale - 1) * 100, atol=1e-5)


@pytest.mark.parametrize("image", [np.zeros((500, 400)), np.ones((500, 400)), np.zeros((32, 30))])
def test_no_grid_without_edges(image):
    with pytest.raises(ValueError):
        logic.initial_grid(image)


def test_one_bad_point_invalidates_three_cells(grid):
    p, good = grid
    good[9 * 7 + 3] = False
    r = logic.measure(p, p, good, False)
    assert r.valid == 204 and np.isnan(r.local[5:8, 3]).all()
    assert r.gauge == 0


def test_five_spans_needed_even_on_nearly_full_grid(grid):
    p, good = grid
    good[:4] = False
    assert logic.measure(p, p, good, False).gauge == 0
    good[4] = False
    r = logic.measure(p, p, good, False)
    assert r.valid == 202 and r.spans == 4 and r.gauge is None and r.status == "few_spans"


def test_dark_gap_suppresses_overall_number(grid):
    p, good = grid
    r = logic.measure(p, p, good, True)
    assert r.valid == 207 and r.gauge is None and r.status == "dark_gap"


def test_patch_scales_use_only_valid_pairs_and_resist_outliers(grid):
    p, good = grid
    q = p * (0.94, 1.2) + (23, -12)
    q[::35] = np.nan
    q[::41] = 500
    good[3::19] = False
    assert logic.patch_scales(p, q, good) == pytest.approx((0.94, 1.2))


def test_patch_scales_fall_back_per_axis_without_inventing_support(grid):
    p, good = grid
    q = p * (0.94, 1.2)
    good[::9] = False  # No complete widths, but ample axial support.
    assert logic.patch_scales(p, q, good) == pytest.approx((1, 1.2))
    assert logic.patch_scales(p, -p, good) == (1, 1)
    good[:] = False
    assert logic.patch_scales(p, q, good) == (1, 1)
    assert logic.measure(p, q, good, False).valid == 0


def test_lost_middle_and_extreme_strain_are_not_interpolated(grid):
    p, good = grid
    good[9 * 10 : 9 * 13] = False
    r = logic.measure(p, p, good, False)
    assert r.valid == 162 and r.gauge is None and r.status == "sparse_grid"
    r = logic.measure(p, p * 2, np.ones_like(good), False)
    assert r.valid == 0 and r.gauge is None and np.isnan(r.local).all()


@pytest.fixture
def speckle():
    rng = np.random.default_rng(4)
    a = np.zeros((900, 420), np.uint8)
    a[:, 70:350] = rng.integers(45, 170, (900, 280), dtype=np.uint8)
    return a


@pytest.mark.parametrize("ratio", [1.0, 1.01])
def test_patch_tracking_after_known_translation_and_stretch(speckle, ratio):
    import cv2 as cv

    t = load_project_module("strain-map", "texture")
    affine = np.float32([[1, 0, 4], [0, ratio, 3 + (1 - ratio) * 450]])
    moved = cv.warpAffine(speckle, affine, (420, 900))
    reading = t.Tracker(speckle, "cpu").update(moved)
    # Single-pixel noise can make coarse pyramid levels lose matches on a tiny shift.
    # The reported gauge must respect the coverage rule on every OpenCV build.
    if reading.valid < 166:
        assert reading.gauge is None and reading.status == "sparse_grid"
    else:
        assert reading.gauge == pytest.approx((ratio - 1) * 100, abs=0.04)

    # Compare with a camera-like, spatially correlated pattern on the same grid.
    filtered = cv.GaussianBlur(speckle, (5, 5), 1.0)
    moved = cv.warpAffine(filtered, affine, (420, 900))
    reading = t.Tracker(filtered, "cpu").update(moved)
    assert reading.valid >= 200
    assert reading.gauge == pytest.approx((ratio - 1) * 100, abs=0.04)


def test_lost_reference_stays_lost_after_texture_returns(speckle):
    t = load_project_module("strain-map", "texture")
    tracker = t.Tracker(speckle, "cpu")
    assert tracker.update(np.zeros_like(speckle)).status == "dark_gap"
    r = tracker.update(speckle)
    assert r.gauge is None and r.valid == 0
    with pytest.raises(ValueError, match="dimensions"):
        tracker.update(speckle[:-1])


def test_scaled_patches_stay_centred_on_the_original_speckles():
    t = load_project_module("strain-map", "texture")
    y, x = np.indices((80, 80))
    first = np.uint8(x + 2 * y)
    points = np.float32([[34, 26], [51, 49]])
    patches = t.scaled_patches(first, points, 0.75, 1.25)
    assert patches.shape == (2, 25, 25)
    for patch, (cx, cy) in zip(patches, points.astype(int), strict=True):
        assert patch[12, 12] == first[cy, cx]
        assert patch[17, 9] == first[cy + 4, cx - 4]


def test_repeated_stretch_and_contraction_track_the_same_material(speckle):
    import cv2 as cv

    t = load_project_module("strain-map", "texture")
    first = cv.GaussianBlur(speckle, (5, 5), 1)
    tracker = t.Tracker(first, "cpu")
    for i in [*range(1, 21), *range(19, -1, -1)]:
        affine = np.float32([[1 - i * 0.003, 0, 0.63 * i], [0, 1 + i * 0.01, -4.5 * i]])
        reading = tracker.update(cv.warpAffine(first, affine, (420, 900)))
        assert reading.valid >= 195
        assert reading.gauge == pytest.approx(i, abs=0.08)
        assert np.nanmean(np.abs(reading.local - i)) < 0.5


def test_short_real_video_replay_and_blank_values(tmp_path, speckle):
    import csv

    import cv2 as cv

    from core.runner import run_pipeline
    from core.video import VideoWriter, video_info

    m = load_project_module("strain-map", "pipeline")
    source = tmp_path / "test.mp4"
    with VideoWriter(source, fps=12) as writer:
        for gray in [speckle, speckle, np.zeros_like(speckle), speckle]:
            writer.write(cv.cvtColor(gray, cv.COLOR_GRAY2BGR))
    cfg = m.StrainConfig(source=source, output_dir=tmp_path)
    pipe = m.StrainPipeline(cfg)
    result = run_pipeline(pipe, source, tmp_path, max_frames=3)
    assert video_info(result.video_path).total_frames == 3
    assert result.summary["sample"] is False
    assert result.summary["adapt_patches"] is True
    assert result.summary["reported"] == 1 and result.summary["withheld"] == 1
    assert result.summary["first_withheld"] == 2
    assert result.table[0]["status"] == "reference" and result.table[0]["gauge_percent"] is None
    assert result.table[-1]["gauge_percent"] is None
    with result.extras["cell readings"].open(encoding="utf8") as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == 414 and all(r["local_percent"] == "" for r in records[207:])
    first = run_pipeline(pipe, source, tmp_path, stem="reference", max_frames=1)
    assert first.summary["comparisons"] == 0 and first.summary["last_reported"] is None


def test_reject_webcam_and_unknown_devices(tmp_path):
    m = load_project_module("strain-map", "pipeline")
    with pytest.raises(ValueError, match="recorded"):
        m.StrainConfig(source="0", output_dir=tmp_path)
    with pytest.raises(ValueError):
        m.StrainConfig(source=tmp_path / "x.mp4", output_dir=tmp_path, device="cuda:5")
