"""Analytic camera orbits. No input data, weights or SfM installation required."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from core.projects import load_project_module

logic = load_project_module("scan-coverage", "logic")
pipeline = load_project_module("scan-coverage")
foreground = load_project_module("scan-coverage", "foreground")


def test_foreground_drops_islands_and_trims_the_border():
    raw = np.zeros((100, 120), np.uint8)
    raw[20:80, 30:90] = 1
    raw[1:14, 1:15] = 1
    mask = foreground.central_mask(raw)
    assert mask[50, 60] == 255
    assert mask[20, 60] == mask[6, 9] == 0
    raw[20:80, 30:90] = 0
    assert not foreground.central_mask(raw).any()


def test_mask_preview_round_trip():
    mask = np.zeros(foreground.SHAPE, np.uint8)
    mask[3:21, 13:180] = 255
    encoded = foreground.encode_preview(mask)
    assert np.array_equal(foreground.decode_preview(encoded), mask > 0)
    with pytest.raises(ValueError, match="preview size"):
        foreground.decode_preview("AAAA")


def test_masks_available_even_if_neither_reconstruction_succeeds():
    photos = [None, np.zeros((124, 220, 3), dtype=np.uint8)]
    html = pipeline.viewer("wood", [None, None], photos, [], photos)
    assert '"views":[null,null]' in html
    assert '"masked":[null,"' in html
    assert "WoodenBox" in html and "Buddha Dataset" not in html
    legacy = pipeline.viewer("custom", [None, None], photos, [])
    assert '"masked":null' in legacy
    assert "WoodenBox" not in legacy


def test_small_detail_gets_box_prompt_and_missing_subject_stays_black():
    small = np.zeros((100, 160, 3), dtype=np.uint8)
    calls = []

    class FakeModel:
        def predict(self, image, **kwargs):
            calls.append(kwargs)
            raw = np.zeros(image.shape[:2], np.uint8)
            r = 30 if "bboxes" in kwargs else 8
            raw[50 - r : 50 + r, 80 - r : 80 + r] = 1
            tensor = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: raw))
            masks = SimpleNamespace(data=[tensor])
            return [SimpleNamespace(masks=masks)]

    output = foreground.choose_mask(FakeModel(), small, "cpu")
    assert output[50, 60] == 255
    assert len(calls) == 2 and "bboxes" not in calls[0]
    assert calls[1]["bboxes"] == [40, 15, 120, 85]
    empty = SimpleNamespace(predict=lambda *a, **kw: [SimpleNamespace(masks=None)])
    assert not foreground.choose_mask(empty, small, "cpu").any()


def cameras():
    angle = np.deg2rad([0, 60, 120, 180, 240, 300])
    centres = np.column_stack([np.cos(angle), np.sin(angle), np.full(6, 0.2)])
    return [
        [i, *(4 * c + np.array([2, 1, 3])), *(-c / np.linalg.norm(c))]
        for i, c in enumerate(centres, 1)
    ]


def test_gap_crosses_anchor():
    assert logic.largest_gap([210, 350, 150, 270]) == (350, 160)
    assert logic.largest_gap([0, 90, 180, 270]) == (0, 90)


def test_bad_model_has_no_angle_or_view():
    case = dict(cameras=cameras(), tracks=200, mean_error_px=0.3, points=[])
    row, view = pipeline.analyse(case, "after", set(range(1, 7)), {1, 2, 3, 4})
    assert view is None
    assert row["gap_deg"] is row["start_deg"] is row["end_deg"] is None
    assert row["status"] != "OK"


def test_partial_cannot_reuse_hidden_cameras():
    case = dict(cameras=cameras(), tracks=200, mean_error_px=0.3, points=[])
    with pytest.raises(ValueError, match="excluded"):
        pipeline.analyse(case, "before", set(range(1, 6)), {1, 2, 3, 4})


def test_wrong_reel_and_incomplete_input_fail_closed(tmp_path):
    video, scan = tmp_path / "sample.mp4", tmp_path / "scan.json"
    payload = b"expected reel"
    scan.write_text(
        json.dumps(
            dict(
                sha256=hashlib.sha256(payload).hexdigest(),
                count=5,
                source="custom",
                ring=[1, 2, 3, 4],
                added=[5],
            )
        )
    )
    review = pipeline.ScanPipeline(
        pipeline.ScanConfig(source=video, reconstruction=scan, output_dir=tmp_path)
    )
    review.start(SimpleNamespace(realtime=False))
    video.write_bytes(b"different reel")
    with pytest.raises(ValueError, match="different video"):
        next(review.render(video))
    video.write_bytes(payload)
    with pytest.raises(ValueError, match="entire photo reel"):
        next(review.render(video))


def test_gap_only_counts_ring_positions():
    whole = logic.measure(cameras(), set(range(1, 7)), 100, 80)
    assert whole.gap == pytest.approx(60.0)
    assert np.allclose(whole.centre, [2, 1, 3])
    reduced = logic.measure(cameras(), {1, 2, 5, 6}, 100, 80)
    assert reduced.start == pytest.approx(60.0)
    assert reduced.gap == pytest.approx(180.0)


def test_no_gap_for_background_or_missing_ring():
    with pytest.raises(logic.UnreliableOrbit, match="central"):
        logic.measure(cameras(), {1, 2, 3, 4}, 200, 55)
    with pytest.raises(logic.UnreliableOrbit, match="Missing"):
        logic.measure(cameras(), {1, 2, 3, 9}, 200, 180)
    with pytest.raises(logic.UnreliableOrbit, match="parallel"):
        logic.measure([[i, *cameras()[0][1:]] for i in range(1, 5)], {1, 2, 3, 4}, 200, 180)


@pytest.mark.parametrize("added", [[], [1], [9], [5, 5], [2, 3]])
def test_check_input_sets(added):
    with pytest.raises(ValueError):
        logic.selections(6, [1, 2, 3, 4, 5], added)
    assert logic.selections(6, [1, 2, 3, 4, 5], [5, 6]) == ({1, 2, 3, 4}, set(range(1, 7)))
