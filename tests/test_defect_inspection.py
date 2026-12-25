"""defect-inspection: finding parts, cropping, scores, thresholds, the book, the events.

No network, no weights, no video file: the pipeline test runs on drawn frames with a fake
inspector that scores a crop by how much red it holds.
"""

from __future__ import annotations

import csv

import cv2
import numpy as np
import pytest
from conftest import REPO_ROOT, load_project_module

from core.config import load_config
from core.video import VideoInfo

logic = load_project_module("defect-inspection", "logic")
pipeline_module = load_project_module("defect-inspection", "pipeline")

BELT = (110, 112, 115)


# --------------------------------------------------------------------------- scores


def candle_image():
    """A bright disc with a dark wick on a dark cloth, and a small bright speck of lint."""
    image = np.full((80, 80, 3), 30, np.uint8)
    cv2.circle(image, (25, 25), 14, (200, 200, 200), -1)
    cv2.circle(image, (25, 25), 3, (20, 20, 20), -1)          # the wick
    image[60:66, 60:66] = 220                                  # lint: 36 px
    return image


def test_product_pixels_fill_the_candle_and_drop_specks():
    pixels = logic.product_pixels(candle_image(), min_gray=120, min_blob=0.01)
    assert pixels[25, 25] == 1                     # the wick is inside the candle
    assert pixels[25, 12] == 1                     # the rim
    assert pixels[62, 62] == 0                     # lint is not product (36 px < 64)
    assert pixels[25, 42] == 0                     # cloth 3 px beyond the rim ...
    assert logic.product_pixels(candle_image(), grow_px=5, min_blob=0.01)[25, 42] == 1  # grown
    assert not logic.product_pixels(np.zeros((40, 40, 3), np.uint8)).any()


def test_product_mask_counts_the_candle_patches_only_and_can_be_switched_off():
    image = candle_image()
    mask = logic.product_mask(image, (8, 8), min_gray=120, min_blob=0.01)   # 10 px patches
    assert mask[2, 2] and mask[1, 1] and mask[3, 3]
    assert not mask[6, 6]                          # the lint's patch
    assert not mask[0, 7] and not mask[7, 0]       # bare cloth
    assert logic.product_mask(image, (8, 8), min_gray=0).all()
    assert logic.product_mask(np.zeros_like(image), (8, 8)).all()  # nothing bright: all count


def test_masked_peak_ignores_hot_patches_outside_the_mask():
    patch_map = np.ones((4, 4), np.float32)
    patch_map[0, 0] = 9.0       # outside the mask
    patch_map[2, 3] = 3.0       # inside
    mask = np.zeros((4, 4), bool)
    mask[2:, 2:] = True
    heat = logic.heat_map(patch_map, (40, 40), sigma=0)
    score, (x, y) = logic.masked_peak(patch_map, mask, heat)
    assert score == 3.0
    assert x >= 20 and y >= 20       # the peak is in the masked quarter
    with pytest.raises(ValueError):
        logic.masked_peak(patch_map, mask[:2], heat)


def test_threshold_is_the_highest_held_out_good_score_times_the_margin():
    assert logic.calibrated_threshold([1.2, 1.5, 1.4]) == 1.5
    assert logic.calibrated_threshold([1.2, 1.5], margin=1.1) == pytest.approx(1.65)
    assert logic.calibrated_threshold([1.2], fixed=2.5) == 2.5
    with pytest.raises(ValueError):
        logic.calibrated_threshold([])


def test_calibration_outlier_points_at_a_lone_high_score():
    assert logic.calibration_outlier([1.4, 1.5, 1.45, 2.0]) == 3
    assert logic.calibration_outlier([1.4, 1.5, 1.45, 1.6]) is None
    assert logic.calibration_outlier([1.0, 3.0]) is None


def test_calibration_folds_deal_every_image_into_exactly_one_group():
    names = [f"good_{i:02d}.jpg" for i in range(12)][::-1]
    folds = logic.calibration_folds(names, 5)
    assert len(folds) == 5
    assert folds[0] == ["good_00.jpg", "good_05.jpg", "good_10.jpg"]   # dealt, not blocks
    assert sorted(sum(folds, [])) == sorted(names)
    assert logic.calibration_folds(["a.jpg", "b.jpg"], 5) == [["a.jpg"], ["b.jpg"]]
    with pytest.raises(ValueError):
        logic.calibration_folds(["a.jpg"], 5)
    with pytest.raises(ValueError):
        logic.calibration_folds(["a.jpg", "b.jpg"], 1)


def test_auroc():
    assert logic.auroc([1, 2, 3], [4, 5]) == 1.0
    assert logic.auroc([4, 5], [1, 2]) == 0.0
    assert logic.auroc([1, 1], [1, 1]) == 0.5


def test_heat_overlay_leaves_cool_areas_untouched():
    image = np.full((10, 10, 3), 100, np.uint8)
    heat = np.zeros((10, 10), np.float32)
    heat[5:, 5:] = 2.0
    out = logic.heat_overlay(image, heat, threshold=2.0, floor=0.6, opacity=0.6)
    assert (out[:5, :5] == 100).all()
    assert not (out[5:, 5:] == 100).all()


# --------------------------------------------------------------------------- parts


def belt_frame(width=400, height=200, parts=(), colour=(30, 30, 30)):
    frame = np.full((height, width, 3), BELT, np.uint8)
    frame[:20] = 20                      # machine frame, not belt
    for x0, y0, x1, y1 in parts:
        frame[y0:y1, x0:x1] = colour
    return frame


def zone(width=400, height=200):
    mask = np.zeros((height, width), np.uint8)
    mask[25:, :] = 1
    return mask


def test_estimate_belt_colour():
    frame = belt_frame(parts=[(10, 40, 60, 90)])
    assert logic.estimate_belt_bgr(frame, zone()) == BELT


def test_find_parts_inside_the_zone_only_and_drops_small_blobs():
    frame = belt_frame(parts=[(50, 40, 150, 140), (250, 40, 350, 140), (380, 50, 384, 54)])
    boxes = logic.find_parts(frame, BELT, 40, zone(), min_area=500, open_px=3)
    assert boxes == [(50, 40, 150, 140), (250, 40, 350, 140)]   # not the frame, not the speck


def test_size_check():
    assert logic.size_ok((0, 0, 100, 50), (100, 50), 0.15)
    assert logic.size_ok((0, 0, 110, 50), (100, 50), 0.15)
    assert not logic.size_ok((0, 0, 200, 50), (100, 50), 0.15)   # two parts touching


def test_centred_crop_is_always_the_taught_size_and_trimmed():
    frame = np.arange(200 * 300 * 3, dtype=np.uint32).reshape(200, 300, 3).astype(np.uint8)
    crop, (x0, y0) = logic.centred_crop(frame, (100, 50, 180, 130), (100, 100), trim=5)
    assert crop.shape == (90, 90, 3)
    assert (x0, y0) == (95, 45)
    assert (crop == frame[45:135, 95:185]).all()
    edge, (ex, ey) = logic.centred_crop(frame, (0, 0, 40, 40), (100, 100), trim=0)
    assert edge.shape == (100, 100, 3) and (ex, ey) == (-30, -30)   # padded at the edge
    assert logic.trimmed(np.zeros((20, 30)), 2).shape == (16, 26)


def test_whole_box_puts_back_the_side_cut_off_by_the_edge():
    view, seen = (0, 20, 400, 180), (150, 50, 250, 150)
    assert logic.whole_box((120, 50, 220, 150), seen, view) == (120, 50, 220, 150)
    assert logic.whole_box((0, 50, 70, 150), seen, view) == (-30, 50, 70, 150)      # left
    assert logic.whole_box((1, 50, 70, 151), seen, view) == (-30, 50, 70, 151)      # 1 px off
    assert logic.whole_box((360, 50, 400, 150), seen, view) == (360, 50, 460, 150)  # right
    assert logic.whole_box((120, 20, 220, 60), seen, view) == (120, -40, 220, 60)   # top
    assert logic.whole_box((120, 140, 220, 180), seen, view) == (120, 140, 220, 240)
    assert logic.whole_box((0, 50, 400, 150), seen, view) == (0, 50, 400, 150)      # both


def test_leaving_box_is_the_rest_of_the_part_at_the_same_edge():
    view, last = (0, 0, 400, 200), (0, 50, 50, 150)
    rest, following, speck = (0, 50, 30, 150), (45, 50, 145, 150), (0, 10, 12, 30)
    assert logic.leaving_box(last, [speck, rest, following], view) == rest
    assert logic.leaving_box(last, [speck, following], view) is None
    assert logic.leaving_box((150, 50, 250, 150), [(140, 50, 180, 150)], view) is None


def test_book_counts_yield_and_relabels_without_rerunning():
    book = logic.InspectionBook()
    book.add(10, 0.4, 1, 1.2, 2.0, (5, 5), (0, 0, 10, 10))
    book.add(20, 0.8, 2, 2.5, 2.0, (5, 5), (0, 0, 10, 10))
    book.add(30, 1.2, 3, 1.0, 2.0, (5, 5), (0, 0, 10, 10), size_fits=False)
    assert book.counts() == {"inspected": 3, "passed": 1, "rejected": 2, "yield_pct": 33.3}
    assert [r["reasons"] for r in book.rows()] == ["", "score", "size"]
    assert book.counts(3.0)["rejected"] == 1          # only the size reject is left
    assert book.counts(1.1)["rejected"] == 3
    assert book.rows(1.1)[0]["verdict"] == "reject"
    assert book.parts[0].rejected is False              # the stored verdicts are unchanged


# --------------------------------------------------------------------------- the pipeline


class FakeInspector:
    """Scores a crop by its share of red pixels: a "defect" is a red mark on the part."""

    part_size = (100, 100)
    trim = 2
    device = "cpu"

    def __init__(self) -> None:
        self.threshold = 1.0
        self.info = {"backbone": "fake"}

    def set_threshold(self, margin=1.0, fixed=None):
        self.threshold = fixed if fixed is not None else 0.5 * margin
        return self.threshold

    def score(self, crop):
        red = (crop[..., 2] > 200) & (crop[..., 0] < 50)
        heat = red.astype(np.float32)
        ys, xs = np.nonzero(red) if red.any() else ([0], [0])
        return logic.PartScore(float(red.mean() * 20), heat, (int(xs[0]), int(ys[0])))


class Recorder:
    enabled = True

    def __init__(self):
        self.events = []

    def emit(self, event):
        self.events.append(event)


def make_config(tmp_path):
    config = load_config(REPO_ROOT / "projects/defect-inspection/config.yaml",
                         pipeline_module.DefectInspectionConfig)
    belt = config.belt.model_copy(update={"zone": config.belt.zone.model_copy(update={
        "points": [(0.0, 0.15), (1.0, 0.15), (1.0, 0.95), (0.0, 0.95)]})})
    return config.model_copy(update={"belt": belt, "output_dir": tmp_path, "events": None})


@pytest.mark.parametrize("step", [-10, 10])      # out over the left edge, over the right edge
def test_heat_map_and_ring_stay_on_a_part_cut_off_by_the_edge(tmp_path, monkeypatch, step):
    pipe = pipeline_module.DefectInspectionPipeline(make_config(tmp_path),
                                                    inspector=FakeInspector())
    pipe.events = Recorder()
    pipe.start(VideoInfo(width=400, height=200, fps=10, total_frames=None))
    rings, heats, tags = [], [], []
    monkeypatch.setattr(pipeline_module, "_peak_ring", lambda image, point: rings.append(point))
    monkeypatch.setattr(pipeline_module._HeatLayer, "blend",
                        lambda self, scene, x, y: heats.append((x, y)))
    monkeypatch.setattr(pipeline_module, "draw_tag",
                        lambda scene, label, centre, color: tags.append(centre))
    spot = 40                                       # the defect: a red mark 40 px into the part
    drawn_cut = 0
    for index in range(60):
        x = (420 if step < 0 else -120) + step * index
        frame = np.full((200, 400, 3), BELT, np.uint8)
        frame[:20] = 20
        frame[50:150, max(0, x):max(0, x + 100)] = (30, 30, 30)
        frame[90:110, max(0, x + spot):max(0, x + spot + 20)] = (0, 0, 255)
        rings.clear()
        heats.clear()
        tags.clear()
        pipe.process(frame, index)
        in_sight = min(400, x + 100) - max(0, x)
        if not pipe.book.parts or in_sight < 10:    # not inspected yet, or gone
            continue
        assert heats == [(x + 2, 52)]                # 2 = the trim
        assert rings[-1] == (x + spot, 90)           # (the ones before: the evidence pictures)
        assert tags == ([(x + 50, 126)] if 0 <= x + 50 < 400 else [])   # goes with the part
        drawn_cut += in_sight < 100
    assert drawn_cut == 9                           # 90, 80 ... 10 px left in sight
    assert pipe.summary()["inspected"] == 1         # what is left is not a new part


def test_pipeline_inspects_each_part_once_and_rejects_the_marked_one(tmp_path):
    pipe = pipeline_module.DefectInspectionPipeline(make_config(tmp_path),
                                                    inspector=FakeInspector())
    recorder = Recorder()
    pipe.events = recorder
    pipe.start(VideoInfo(width=400, height=200, fps=10, total_frames=None))
    speed, pitch = 20, 160
    for index in range(40):                         # three parts move right to left
        frame = np.full((200, 400, 3), BELT, np.uint8)
        frame[:20] = 20
        for k in range(3):
            x = 420 + k * pitch - speed * index
            if x + 100 <= 0 or x >= 400:
                continue
            a, b = max(0, x), min(400, x + 100)
            frame[50:150, a:b] = (30, 30, 30)
            if k == 1:                              # the defect: a red spot on part 2
                spot = frame[90:110, max(0, x + 40):max(0, x + 60)]
                spot[:] = (0, 0, 255)
        out = pipe.process(frame, index)
        assert out.shape == frame.shape
    summary = pipe.summary()
    assert summary["inspected"] == 3
    assert summary["rejected"] == 1
    assert [r["part"] for r in summary["rejects"]] == [2]
    types = [e.type for e in recorder.events]
    assert types == ["part_passed", "part_rejected", "part_passed"]
    reject = recorder.events[1]
    assert reject.severity == "warning" and reject.box is not None
    heat = reject.extras["heat_map"]               # the part as seen and its heat map, captioned
    assert heat.shape[1] == 2 * (100 - 2 * 2) and heat.shape[0] > 100 - 2 * 2
    assert not recorder.events[0].extras            # passes carry no images
    assert reject.values["score"] > reject.values["threshold"]
    assert reject.values["reasons"] == ["score"]
    assert recorder.events[0].evidence is False
    assert [row["parts"] for row in pipe.table()] == [2, 1, 3]

    extras = pipe.finish(tmp_path, "clip")
    assert recorder.events[-1].type == "yield_report"
    assert recorder.events[-1].values["yield_pct"] == 66.7
    with extras["parts"].open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["verdict"] for row in rows] == ["pass", "reject", "pass"]
    assert not (tmp_path / "clip_rejects").exists()   # heat maps travel with the events
    counts, _ = pipe.relabel(100.0)
    assert counts["rejected"] == 0
