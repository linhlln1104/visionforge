"""drone-mosaic without weights: SuperPoint post-processing, matching, similarity fits, the
transform chain, the growing mosaic, vehicles on the map, and an end-to-end run on a synthetic
flight over a random texture (OpenCV SIFT as the matcher, a fake detector)."""

from __future__ import annotations

import csv
import json
import math

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import load_project_module

from core.config import ModelConfig, load_config
from core.runner import run_pipeline
from core.video import VideoWriter

logic = load_project_module("drone-mosaic", "logic")
features = load_project_module("drone-mosaic", "features")
project = load_project_module("drone-mosaic", "pipeline")
backend = load_project_module("drone-mosaic", "backend")
render = load_project_module("drone-mosaic", "render")

CORNERS = backend.CORNERS


def texture(width: int, height: int, seed: int = 0) -> np.ndarray:
    """A blurred random colour texture: plenty of corners for SIFT, nothing repeats."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 256, (height // 4, width // 4, 3), dtype=np.uint8)
    image = cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(image, (3, 3), 0)


# --- SuperPoint post-processing -----------------------------------------------------------


def test_nms_keeps_local_maxima_and_suppresses_neighbours():
    scores = np.zeros((40, 40), np.float32)
    scores[10, 10] = 0.9
    scores[11, 12] = 0.5   # within radius 4 of the stronger peak: suppressed
    scores[30, 30] = 0.4   # far away: kept
    kept = logic.superpoint_nms(scores, radius=4)
    assert kept[10, 10] == pytest.approx(0.9)
    assert kept[11, 12] == 0
    assert kept[30, 30] == pytest.approx(0.4)


def test_sample_descriptors_reads_the_right_cell_and_normalises():
    dense = np.zeros((3, 4, 5), np.float32)
    dense[:, 2, 3] = [3.0, 4.0, 0.0]
    # Pixel centre of descriptor cell (x=3, y=2) at stride 8: (3 * 8 + 3.5, 2 * 8 + 3.5).
    desc = logic.sample_descriptors(np.array([[27.5, 19.5]]), dense)
    np.testing.assert_allclose(desc[0], [0.6, 0.8, 0.0], atol=1e-6)


def test_extract_keypoints_border_threshold_and_top_k():
    scores = np.zeros((64, 64), np.float32)
    for (y, x), value in {(2, 30): 0.9, (20, 20): 0.8, (40, 40): 0.7, (50, 10): 0.0005}.items():
        scores[y, x] = value
    dense = np.ones((4, 8, 8), np.float32)
    keypoints, values, descriptors = logic.extract_keypoints(scores, dense, top_k=1)
    # (2, 30) is in the 4-pixel border, (50, 10) is under the threshold, top_k keeps the best.
    np.testing.assert_array_equal(keypoints, [[20, 20]])
    assert values[0] == pytest.approx(0.8)
    np.testing.assert_allclose(np.linalg.norm(descriptors, axis=1), 1.0, atol=1e-6)


def test_mutual_nearest_keeps_only_mutual_pairs():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(6, 16)).astype(np.float32)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    order = np.array([3, 0, 5, 1, 4, 2])
    b = a[order]
    pairs = logic.mutual_nearest(a, b)
    assert sorted(map(tuple, pairs)) == sorted((int(order[j]), j) for j in range(6))
    # A second copy of a[0] in b makes b's two copies compete: only one stays mutual.
    pairs = logic.mutual_nearest(a[:1], np.vstack([a[0], a[0] * 0.99 + 0.001]))
    assert len(pairs) == 1
    assert logic.mutual_nearest(a[:0], b).shape == (0, 2)


# --- transforms -----------------------------------------------------------------------------


def test_fit_similarity_recovers_motion_despite_outliers():
    rng = np.random.default_rng(2)
    truth = logic.similarity_matrix(1.05, 7.0, 30.0, -12.0)
    new = rng.uniform(0, 600, (200, 2))
    ref = logic.transform_points(truth, new)
    ref[:40] += rng.uniform(40, 120, (40, 2))       # 20 % wrong matches
    matrix, inliers = logic.fit_similarity(ref, new, threshold=2.0)
    np.testing.assert_allclose(matrix, truth, atol=1e-3)
    assert not inliers[:40].any()
    assert inliers[40:].all()
    assert logic.fit_similarity(ref[:3], new[:3])[0] is None


def test_similarity_parameters_round_trip_and_interpolation():
    matrix = logic.similarity_matrix(0.9, -30.0, 5.0, 6.0)
    assert logic.similarity_params(matrix) == pytest.approx((0.9, -30.0, 5.0, 6.0))
    # A positive angle turns the image counter-clockwise on screen (y points down).
    turned = logic.transform_points(logic.similarity_matrix(1, 90, 0, 0), [[1.0, 0.0]])
    np.testing.assert_allclose(turned, [[0.0, -1.0]], atol=1e-12)
    a = logic.similarity_matrix(1.0, 170.0, 0.0, 0.0)
    b = logic.similarity_matrix(2.0, -170.0, 10.0, 20.0)
    mid = logic.similarity_params(logic.interpolate_similarity(a, b, 0.5))
    assert mid[0] == pytest.approx(1.5)
    assert abs(abs(mid[1]) - 180.0) < 1e-6           # the short way round, not through 0
    assert mid[2:] == pytest.approx((5.0, 10.0))


def test_chain_composes_steps_and_falls_back_on_weak_pairs():
    step = logic.similarity_matrix(1.0, 0.0, 0.0, -10.0)   # the drone flies up 10 px a step
    chain = logic.TransformChain(min_inliers=15)
    chain.add(0)
    chain.add(5, step, matches=100, inliers=90)
    weak = chain.add(10, logic.similarity_matrix(3.0, 45, 500, 500), matches=20, inliers=5)
    chain.add(15, None)
    assert weak.fallback and chain.fallbacks == [10, 15]
    for k, keyframe in enumerate(chain.keyframes):
        np.testing.assert_allclose(keyframe.transform[:2, 2], [0, -10 * k])
    np.testing.assert_allclose(chain.at(7)[:2, 2], [0, -14])         # interpolated
    np.testing.assert_allclose(chain.at(-3), np.eye(3))               # before the first
    np.testing.assert_allclose(chain.at(20)[:2, 2], [0, -40])         # extrapolated
    np.testing.assert_allclose(chain.at(100)[:2, 2], [0, -50])        # capped
    assert chain.scale_drift() == pytest.approx(1.0)
    np.testing.assert_allclose(chain.centres((100, 50))[:, 1], [25, 15, 5, -5])


# --- the mosaic -----------------------------------------------------------------------------


def test_mosaic_reassembles_a_scene_and_grows_in_every_direction():
    scene = texture(400, 300)
    canvas = logic.MosaicCanvas(scale=1.0, margin=16)
    # Frame 2 sits up and left of frame 1, so the canvas must grow towards negative map x, y.
    placements = [(150, 120), (40, 30), (250, 180)]
    for x, y in placements:
        crop = scene[y:y + 100, x:x + 140]
        transform = logic.similarity_matrix(1, 0, x - 150, y - 120)
        assert canvas.add(crop, transform)
    x0, y0, x1, y1 = canvas.covered_box()
    assert (x1 - x0, y1 - y0) == (350, 250)
    origin = canvas.to_canvas([[-110, -90]])[0].astype(int)   # scene (40, 30) on the canvas
    piece = canvas.image[origin[1]:origin[1] + 250, origin[0]:origin[0] + 350]
    expected = scene[30:280, 40:390]
    painted = canvas.painted()[origin[1]:origin[1] + 250, origin[0]:origin[0] + 350]
    assert np.abs(piece[painted].astype(int) - expected[painted]).max() <= 1


def test_mosaic_takes_each_pixel_from_the_nearest_frame_centre():
    canvas = logic.MosaicCanvas(margin=0)
    red = np.full((100, 100, 3), (0, 0, 255), np.uint8)
    blue = np.full((100, 100, 3), (255, 0, 0), np.uint8)
    canvas.add(red, np.eye(3))
    canvas.add(blue, logic.similarity_matrix(1, 0, 60, 0))
    row = canvas.image[50]
    # Centres at x = 50 and x = 110: the seam is half way, at x = 80.
    assert (row[61:79] == (0, 0, 255)).all()
    assert (row[81:100] == (255, 0, 0)).all()


def test_mosaic_refuses_a_runaway_frame():
    canvas = logic.MosaicCanvas(margin=0, max_megapixels=0.05)
    frame = np.zeros((100, 100, 3), np.uint8)
    assert canvas.add(frame, np.eye(3))
    assert not canvas.add(frame, logic.similarity_matrix(1, 0, 5000, 0))
    assert canvas.refused == 1 and canvas.frames == 1


# --- vehicles on the map --------------------------------------------------------------------


def track(frames, positions, length=40.0, class_id=10, confidence=0.8) -> np.ndarray:
    positions = np.broadcast_to(np.asarray(positions, float), (len(frames), 2))
    return np.column_stack([frames, positions, np.full(len(frames), length),
                            np.full(len(frames), class_id), np.full(len(frames), confidence)])


def test_parked_tracks_merge_by_map_position_but_never_when_seen_together():
    frames_a, frames_b = np.arange(0, 20), np.arange(30, 50)
    tracks = {
        1: track(frames_a, (100, 100)),              # a parked car ...
        2: track(frames_b, (105, 98)),               # ... lost and found again: same car
        3: track(frames_a, (100, 118)),              # its neighbour, side by side: another car
        4: track(np.arange(0, 30), np.column_stack([np.arange(30) * 10.0, np.full(30, 300)])),
        5: track(np.arange(0, 4), (500, 500)),       # too short: flicker
    }
    objects, length = logic.build_map_objects(tracks, min_frames=8)
    assert length == pytest.approx(40.0)
    parked = [o for o in objects if o.kind == "parked"]
    moving = [o for o in objects if o.kind == "moving"]
    assert sorted(o.track_ids for o in parked) == [[1, 2], [3]]
    assert [o.track_ids for o in moving] == [[4]]
    assert moving[0].travelled > 100 and len(moving[0].path) == 30
    assert [o.id for o in parked] == [1, 2] and moving[0].id == 1


def test_cut_off_sightings_do_not_make_a_parked_car_move():
    frames = np.arange(20)
    whole = track(frames[:12], (200, 200))
    # Leaving the frame, the box shrinks and its centre slides 30 px (most of a car length).
    cut = track(frames[12:], np.column_stack([np.full(8, 200.0), 200 + 4.0 * np.arange(8)]),
                length=25.0)
    points = np.vstack([np.column_stack([whole, np.ones(12)]),
                        np.column_stack([cut, np.zeros(8)])])
    objects, length = logic.build_map_objects({1: points}, min_frames=8)
    assert [o.kind for o in objects] == ["parked"] and objects[0].frames == 20
    assert (objects[0].x, objects[0].y) == (200, 200) and length == 40
    # A car never seen whole is still placed, from what there is.
    objects, _ = logic.build_map_objects({2: np.column_stack([cut, np.zeros(8)])}, min_frames=8)
    assert len(objects) == 1


def test_map_objects_vote_on_class_by_confidence():
    frames = np.arange(10)
    points = np.vstack([track(frames, (0, 0), class_id=9, confidence=0.9),
                        track(frames + 10, (0, 0), class_id=10, confidence=0.3)])
    objects, _ = logic.build_map_objects({1: points}, min_frames=5)
    assert objects[0].class_id == 9


def test_track_log_projects_onto_the_map_and_sums_detections():
    log = logic.TrackLog()
    for frame in range(3):
        log.count_detections(frame, 2)
        log.add(frame, np.array([[10.0, 20.0]]), np.array([30.0]), np.array([7]),
                np.array([10]), np.array([0.9]))
    assert log.detections_summed == 6
    shifts = {f: logic.similarity_matrix(2.0, 0, 0, -5.0 * f) for f in range(3)}
    on_map = log.on_map(lambda f: shifts[f])
    np.testing.assert_allclose(on_map[7][:, 1:4], [[20, 40, 60], [20, 35, 60], [20, 30, 60]])
    np.testing.assert_allclose(on_map[7][:, 6], 1.0)


# --- extractors -----------------------------------------------------------------------------


def test_sift_matches_a_shifted_view():
    scene = texture(700, 400, seed=3)
    a, b = scene[50:350, 0:500], scene[30:330, 40:540]     # b is a shifted 40 px right, 20 up
    sift = features.OpenCVExtractor("sift", width=640)
    fa, fb = sift.extract([a, b])
    ref, new = sift.match(fa, fb)
    matrix, inliers = logic.fit_similarity(ref, new)
    assert inliers.sum() > 50
    np.testing.assert_allclose(matrix[:2, 2], [40, -20], atol=0.5)


class FakeSession:
    """Stands in for the SuperPoint ONNX session: one keypoint at a known place per image."""

    def __init__(self) -> None:
        self.calls = 0

    def run(self, names, inputs):
        self.calls += 1
        assert inputs["image_a"].shape == (1, 3, 480, 640)
        scores = np.zeros((1, 480, 640), np.float32)
        scores[0, 100, 200] = 0.9
        dense = np.ones((1, 256, 60, 80), np.float32)
        return scores, dense, scores.copy(), dense.copy()


def test_superpoint_runs_frames_in_pairs_and_maps_keypoints_back():
    session = FakeSession()
    extractor = features.SuperPointExtractor(session)
    frames = [np.zeros((720, 1280, 3), np.uint8)] * 3
    out = extractor.extract(frames)
    assert session.calls == 2 and len(out) == 3
    # Pixel (200, 100) of the 640x480 input is (400.5, 150.25) in a 1280x720 frame.
    np.testing.assert_allclose(out[2].keypoints, [[400.5, 150.25]])


# --- end to end -------------------------------------------------------------------------------

CARS = [(260.0, 300.0), (300.0, 420.0), (200.0, 200.0)]   # parked cars, scene pixels


class FakeObb:
    """A detector that knows where the parked cars are in the scene and where the frame is."""

    class_names = {9: "large vehicle", 10: "small vehicle"}
    device = "cpu"

    def __init__(self, offsets: list[tuple[int, int]], size: tuple[int, int]) -> None:
        self.offsets, self.size = offsets, size
        self.config = ModelConfig(backend="yolo-obb", weights="fake-obb.pt")
        self.frame = 0

    def predict(self, frame: np.ndarray) -> sv.Detections:
        ox, oy = self.offsets[self.frame]
        self.frame += 1
        width, height = self.size
        boxes = []
        for x, y in CARS:
            cx, cy = x - ox, y - oy
            if 20 < cx < width - 20 and 20 < cy < height - 20:
                boxes.append([[cx - 16, cy - 7], [cx + 16, cy - 7], [cx + 16, cy + 7],
                              [cx - 16, cy + 7]])
        corners = np.array(boxes, np.float32).reshape(-1, 4, 2)
        return sv.Detections(
            xyxy=np.hstack([corners.min(axis=1), corners.max(axis=1)]).reshape(-1, 4),
            confidence=np.full(len(boxes), 0.9, np.float32),
            class_id=np.full(len(boxes), 10), data={CORNERS: corners})


@pytest.fixture
def flight(tmp_path):
    """A 48-frame 'drone' video flying down a texture at 6 px per frame, and the offsets."""
    scene = texture(480, 800, seed=4)
    size = (320, 240)
    offsets = [(60 + (i % 3), 10 + 6 * i) for i in range(48)]
    path = tmp_path / "flight.mp4"
    with VideoWriter(path, fps=15, crf=12) as writer:
        for ox, oy in offsets:
            writer.write(np.ascontiguousarray(scene[oy:oy + size[1], ox:ox + size[0]]))
    return path, offsets, size


def test_end_to_end_on_a_synthetic_flight(flight, tmp_path):
    video, offsets, size = flight
    config = load_config(project.__file__.replace("pipeline.py", "config.yaml"),
                         project.DroneMosaicConfig,
                         {"source": str(video), "output_dir": str(tmp_path / "out"),
                          "registration.matcher": "sift", "registration.baseline": "orb",
                          "registration.keyframe_step": 4, "objects.min_track_frames": 5,
                          "tracker.lost_track_buffer": 30})
    pipeline = project.DroneMosaicPipeline(config, segmenter=FakeObb(offsets, size))
    result = run_pipeline(pipeline, video, tmp_path / "out")

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    reg = summary["registration"]
    assert reg["keyframes"] == 12 and reg["fallbacks"] == 0
    assert reg["scale_drift"] == pytest.approx(1.0, abs=0.01)
    # The camera moved 6 * 44 = 264 px between the first and the last keyframe.
    assert reg["path_px"] == pytest.approx(264, abs=8)
    width, height = reg["mosaic_wh"]
    assert abs(width - 322) <= 4 and abs(height - 240 - 264) <= 6
    assert summary["baseline"]["matcher"] == "orb"
    objects = summary["objects"]
    assert objects["parked"] == 3 and objects["moving_tracks"] == 0
    assert objects["parked_by_class"] == {"small vehicle": 3}

    # Output frame: the 16:9 layout (camera view, counts, map), 1.25 times the source height.
    assert result.info.width == 320
    capture = cv2.VideoCapture(str(result.video_path))
    assert (capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == \
        (534, 300)
    capture.release()
    files = result.extras
    for key in ("mosaic", "mosaic_plain", "comparison", "inliers", "keyframes", "objects"):
        assert files[key].exists(), key
    mosaic = cv2.imread(str(files["mosaic_plain"]))
    assert mosaic.shape[:2] == (height, width)
    with files["keyframes"].open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 12 and "time_s" in rows[0] and "inliers_orb" in rows[0]
    with files["objects"].open(encoding="utf-8") as handle:
        cars = list(csv.DictReader(handle))
    # The cars land where they are in the scene. The mosaic's top-left corner is the first
    # frame's (the camera only drifts right of it and flies down the scene).
    first = offsets[0]
    found = sorted((float(c["map_x"]), float(c["map_y"])) for c in cars)
    expected = sorted((x - first[0], y - first[1]) for x, y in CARS)
    for (fx, fy), (ex, ey) in zip(found, expected, strict=True):
        assert math.hypot(fx - ex, fy - ey) < 6
    table = {row["item"]: row["value"] for row in result.table}
    assert table["scale drift"] == pytest.approx(1.0, abs=0.01)


def test_mosaic_only_run_needs_no_detector(flight, tmp_path):
    video, _, _ = flight
    config = load_config(project.__file__.replace("pipeline.py", "config.yaml"),
                         project.DroneMosaicConfig,
                         {"source": str(video), "output_dir": str(tmp_path / "out"),
                          "registration.matcher": "orb", "registration.baseline": "none",
                          "objects.detect": False, "max_frames": 20,
                          "crop.boxes": [[0.0, 0.0, 0.5, 1.0]]})
    pipeline = project.DroneMosaicPipeline(config)
    assert pipeline.segmenter is None and pipeline.baseline_extractor is None
    result = run_pipeline(pipeline, video, tmp_path / "out", max_frames=20)
    assert "objects" not in result.summary and "baseline" not in result.summary
    assert result.summary["registration"]["keyframes"] == 4
    assert result.summary["settings"]["crop_px"] == [0, 0, 160, 240]
    assert "objects" not in result.extras and "comparison" not in result.extras
    # The output frame is the 16:9 layout, 1.25 times the source height (240 px).
    capture = cv2.VideoCapture(str(result.video_path))
    assert (capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == \
        (534, 300)
    capture.release()


def test_crop_box_in_pixels():
    crop = project.CropConfig(boxes=[(0.75, 0.5, 1.0, 1.0)])
    assert crop.to_pixels(1280, 720) == (960, 360, 1280, 720)
    assert project.CropConfig(units="pixel", boxes=[(-5, 10, 2000, 300)]).to_pixels(
        1280, 720) == (0, 10, 1280, 300)
    with pytest.raises(ValueError):
        project.CropConfig(boxes=[(0.0, 0.0, 0.01, 1.0)]).to_pixels(1280, 720)


# --- the annotated video's layout -----------------------------------------------------------


def test_layout_gives_the_map_the_right_half_at_full_height():
    layout = render.video_layout(720, (1280, 720))
    assert layout.size == (1600, 900) and layout.unit == 1.0
    assert layout.map == (800, 0, 800, 900)
    assert layout.view == (0, 0, 800, 450)                # camera view top left
    assert layout.info == (0, 450, 800, 450)              # counts and key under it
    # 1080p and 4K sources stay at 1600x900; a small source gives a small video.
    assert render.video_layout(2160, (3840, 2160)).size == (1600, 900)
    small = render.video_layout(240, (320, 240))
    assert small.size == (534, 300) and small.unit == pytest.approx(1 / 3)
    # A tall crop is fitted into the top half of the left column, centred.
    x, y, w, h = render.video_layout(720, (640, 720)).view
    assert (w, h) == (400, 450) and x == 200 and y == 0


def test_layout_boxes_tile_the_frame():
    for source, frame in ((720, (1280, 720)), (1080, (960, 1080)), (480, (854, 480))):
        layout = render.video_layout(source, frame)
        width, height = layout.size
        assert width % 2 == 0 and height % 2 == 0
        vx, vy, vw, vh = layout.view
        ix, iy, iw, ih = layout.info
        mx, my, mw, mh = layout.map
        assert vx >= 0 and vx + vw <= mx and vy + vh == iy and iy + ih == height
        assert ix + iw == mx and mx + mw == width and mh == height


def test_growing_map_is_pinned_to_the_side_it_started_from():
    assert render.anchored(200, 0.5) == 100               # start in the middle: centred
    assert render.anchored(200, 0.9) == 200               # started at the bottom: bottom
    assert render.anchored(200, 0.1) == 0                 # started at the top: top
    assert render.anchored(200, 0.55) == 200              # pinned fully a little off centre
    assert render.anchored(200, 0.52) == 140              # and eased in between
    assert render.anchored(0, 0.9) == 0 and render.anchored(-5, 0.2) == 0   # no room


def test_info_area_draws_counts_and_key():
    area = np.zeros((450, 800, 3), np.uint8)
    key = [("camera path", "line", render.PATH_BGR), ("camera now", "box",
                                                       render.FOOTPRINT_BGR),
           ("parked vehicle P", "ring", render.PARKED_BGR),
           ("moving vehicle M", "dot", render.MOVING_BGR)]
    render.draw_info(area, "t = 1.0 s", [("keyframes", 3), ("inliers", ("9", render.FALLBACK_BGR))],
                     key)
    # The fallback value is drawn in red, the key in its colours, on the dark background.
    pixels = area.reshape(-1, 3)
    for colour in (render.FALLBACK_BGR, render.PATH_BGR, render.FOOTPRINT_BGR,
                   render.PARKED_BGR, render.MOVING_BGR):
        assert (pixels == colour).all(axis=1).any(), colour
    assert (area[:10, :10] == 24).all()
