"""Analytical sections, pose continuity and visibility of the virtual cube."""

from base64 import b64decode, b64encode

import cv2
import numpy as np
import pytest
from conftest import load_project_module

from core.paths import ASSETS_DIR
from core.video import VideoInfo

logic = load_project_module("paper-geometry")
pipeline = load_project_module("paper-geometry", "pipeline")


@pytest.mark.parametrize(
    "level, vertices",
    [
        (-0.1, 0),
        (0, 1),
        (0.5, 3),
        (1, 3),
        (1.01, 6),
        (1.5, 6),
        (1.99, 6),
        (2, 3),
        (2.5, 3),
        (3, 1),
        (3.1, 0),
    ],
)
def test_diagonal_sections(level, vertices):
    xyz, uv = logic.cut(level)
    assert len(xyz) == len(uv) == vertices
    assert np.allclose(xyz.sum(axis=1), level)
    assert ((0 <= xyz) & (xyz <= 1)).all()
    assert np.allclose(
        np.linalg.norm(xyz - np.roll(xyz, 1, axis=0), axis=1),
        np.linalg.norm(uv - np.roll(uv, 1, axis=0), axis=1),
    )
    # Area of an equilateral triangle minus three clipped corners if d > 1.
    d = max(0, min(level, 3 - level))
    expected = np.sqrt(3) / 2 * (d**2 - 3 * max(d - 1, 0) ** 2)
    assert logic.area(uv) == pytest.approx(expected)


def test_parallel_face_and_tangent_edge():
    assert logic.area(logic.cut(1, (0, 0, 1))[1]) == pytest.approx(1)
    assert len(logic.cut(0, (1, 0, 1))[0]) == 2
    with pytest.raises(ValueError, match="normal"):
        logic.cut(0, (0, 0, 0))


def test_sweep_anchor_state_and_jump_boundary():
    assert np.allclose([logic.sweep(t, 4) for t in range(5)], [0.45, 1.5, 2.55, 1.5, 0.45])
    assert logic.status(False, 52) == "lost"
    assert logic.status(True, None) == logic.status(True, 30) == "tracked"
    assert logic.status(True, 30.1) == "unstable"


def card(marker_id, duplicate=False):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_50)
    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, 98)
    frame = np.full((242, 424), 255, np.uint8)
    frame[46:144, 56:154] = marker
    if duplicate:
        frame[46:144, 256:354] = marker
    return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)


def test_anchor_resets_on_wrong_or_duplicate_id_and_recovers(tmp_path):
    run = pipeline.PaperPipeline(
        pipeline.PaperConfig(source=tmp_path / "example.mp4", output_dir=tmp_path)
    )
    run.start(VideoInfo(424, 242, 25, 5))
    marker = card(37)
    for index, frame in enumerate([marker, marker, card(28), card(37, True), marker]):
        run.observe(frame, index, index / 25)
    rows = run.table()
    assert [row["status"] for row in rows] == ["tracked", "tracked", "lost", "lost", "tracked"]
    assert rows[1]["delta_deg"] == pytest.approx(0)
    assert rows[2]["x0"] is None and rows[4]["delta_deg"] is None
    assert run.summary()["lost_frames"] == 2
    assert run.summary()["assumed_focal_px"] == 424
    run.start(VideoInfo(424, 242, 25, 1))
    assert not run.table() and run.previous is None


def test_near_ties_choose_continuity_only_when_fit_is_good(monkeypatch):
    previous = np.zeros((3, 1))
    turn = np.array([[0.8], [0], [0]])
    assert pipeline.change(turn, previous) == pytest.approx(45.837, abs=0.001)
    front = np.array([[0.0], [0], [4]])
    errors = np.array([[0.1], [0.54]])

    def candidates(*args, **kwargs):
        return 2, (turn, previous), (front, front), errors

    monkeypatch.setattr(cv2, "solvePnPGeneric", candidates)
    pts = np.zeros((4, 2))
    assert pipeline.pose(pts, np.eye(3), None)[0] is turn
    assert pipeline.pose(pts, np.eye(3), previous)[0] is previous
    errors[1, 0] = 0.56
    assert pipeline.pose(pts, np.eye(3), previous)[0] is turn


def test_lost_anchor_hides_cube_and_slider_still_changes_the_section():
    sample = pipeline.Observation(1, 0, None, None, None, 1.5)
    img = card(4)
    a, b = [pipeline.preview(img, sample, np.eye(3), 37, d) for d in (0.45, 1.5)]
    assert np.array_equal(a[:, :780], b[:, :780])
    assert not np.array_equal(a[:, 780:], b[:, 780:])


def test_full_view_rescale_maps_pixel_centres_without_cropping():
    score = load_project_module("paper-geometry", "score")
    pts = np.array([[1, 1], [3838, 2158], [960, 540]])
    assert np.allclose(score.reference(pts)[:2], [[0.5, 0.5], [2558.5, 1438.5]])
    assert np.allclose(score.reference(pts, legacy_crop=True)[2], [0, 0])


def test_webcam_reads_printable_marker_and_hides_missing_or_ambiguous_cube():
    app = load_project_module("paper-geometry", "app")
    marker = cv2.imread(str(ASSETS_DIR / "paper-geometry/marker-37.png"))
    assert marker is not None and np.all(marker[0] == 255)

    def submit(frame, rotation=None, level=1.5):
        data = b64encode(cv2.imencode(".jpg", frame)[1]).decode("ascii")
        return app.camera_frame(dict(image=data, level=level, count=0, rotation=rotation))

    locked = submit(marker)
    assert locked["note"].startswith("Anchored to marker 37")
    assert len(locked["rotation"]) == 3
    board = cv2.imdecode(np.frombuffer(b64decode(locked["image"]), np.uint8), cv2.IMREAD_COLOR)
    assert board.shape == (528, 1176, 3)
    assert locked["image"] != submit(marker, level=0.5)["image"]
    for image in (card(4), card(37, True), np.zeros_like(marker)):
        lost = submit(image, locked["rotation"])
        assert lost["rotation"] is None and lost["note"].startswith("Cube hidden")
        assert submit(marker, lost["rotation"])["note"] == locked["note"]


def test_webcam_bounds_dimensions_and_checks_previous_orientation():
    app = load_project_module("paper-geometry", "app")
    data = b64encode(cv2.imencode(".jpg", card(37))[1]).decode("ascii")
    with pytest.raises(ValueError, match="orientation"):
        app.camera_frame(dict(image=data, level=1.5, count=1, rotation=[10, 0, 0]))
    big = np.zeros((1300, 50, 3), np.uint8)
    data = b64encode(cv2.imencode(".jpg", big)[1]).decode("ascii")
    with pytest.raises(ValueError, match="frame size"):
        app.camera_frame(dict(image=data, level=1.5, count=1))


def test_camera_registers_the_browser_callback():
    app = load_project_module("paper-geometry", "app")
    demo = app.build_demo()
    views = [b for b in demo.blocks.values() if isinstance(b, app.gr.HTML)]
    [view] = [b for b in views if b.server_fns]  # the other one shows the lesson
    assert app.camera_frame in view.server_fns
