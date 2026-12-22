"""Dart replay board geometry and review. No downloads or runtime sessions."""

import csv

import numpy as np
import pytest
from conftest import load_project_module

from core.paths import ASSETS_DIR
from core.runner import run_pipeline

logic = load_project_module("dart-replay")


@pytest.mark.parametrize(
    "point,bed",
    [
        ((0, 0), "B50"),
        ((13, 0), "B25"),
        ((0, -40), "S20"),
        ((40, 0), "S6"),
        ((0, 102), "T3"),
        ((-165, 0), "D11"),
        ((176, 0), "OUT"),
    ],
)
def test_nominal_board(point, bed):
    assert logic.score(point)[0] == bed


def test_nearby_wire_and_nonfinite():
    assert logic.score((0, -96))[1] == pytest.approx(1)
    with pytest.raises(ValueError):
        logic.score((float("nan"), 0))


def test_no_addition_or_multiple_additions_are_ambiguous():
    old = [(0, -42)]
    assert logic.new_tip(old, []) is None
    assert logic.new_tip(old, [(3, -38)]) is None
    assert logic.new_tip(old, [(0, -31), (10, -32)]) is None
    assert logic.new_tip(old, [(3, -38), (20, -40)]) == (20, -40)


@pytest.mark.parametrize(
    "points,reason",
    [
        ([None, (0, -60), None], "views"),
        ([(0, -60), (0, -67), None], "spread"),
        ([(0, -95), (0, -95), (0, -95)], "wire"),
        ([(9, -60), (10, -60), (9, -60)], "disagree"),
    ],
)
def test_hold_never_exposes_a_suggestion(points, reason):
    r = logic.decide(points)
    assert r.reason == reason and not r.suggestion


def test_two_agreeing_cameras_are_sufficient():
    tips = [None, (0, -70), (0, -71)]
    assert logic.decide(tips).suggestion == "S20"
    assert logic.decide(tips[:1]).reason == "views"


def test_reviewer_can_disagree_and_clear_without_mutating_model_output():
    rows = [dict(step=x, reviewer="Pending", suggestion="S5") for x in range(5)]
    for i in [0, 4, -1, 5]:
        with pytest.raises(ValueError):
            logic.choose(rows, i, "S20")
    with pytest.raises(ValueError):
        logic.choose(rows, 2, "1000")
    result = logic.choose(rows, 2, "T1")
    assert result[2] == dict(step=2, reviewer="T1", suggestion="S5")
    assert rows[2]["reviewer"] == "Pending" and logic.choose(result, 2, "Pending") == rows


class FakeEngine:
    info = {"provider": "test"}

    def board(self, image):
        return np.array([[1.0, 0.0, -640.0], [0.0, 1.0, -360.0], [0.0, 0.0, 1.0]])

    def tips(self, H, image):
        return next(self.points)


def test_replay_uses_three_tiles_and_ignores_fourth():
    module = load_project_module("dart-replay", "pipeline")
    tiles = np.kron(np.arange(4).reshape(2, 2), np.ones((4, 4)))
    a, b, c = module.split_views(tiles)
    assert np.all(a == 0) and np.all(b == 1) and np.all(c == 2)


def test_partial_replay_and_removal_do_not_create_scores(tmp_path):
    module = load_project_module("dart-replay", "pipeline")
    source = ASSETS_DIR / "dart-replay/sample.mp4"
    cfg = module.DartConfig(source=source, output_dir=tmp_path)
    net = FakeEngine()
    net.points = iter(
        [pts for pts in ([], [(0, -50)], [(0, -50)], [], [(0, -50)], []) for _ in range(3)]
    )
    run = run_pipeline(module.DartPipeline(cfg, net), source, tmp_path, max_frames=6)
    assert run.summary["sample"] and run.summary["frames_processed"] == 6
    assert run.summary["partial_group_frames"] == 1 and run.summary["removal_flags"] == 1
    assert run.summary["throws"] == 3 and run.summary["suggested"] == 1
    assert run.table[1]["reviewer"] == "Pending" and run.table[1]["suggestion"] == "S20"
    assert all(not run.table[i]["suggestion"] for i in [0, 2, 3, 4, 5])
    assert run.table[4]["reason"] == "removal"


def test_unavailable_views_force_review(tmp_path):
    module = load_project_module("dart-replay", "pipeline")
    config = module.DartConfig(source=tmp_path / "x", output_dir=tmp_path)
    net = FakeEngine()
    net.board = lambda _: None
    net.points = iter([[]] * 6)
    pipe = module.DartPipeline(config, net)
    from core.video import VideoInfo

    with pytest.raises(ValueError, match="16:9"):
        pipe.start(VideoInfo(400, 400, 1, 2))
    pipe.start(VideoInfo(640, 360, 1, 2))
    for i in range(2):
        pipe.observe(np.zeros((360, 640, 3), np.uint8), i, i)
    r = pipe.table()[1]
    assert r["reason"] == "views" and r["cam0"] == "offline" and r["calibrated"] == 0


def test_app_review_keeps_original_candidates_and_uses_both_images(monkeypatch, tmp_path):
    app = load_project_module("dart-replay", "app")
    rows = [
        dict(frame=i, group=0, step=i, reason="wire", suggestion="", reviewer="Pending")
        for i in range(4)
    ]
    state = dict(rows=rows, result=str(tmp_path / "review.mp4"), source="source")
    monkeypatch.setattr(app, "preview_frame", lambda path, i: np.full((4, 4, 3), i, np.uint8))
    pair = app.picture(state, 2, "Camera 2")
    assert pair.shape == (4, 2, 3) and np.all(pair[:2] == 1) and np.all(pair[2:] == 2)
    updated, _, path, _ = app.save_call(state, 2, "Unclear")
    assert updated["rows"][2]["reviewer"] == "Unclear" and not updated["rows"][2]["suggestion"]
    with open(path, encoding="utf-8") as handle:
        assert [r["reviewer"] for r in csv.DictReader(handle)] == ["Pending", "Unclear", "Pending"]
    assert app.clear()[0] is None


def test_comparison_keeps_holds_and_rejects_incomplete_sequences():
    evaluator = load_project_module("dart-replay", "evaluate")
    with (ASSETS_DIR / "dart-replay/reference.csv").open(encoding="utf-8") as handle:
        refs = list(csv.DictReader(handle))
    rows = [
        dict(
            frame=i,
            group=i // 5,
            step=i % 5,
            single="",
            suggestion="",
            removal_multi_flag=False,
            removal_single_flag=False,
        )
        for i in range(45)
    ]
    rows[37]["single"] = "S5"
    rows[37]["reviewer"] = "S20"
    result = evaluator.compare(rows, refs)
    assert result["comparison_single"]["different"] == 1
    assert result["comparison_suggestion"]["hold"] == 18
    with pytest.raises(ValueError, match="45 frames"):
        evaluator.compare(rows[:-1], refs)
    with pytest.raises(ValueError, match="27 original"):
        evaluator.compare(rows, refs[:-1])


def test_blind_sheet_is_human_only_and_bound_to_the_video(tmp_path):
    blind = load_project_module("dart-replay", "blind")
    source = ASSETS_DIR / "dart-replay/sample.mp4"
    calls = blind.template(source)
    assert len(calls) == 27
    assert list(calls[0]) == ["source_sha256", "group", "step", "call"]
    assert all(row["call"] == "Pending" for row in calls)
    calls[0]["call"] = "Unclear"
    sheet = blind.write_table(tmp_path / "draft.csv", calls)
    assert blind.read_calls(source, sheet) == calls
    with pytest.raises(ValueError, match="pending"):
        blind.require_complete(calls)
    for invalid in [
        calls[1:],
        calls + [calls[0]],
        [calls[1], *calls[1:]],
        [dict(calls[0], source_sha256="0" * 64), *calls[1:]],
        [dict(calls[0], call="20"), *calls[1:]],
        [dict(calls[0], suggestion="S20"), *calls[1:]],
    ]:
        with pytest.raises(ValueError):
            blind.read_calls(source, blind.write_table(sheet, invalid))


def test_blind_comparison_distinguishes_equal_points_unreadable_and_hold():
    blind = load_project_module("dart-replay", "blind")
    calls = [
        dict(group=0, step=i + 1, call=mark) for i, mark in enumerate(["S20", "Unclear", "OUT"])
    ]
    predictions = [
        dict(frame=i, group=0, step=i, single="S20", suggestion="D10", reason="suggest")
        for i in range(5)
    ]
    predictions[3].update(suggestion="", reason="views", single="OUT")
    rows = blind.compare(calls, predictions)
    assert [r["suggestion_result"] for r in rows] == ["different", "unclear", "held"]
    assert [r["single_result"] for r in rows] == ["same", "unclear", "same"]
    assert rows[1]["suggestion"] == "D10"
    with pytest.raises(ValueError, match="full run"):
        blind.compare(calls, predictions[:-1])
    predictions[2]["step"] = 1
    with pytest.raises(ValueError, match="order"):
        blind.compare(calls, predictions)


def test_blind_app_no_inference_before_lock(monkeypatch, tmp_path):
    from types import SimpleNamespace

    app = load_project_module("dart-replay", "app")
    calls = [dict(source_sha256="a" * 64, group=0, step=i + 1, call="Pending") for i in range(3)]
    state = dict(source="source", calls=calls, folder=str(tmp_path))
    monkeypatch.setattr(app, "preview_frame", lambda path, i: np.full((4, 4, 3), i, np.uint8))
    monkeypatch.setattr(app, "Engine", lambda _: pytest.fail("Premature model load"))
    preview = app.record_blind(state, 0, "Unclear", "Camera 1")
    assert preview[1].value == 1 and not preview[6].interactive
    assert np.all(preview[2][:2] == 1) and np.all(preview[2][2:] == 2)
    assert preview[-1] is None and preview[-2] is None
    assert calls[0]["call"] == "Pending"
    with pytest.raises(app.gr.Error, match="pending"):
        app.reveal(preview[0])
    draft = app.record_blind(preview[0], 1, "S5", "Camera 0")
    complete = app.record_blind(draft[0], 2, "T1", "Camera 2")
    assert complete[6].interactive
    predictions = [
        dict(frame=i, group=0, step=i, single="", suggestion="S5", reason="suggest")
        for i in range(5)
    ]
    result = SimpleNamespace(table=predictions, table_path=tmp_path / "test_summary.csv")
    monkeypatch.setattr(app.blind, "template", lambda _: calls)
    monkeypatch.setattr(app, "Engine", lambda _: object())
    monkeypatch.setattr(app, "run_upload", lambda *a, **kw: result)
    locked = app.reveal(complete[0], progress=lambda *a, **kw: None)
    assert locked[0] is None and not locked[6].interactive
    assert locked[-2].suggestion_result.tolist() == ["unclear", "same", "different"]
    assert locked[-1].endswith("_comparison.csv")
    with pytest.raises(app.gr.Error):
        app.record_blind(locked[0], 0, "S1", "Camera 1")


def test_external_single_view_does_not_borrow_annotated_calibration_or_tip():
    ext = load_project_module("dart-replay", "external")
    angles = np.deg2rad([-9, 171, -99, 81])
    pts = np.vstack([np.column_stack([np.sin(angles), -np.cos(angles)]) * 170, (0, -50)])
    pts = (pts + 250) / 500
    assert ext.reference_tip(pts) == pytest.approx((0, -50), abs=1e-4)
    fake = FakeEngine()
    fake.points = iter([[(0, -50)], [], [(30, 0)], [(20, 20), (30, 30)]])
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    assert [ext.check(fake, img, pts)["outcome"] for _ in range(4)] == [
        "same",
        "held",
        "different",
        "held",
    ]
    with ext.MANIFEST.open(encoding="utf-8") as stream:
        manifest = list(csv.DictReader(stream))
    assert len({r["sha256"] for r in manifest}) == len(manifest) == 40
    assert sum(r["image"].startswith("d1_") for r in manifest) == 20
