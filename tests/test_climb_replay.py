"""Synthetic hand locations and a tiny recording. No pose weights or network."""

import numpy as np
import pytest
from conftest import load_project_module

logic = load_project_module("climb-replay")


def test_sample_style_ids_and_feet():
    data = {
        "holds": [
            {
                "topLeftCorner": {"x": i, "y": 10},
                "bottomRightCorner": {"x": i + 5, "y": 12},
                "isFoothold": i == 7,
            }
            for i in (1, 7, 19)
        ]
    }
    route = logic.parse_route(data, 100, 50)
    assert route.ids.tolist() == [0, 2]
    assert route.centers.tolist() == [[3.5, 11], [21.5, 11]]


@pytest.mark.parametrize(
    "bad", [[], {}, [[1]], [[1, 2], [1, 2]], [[9, -1]], [[80, 2]], [[1, np.nan]]]
)
def test_route_validation(bad):
    with pytest.raises(ValueError, match="hand holds"):
        logic.parse_route(bad, 80, 70)


def test_one_climber_near_the_wall():
    route = logic.parse_route([[100, 100]], 720, 1280)
    pose = np.ones((3, 17, 3))
    pose[1] = 2
    boxes = np.array([[550, 0, 700, 900], [40, 0, 130, 450], [50, 0, 140, 30]])
    assert np.all(logic.climber(boxes, np.ones(3), pose, route, 1280) == 2)
    assert not logic.climber([], [], None, route, 1280).any()
    with pytest.raises(ValueError, match="COCO"):
        logic.climber(boxes, np.ones(3), None, route, 1280)


def test_climbers_hands_can_share_then_switch():
    route = logic.parse_route([[200, 300], [250, 100]], 720, 1280)
    arms = np.zeros((100, 4, 3))
    arms[:, 2:] = [200, 300, 0.9]
    arms[50:, 2] = [250, 100, 0.8]
    states = logic.infer(route, arms, 1280)
    assert logic.segments(states) == [
        logic.Cue("L", 1, 0, 49),
        logic.Cue("R", 1, 0, 99),
        logic.Cue("L", 2, 50, 99),
    ]
    small = logic.parse_route([[100, 150], [125, 50]], 360, 640)
    assert np.array_equal(states, logic.infer(small, arms * [0.5, 0.5, 1], 640))


def test_unknown_and_suppression_of_spurious_switch():
    route = logic.parse_route([[50, 50], [120, 120]], 720, 1280)
    arms = np.zeros((24, 4, 3))
    assert logic.segments(logic.infer(route, arms, 1280)) == []
    assert logic.segments(logic.infer(route, arms[:0], 1280)) == []
    arms[:, 2] = [50, 50, 0.99]
    arms[13, 2] = [120, 120, 0.8]
    assert logic.segments(logic.infer(route, arms, 1280)) == [logic.Cue("L", 1, 0, 23)]


def test_one_to_one_and_inclusive_half():
    ev = load_project_module("climb-replay", "evaluate")
    ref = [logic.Cue("L", 4, 0, 9)]
    calls = [logic.Cue("L", 4, 0, 4), logic.Cue("L", 4, 5, 9), logic.Cue("R", 4, 0, 9)]
    assert [v["result"] for v in ev.audit(ref, calls)] == ["match", "extra", "extra"]
    assert ev.audit(ref, [])[0]["result"] == "miss"


def test_map_is_not_reused_on_renamed_foreign_video(tmp_path):
    mod = load_project_module("climb-replay", "pipeline")
    fake = tmp_path / "sample.mp4"
    fake.write_bytes(b"other")
    config = mod.ClimbReplayConfig(source=fake, output_dir=tmp_path, model={"backend": "yolo-pose"})
    with pytest.raises(ValueError, match="--route"):
        mod.ClimbReplayPipeline(config)


def test_full_replay_preserves_prefix_and_exports_both_hands(tmp_path):
    import supervision as sv

    from core.models import KEYPOINTS
    from core.runner import run_pipeline
    from core.video import VideoWriter, video_info

    mod = load_project_module("climb-replay", "pipeline")

    class Pose:
        device = "cpu"

        def predict(self, frame):
            pose = np.zeros((1, 17, 3))
            pose[0, 9:11] = [40, 60, 0.8]
            return sv.Detections(
                xyxy=np.array([[10, 20, 70, 100.0]]),
                confidence=np.array([0.95]),
                data={KEYPOINTS: pose},
            )

    src = tmp_path / "tiny.mp4"
    with VideoWriter(src, 25) as out:
        for _ in range(8):
            out.write(np.zeros((128, 80, 3), dtype=np.uint8))
    cfg = mod.ClimbReplayConfig(
        source=src, output_dir=tmp_path, model={"backend": "yolo-pose"}, hold=1
    )
    pipe = mod.ClimbReplayPipeline(cfg, segmenter=Pose(), route_data=[[40, 60]])
    result = run_pipeline(pipe, src, tmp_path, max_frames=5)
    assert result.frames == video_info(result.video_path).total_frames == 5
    assert result.summary["suggestions"] == len(result.extras) == 2
    assert all(video_info(p).total_frames == 5 for p in result.extras.values())
    assert all((r["clip_start"], r["clip_stop"]) == (0, 5) for r in result.table)
    pipe.config.hold = 7
    with pytest.raises(ValueError, match="mapped"):
        pipe.start(result.info)


def test_app_build_and_remap():
    import gradio as gr

    app = load_project_module("climb-replay", "app")
    assert isinstance(app.build_demo(), gr.Blocks)
    frame = np.zeros((128, 80, 3), dtype=np.uint8)
    evt = gr.SelectData(None, {"index": [24, 60], "value": 0})
    data, image, _ = app.add_point(frame, [], evt)
    assert image.any() and data == [[24, 60]] and not frame.any()
    assert app.undo(frame, data)[0] == []
    with pytest.raises(gr.Error, match="Mark"):
        app.analyse("other.mp4", {}, 2.0)


def test_sustained_drift_needs_support_and_one_second():
    route = logic.parse_route([[100, 100]], 720, 1280)
    arms = np.zeros((25, 4, 3))
    arms[:, 0] = [110, 120, 0.9]
    arms[:, 2] = [132, 100, 0.1]
    states, review = logic.infer_with_review(route, arms, 1280, 25)
    assert logic.segments(states) == [logic.Cue("L", 1, 0, 24)]
    assert review[:, 0].all() and not review[:, 1].any()
    assert not logic.segments(logic.infer(route, arms, 1280, 30))
    assert not logic.segments(logic.infer(route, arms[:-1], 1280, 25))
    small = logic.parse_route([[50, 50]], 360, 640)
    scaled = logic.infer_with_review(small, arms * [0.5, 0.5, 1], 640, 25)
    assert all(np.array_equal(x, y) for x, y in zip(scaled, (states, review), strict=True))


@pytest.mark.parametrize(
    "joint, value", [(0, [110, 120, 0]), (0, [200, 200, 1]), (2, [140, 100, 0]), (2, [180, 100, 1])]
)
def test_no_recovery_without_wrist_and_elbow_evidence(joint, value):
    route = logic.parse_route([[100, 100]], 720, 1280)
    arms = np.zeros((80, 4, 3))
    arms[:, 0] = [110, 120, 0.9]
    arms[:, 2] = [140, 100, 0.2]
    arms[:, joint] = value
    states, review = logic.infer_with_review(route, arms, 1280, 25)
    assert not review.any() and not logic.segments(states)


def test_bridge_sustained_drift_without_extending_a_single_edge():
    route = logic.parse_route([[100, 100]], 720, 1280)
    arms = np.zeros((140, 4, 3))
    arms[:, 0] = [110, 120, 0.9]
    arms[:, 2] = [100, 100, 0.95]
    arms[30:110, 2] = [140, 100, 0.2]
    states, review = logic.infer_with_review(route, arms, 1280, 25)
    assert logic.segments(states) == [logic.Cue("L", 1, 0, 139)]
    assert review.sum() == 80 and review[30:110, 0].all()
    for sample in (arms[:-30], arms[:-30][::-1]):
        states, review = logic.infer_with_review(route, sample, 1280, 25)
        assert not review.any() and (states == 1).sum() == 30


def test_hidden_frames_counted_once_even_with_split_and_overlapping_cues(tmp_path):
    ev = load_project_module("climb-replay", "evaluate")
    path = tmp_path / "labels.csv"
    path.write_text(
        'name,first,last,occluded\nlh 1,0,9,"0-5, 5-12"\nrh 1,0,9,"3, 6-8"\nlf 1,0,9,0-9\n'
    )
    labels = list(ev.labelled_intervals(path))
    proposals = [ev.Cue("L", 1, 0, 3), ev.Cue("L", 1, 3, 6), ev.Cue("R", 1, 6, 9)]
    rows = ev.audit_visibility(labels, proposals)
    assert len(labels) == 2
    assert rows[0]["fully_occluded"] and rows[0]["result"] == "miss"
    assert rows[0]["hidden_frames"] == 10 and rows[0]["hidden_covered"] == 7
    assert not rows[1]["fully_occluded"]
    assert rows[1]["hidden_frames"] == 4 and rows[1]["hidden_covered"] == 3
