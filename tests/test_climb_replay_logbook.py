"""The climb log: what a run puts on the page. Made-up joints, no pose weights."""

import json

import cv2
import numpy as np
import pytest
from conftest import load_project_module

from core.logbook import LogbookPage
from core.runner import run_pipeline
from core.video import VideoWriter, video_info

logic = load_project_module("climb-replay")
log = load_project_module("climb-replay", "logbook_page")
FPS = 25


def page_data(path):
    text = path.read_text(encoding="utf-8")
    line = next(line for line in text.splitlines() if '"entries"' in line and '"key"' in line)
    return json.JSONDecoder().raw_decode(line[line.index("{"):])[0]


def climb():
    """Two hands on a lower hold, then the left one moves up; the right one is off the wall for 2 s
    and hidden for a moment later."""
    arms = np.zeros((150, 4, 3))
    arms[:, 2:] = [200, 300, 0.9]
    arms[50:, 2] = [250, 100, 0.8]
    arms[60:110, 3] = [500, 700, 0.9]
    arms[120:125, 3, 2] = 0
    return arms


def parts(arms, holds=((200, 300), (250, 100), (100, 200))):
    route = logic.parse_route([list(p) for p in holds], 720, 1280)
    states, review = logic.infer_with_review(route, arms, 1280, FPS)
    return route, states, review, logic.segments(states)


def write(tmp_path, arms, **changes):
    route, states, review, cues = parts(arms, **changes)
    out = log.write_page(tmp_path / "a_logbook.html", LogbookPage(), tmp_path / "gone.mp4", cues,
                         states, review, list(arms), route, {}, FPS)
    return page_data(out)


def test_one_record_per_hand_and_hold(tmp_path):
    data = write(tmp_path, climb())
    rows = [(e["title"], e["result"], e["start"], e["end"]) for e in data["entries"]]
    assert rows == [("Hold 1", "left hand", 0, 2), ("Hold 1", "right hand", 0, 2.4),
                    ("Hold 2", "left hand", 2, 6), ("Hold 1", "right hand", 4.4, 6)]
    left, right, up, again = data["entries"]
    assert not left["doubt"] and not right["doubt"] and not up["doubt"]
    assert again["doubt"] == \
        "no hold found for this hand in the 2.0 s before, it may start earlier"
    assert left["facts"]["This hand next"] == "hold 2"
    assert again["facts"]["This hand before"] == "hold 1"
    assert again["facts"]["This hand next"] == "the recording ends"
    assert again["facts"]["In the CSV"] == "frames 110 to 149"
    assert {e["clip"] for e in data["entries"]} == {0} and data["length"] == 6


def test_totals_pause_and_curves(tmp_path):
    data = write(tmp_path, climb())
    totals = {t["label"]: t for t in data["totals"]}
    assert totals["Holds reached"]["fixed"] == "2 of 3"
    assert totals["Left hand on holds"]["result"] == "left hand"
    assert totals["From first to last contact"]["how"] == "between"
    assert totals["Longest pause, both hands on holds"]["fixed"] == "2.0 s"
    assert data["spans"] == [{"start": 0, "end": 2, "label": "Pause"}]
    (left, right), = data["charts"]
    assert left["points"][0][1] == 0 and left["points"][-1][1] == 100
    assert [t for t, v in right["points"] if v is None] == [i / FPS for i in range(120, 125)], \
        "a hidden wrist: no height"
    assert [name for _, name in left["marks"]] == ["Lowest hold", "Highest hold"]


def test_a_contact_from_the_elbow_and_a_hidden_wrist_are_to_check():
    arms = np.zeros((25, 4, 3))
    arms[:, 0] = [110, 120, 0.9]
    arms[:, 2] = [132, 100, 0.1]
    route, _, review, (cue,) = parts(arms, holds=[(100, 100)])
    assert log.why(cue, arms, review, None, FPS) == (
        "all 1.0 s come from the elbow, not from the wrist; "
        "the wrist was visible in only 0 % of the frames")
    review[:10] = False
    arms[:, 2, 2] = 0.3
    assert log.why(cue, arms, review, None, FPS) == \
        "0.6 of 1.0 s come from the elbow, not from the wrist"
    assert log.key_frame(cue, arms, route.centers[0]) == 0
    arms[:, 2, 2] = 0.1
    assert log.key_frame(cue, arms, route.centers[0]) == 12, "never visible: the middle"


def test_nothing_found_and_one_hold(tmp_path):
    data = write(tmp_path, np.zeros((30, 4, 3)), holds=[(100, 100)])
    assert data["entries"] == [] and data["spans"] == [] and data["charts"] == []
    assert [t["fixed"] for t in data["totals"]] == ["", "0 of 1", "", ""]
    assert data["lanes"] == "result" and data["addable"] and data["result"] == "Hand"
    assert log.longest_pause(np.empty((0, 2), dtype=int)) is None


def test_the_pause_needs_both_hands_on_a_hold():
    states = np.array([[1, -1]] * 9 + [[1, 2]] * 3 + [[1, 3]] * 4 + [[-1, -1]] * 9)
    assert log.longest_pause(states) == (12, 15)
    assert log.longest_pause(np.full((5, 2), -1)) is None


@pytest.mark.parametrize("center", [(10, 10), (700, 1270), (300, 500)])
def test_a_still_stays_inside_the_picture(center):
    cue = logic.Cue("R", 7, 0, 3)
    arms = np.zeros((4, 3))
    data = log.still(np.full((1280, 720, 3), 90, np.uint8), cue, arms, np.array(center))
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert image.shape[1] == 720 and image.min(axis=2).max() > 60


def test_a_run_writes_the_page_beside_the_clips(tmp_path):
    import supervision as sv

    from core.models import KEYPOINTS

    module = load_project_module("climb-replay", "pipeline")

    class Pose:
        device = "cpu"

        def predict(self, frame):
            pose = np.zeros((1, 17, 3))
            pose[0, 9:11] = [40, 60, 0.8]
            return sv.Detections(xyxy=np.array([[10, 20, 70, 100.0]]),
                                 confidence=np.array([0.95]), data={KEYPOINTS: pose})

    source = tmp_path / "tiny.mp4"
    with VideoWriter(source, FPS) as writer:
        for _ in range(8):
            writer.write(np.zeros((128, 80, 3), dtype=np.uint8))

    def run(**changes):
        config = module.ClimbReplayConfig(source=source, output_dir=tmp_path,
                                          model={"backend": "yolo-pose"}, **changes)
        pipe = module.ClimbReplayPipeline(config, segmenter=Pose(), route_data=[[40, 60]])
        return run_pipeline(pipe, source, tmp_path)

    result = run(hold=1, page=LogbookPage(title="Climb log"))
    assert len(result.extras) == 3 and result.extras["logbook"].name == "tiny_logbook.html"
    data = page_data(result.extras["logbook"])
    assert [e["result"] for e in data["entries"]] == ["left hand", "right hand"]
    assert all(len(e["pictures"]) == 1 for e in data["entries"])
    assert data["clips"][0]["duration"] == video_info(result.video_path).total_frames / FPS
    assert 'id="clip-0"' in result.extras["logbook"].read_text(encoding="utf-8")
    assert run().extras == {}


def test_the_note_about_the_sample_is_dropped_for_other_videos(monkeypatch, tmp_path):
    program = load_project_module("climb-replay", "run")
    seen = []

    class Stop(Exception):
        pass

    def stop(config):
        seen.append(config.page)
        raise Stop

    monkeypatch.setattr(program, "ClimbReplayPipeline", stop)
    other = str(tmp_path / "wall.mp4")
    for flags in ([], ["--source", other], ["--source", other, "--set", "page.note=Hall A"],
                  ["--source", other, "--set", "page=null"]):
        monkeypatch.setattr("sys.argv", ["run.py", *flags])
        with pytest.raises(Stop):
            program.main()
    assert "Way Up" in seen[0].note and seen[1].note == ""
    assert seen[2].note == "Hall A" and seen[3] is None
