"""The posture log of lifting posture: the records and their doubts from synthetic poses, the
curve and the stretches without an angle, and the page written by a run with the fake pose model
(no network weights are loaded)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from conftest import REPO_ROOT, load_project_module
from test_finder import page_data
from test_lifting_posture import (
    CUT,
    FPS,
    FRAMES,
    FakePose,
    body,
    ramp,
    write_synthetic_video,
)

from core.config import NULL, load_config
from core.logbook import LogbookPage
from core.runner import run_pipeline

logic = load_project_module("lifting-posture", "logic")
pages = load_project_module("lifting-posture", "logbook_page")
project = load_project_module("lifting-posture", "pipeline")

CONFIG = REPO_ROOT / "projects/lifting-posture/config.yaml"
NAMES = {logic.BendClass(str(kind)): name for kind, name in project.CLASS_NAMES.items()}
STOOP = [3.0] * 24 + ramp(3, 80, 10) + [80.0] * 24 + ramp(80, 3, 10) + [3.0] * 24
HIDDEN = {"conf": 0.1, "far_conf": 0.1}


def measure(*people) -> logic.PostureAnalytics:
    """``people``: one list of poses each; ``None`` = not in the picture on that frame."""
    analytics = logic.PostureAnalytics(FPS)
    for index in range(max(map(len, people))):
        here = [(track, poses[index]) for track, poses in enumerate(people)
                if index < len(poses) and poses[index] is not None]
        analytics.update([track for track, _ in here],
                         np.stack([pose for _, pose in here]) if here else np.zeros((0, 17, 3)),
                         index)
    analytics.finish()
    return analytics


def poses(trunks, **changes) -> list[np.ndarray]:
    return [body(trunk, 170.0, **changes) for trunk in trunks]


def write(tmp_path: Path, analytics, note: str = "") -> dict:
    out = pages.write_page(tmp_path / "a_logbook.html", LogbookPage(title="Log", note=note),
                           analytics, {}, analytics.last_index + 1, tmp_path / "missing.mp4", NAMES)
    return page_data(out)


def doubts(tmp_path: Path, *people) -> list[str]:
    return [entry["doubt"] for entry in write(tmp_path, measure(*people))["entries"]]


def test_a_bend_is_a_record_with_the_numbers_of_the_program(tmp_path):
    analytics = measure(poses(STOOP))
    (bend,), data = analytics.bends(), write(tmp_path, analytics)
    (entry,) = data["entries"]
    assert (entry["title"], entry["result"], entry["doubt"]) == ("Bend 1", "bent back", "")
    assert entry["value"] == pytest.approx(80, abs=1)
    assert entry["end"] - entry["start"] == pytest.approx(bend.duration_s, abs=0.002)
    assert entry["start"] < entry["at"] < entry["end"]
    over = f"{bend.over_60_frames / FPS:.1f} s"
    assert entry["facts"] == {"Over 60°": over, "Over 60°, knees straight": over,
                              "Knee at that moment": "170°", "Seen from": "the side",
                              "In the video": "P1"}
    fixed = {total["label"]: total["fixed"] for total in data["totals"]}
    assert fixed["Over 60°"] == over and fixed["No angle (shaded)"] == "0.0 s"
    assert [level for level, _ in data["charts"][0][0]["marks"]] == [20, 60]
    assert not data["group"], "bends are not ranked by person"
    assert data["note"] == pages.CAVEAT


def test_doubts_come_from_the_ends_the_view_and_the_joints(tmp_path):
    bent = [80.0] * 24
    down, up = ramp(3, 80, 10), ramp(80, 3, 10)
    assert doubts(tmp_path, poses(bent + up + [3.0] * 24)) == ["the start was not seen"]
    assert doubts(tmp_path, poses([3.0] * 24 + down + bent)) == ["the end was not seen"]
    assert doubts(tmp_path, poses(STOOP, ratio=0.4)) == ["seen at an angle, which reads too low"]
    hidden = poses(STOOP)
    hidden[40:47] = poses([80.0] * 7, **HIDDEN)
    assert doubts(tmp_path, hidden) == ["no angle for 0.3 s of it"]
    turned = poses(STOOP)
    turned[58:] = poses(STOOP[58:], ratio=0.75)
    assert doubts(tmp_path, turned) == ["the end was not seen"]


@pytest.mark.parametrize(("knee", "result", "doubt"), [
    (138, "bent back", "could be semi-squat: the knee is at 138°, the limit is 135°"),
    (131, "semi-squat", "could be bent back: the knee is at 131°, the limit is 135°"),
    (110, "semi-squat", ""),
    (93, "semi-squat", "could be bent knees: the knee is at 93°, the limit is 90°"),
    (87, "bent knees", "could be semi-squat: the knee is at 87°, the limit is 90°"),
    (60, "bent knees", ""),
])
def test_a_knee_close_to_a_limit_leaves_the_class_open(tmp_path, knee, result, doubt):
    knees = np.interp(STOOP, [3, 80], [175, knee])
    data = write(tmp_path, measure([body(t, k) for t, k in zip(STOOP, knees, strict=True)]))
    (entry,) = data["entries"]
    assert (entry["result"], entry["doubt"]) == (result, doubt)


def test_hidden_knees_leave_the_class_open(tmp_path):
    seen = poses(STOOP)
    for joints in seen:
        joints[[13, 14, 15, 16], 2] = 0.1
    (entry,) = write(tmp_path, measure(seen))["entries"]
    assert entry["result"] == "knees not seen" and entry["doubt"] == "the knees were not seen"
    assert entry["facts"]["Knee at that moment"] == "not seen"


def test_a_bend_whose_angle_was_lost_waits_for_a_person_and_does_not_count(tmp_path):
    seen = poses([3.0] * 24 + ramp(3, 45, 6)) + poses([45.0] * 10, **HIDDEN) + poses([3.0] * 24)
    analytics = measure(seen)
    assert analytics.bends() == [] and analytics.summary()["dropped_short_bends"] == 1
    data = write(tmp_path, analytics)
    (entry,) = data["entries"]
    assert (entry["title"], entry["result"]) == ("Possible bend", "not counted")
    assert entry["doubt"] == "the angle was lost during it, so it is not counted"
    assert 30 < entry["value"] <= 45
    states = {result["name"]: (result["open"], result["counts"]) for result in data["results"]}
    assert states.pop("not counted") == (True, False)
    assert set(states.values()) == {(False, True)}
    # A short dip that was measured all along is no bend, and nothing is said about it.
    blip = poses([3.0] * 24 + ramp(3, 45, 3) + ramp(45, 3, 3) + [3.0] * 24)
    assert write(tmp_path, measure(blip))["entries"] == []


def test_people_after_each_other_share_a_curve_and_people_together_do_not(tmp_path):
    first = poses(STOOP)
    later = [None] * (len(STOOP) + 5) + poses(STOOP)
    together = [None] * 10 + poses(STOOP, x=600.0)
    data = write(tmp_path, measure(first, later))
    (curve,) = data["charts"][0]
    assert curve["label"] == "Trunk angle"
    assert [v for _, v in curve["points"]].count(None) == 1      # the line breaks between them
    assert [entry["facts"]["In the video"] for entry in data["entries"]] == ["P1", "P2"]
    data = write(tmp_path, measure(first, together))
    assert len(data["charts"][0]) == 2 and not data["charts"][0][1]["marks"]
    five = [[None] * n + poses(STOOP) for n in range(5)]
    data = write(tmp_path, measure(*five))
    assert len(data["charts"][0]) == 3 and len(data["entries"]) == 5


def test_stretches_without_an_angle_are_shaded_unless_somebody_is_measured(tmp_path):
    walk = poses([3.0] * 96)
    walk[24:48] = poses([3.0] * 24, ratio=0.75)
    walk[70:80] = poses([3.0] * 10, **HIDDEN)
    walk[90:92] = poses([3.0] * 2, **HIDDEN)            # too short to shade
    analytics = measure(walk)
    data = write(tmp_path, analytics)
    assert [span["label"] for span in data["spans"]] == ["seen from the front", "joints hidden"]
    front, hidden = data["spans"]
    assert front["end"] - front["start"] == pytest.approx(1.0, abs=0.2)
    assert hidden["end"] - hidden["start"] == pytest.approx(10 / FPS, abs=0.01)
    person = analytics.people[1]
    assert data["totals"][-1]["fixed"] == \
        f"{(person.frames_frontal + person.frames_unmeasured) / FPS:.1f} s"
    assert data["entries"] == []
    assert write(tmp_path, measure(walk, poses([3.0] * 96, x=600.0)))["spans"] == []


def test_a_recording_without_anybody_still_gives_a_page(tmp_path):
    analytics = logic.PostureAnalytics(FPS)
    for index in range(10):
        analytics.update([], np.zeros((0, 17, 3)), index)
    data = write(tmp_path, analytics)
    assert data["entries"] == data["charts"] == data["spans"] == []


def run(tmp_path: Path, **overrides):
    source = tmp_path / "synthetic.mp4"
    write_synthetic_video(source)
    config = load_config(CONFIG, project.LiftingPostureConfig,
                         {"source": str(source), "output_dir": str(tmp_path / "out"),
                          **overrides})
    pipeline = project.LiftingPosturePipeline(config, segmenter=FakePose(config.model))
    return run_pipeline(pipeline, source, config.output_dir)


def test_a_run_writes_the_log_with_pictures_and_the_annotated_video(tmp_path):
    result = run(tmp_path)
    path = result.extras["logbook"]
    assert path.name == "synthetic_logbook.html"
    text = path.read_text(encoding="utf-8")
    assert 'id="clip-0"' in text and "\r" not in text
    data = page_data(path)
    assert data["length"] == pytest.approx(FRAMES / FPS, abs=0.001)
    assert "Ruben Velasco" in data["note"] and data["note"].endswith(pages.CAVEAT)
    assert [entry["title"] for entry in data["entries"]] == ["Bend 1", "Bend 2"]
    for entry, row in zip(data["entries"], result.summary["bends"], strict=True):
        assert entry["start"] == pytest.approx(row["start_s"], abs=0.01)
        assert entry["value"] == pytest.approx(row["peak_trunk_deg"], abs=0.06)
        assert entry["pictures"][0][0] == "Deepest moment" and len(entry["pictures"][0][1]) > 500
    assert data["entries"][1]["start"] > CUT / FPS
    assert len(data["charts"][0]) == 1              # the second shot goes on in the same curve


def test_without_the_page_section_no_log_is_written(tmp_path):
    result = run(tmp_path, page=NULL)
    assert "logbook" not in result.extras
    assert not list((tmp_path / "out").glob("*.html"))
