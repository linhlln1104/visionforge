"""The training session of lifting posture: which bend is the lift of a part, the corrections and
the comparison on the page, and a run with the fake pose model (no weights are loaded)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
from conftest import REPO_ROOT, load_project_module
from test_lifting_posture import CUT, FPS, FRAMES, FakePose, body, ramp, write_synthetic_video

from core.config import load_config
from core.runner import run_pipeline
from core.video import video_info

logic = load_project_module("lifting-posture", "logic")
pages = load_project_module("lifting-posture", "session_page")
project = load_project_module("lifting-posture", "pipeline")

CONFIG = REPO_ROOT / "projects/lifting-posture/config-training.yaml"
STILL = [3.0] * 24
LIFT = STILL + ramp(3, 80, 10) + [80.0] * 12 + ramp(80, 3, 10) + STILL
REACH = STILL + ramp(3, 40, 10) + [40.0] * 8 + ramp(40, 3, 10) + STILL


def measure(*people) -> logic.PostureAnalytics:
    """``people``: one list of ``(trunk, knee)`` each; ``None`` = not in the picture."""
    analytics = logic.PostureAnalytics(FPS)
    for index in range(max(map(len, people))):
        here = [(track, body(*angles[index], x=240.0 + 300 * track))
                for track, angles in enumerate(people)
                if index < len(angles) and angles[index] is not None]
        analytics.update([track for track, _ in here],
                         np.stack([joints for _, joints in here]) if here
                         else np.zeros((0, 17, 3)), index)
    analytics.finish()
    return analytics


def upright(trunks) -> list[tuple[float, float]]:
    return [(trunk, 170.0) for trunk in trunks]


def parts(*starts: float) -> list:
    return [pages.SessionPart(at=at, person=f"Person {n}") for n, at in enumerate(starts)]


def find(analytics, *starts: float) -> list:
    return pages.lifts(analytics, parts(*starts), analytics.last_index + 1)


# -- the lift of a part -----------------------------------------------------------------------


def test_the_deepest_bend_is_the_lift_and_a_reach_is_only_counted():
    analytics = measure(upright(REACH + LIFT))
    (lift,) = find(analytics, 0)
    assert len(analytics.bends()) == 2
    assert lift.bend.peak_trunk == pytest.approx(80, abs=1) and lift.others == 1


def test_a_squat_beats_a_reach_that_leans_further_forward():
    squat = [(trunk, 170 - 2.2 * (trunk - 3)) for trunk in np.interp(LIFT, [3, 80], [3, 38])]
    (lift,) = find(measure(upright(REACH) + squat), 0)
    assert lift.bend.kind == logic.BendClass.SEMI_SQUAT
    assert lift.bend.peak_trunk < 40 and lift.others == 1


def test_every_part_gets_its_own_lift_and_what_comes_before_the_first_is_left_out():
    analytics = measure(upright(LIFT * 3))
    length = len(LIFT) / FPS
    first, second = find(analytics, length, 2 * length)
    assert (first.number, second.number) == (1, 2)
    assert first.last + 1 == second.first == 2 * len(LIFT)
    assert first.first <= first.bend.start_frame <= first.last < second.bend.start_frame


def test_a_part_without_a_bend_has_no_lift():
    analytics = measure(upright(STILL * 3 + LIFT))
    empty, lift = find(analytics, 0, len(STILL * 3) / FPS)
    assert empty.bend is None and empty.track == 1 and lift.bend is not None
    row = pages.lift_rows([empty], analytics, project.CLASS_NAMES)[0]
    assert tuple(row) == pages.LIFT_COLUMNS
    assert row["to_check"] == "no lift was found" and row["peak_trunk_deg"] is None


def test_somebody_who_stands_by_is_not_the_one_who_lifts():
    analytics = measure(upright(STILL + [3.0] * len(LIFT)), [None] * 24 + upright(LIFT))
    (lift,) = find(analytics, 0)
    assert lift.track == lift.bend.person == 2


def test_parts_after_the_end_of_a_short_run_are_left_out():
    assert len(find(measure(upright(LIFT)), 0, 500)) == 1


def test_parts_must_follow_each_other():
    with pytest.raises(ValueError, match="one after the other"):
        pages.SessionPage(parts=parts(0, 5, 5))
    with pytest.raises(ValueError):
        pages.SessionPage(parts=[])


# -- the page ---------------------------------------------------------------------------------


def run(tmp_path: Path, **overrides):
    source = tmp_path / "synthetic.mp4"
    write_synthetic_video(source)
    config = load_config(CONFIG, project.LiftingPostureConfig, {
        "source": str(source), "output_dir": str(tmp_path / "out"),
        "session.parts": [{"at": 0, "person": "Ann", "task": "Up"},
                          {"at": CUT / FPS, "person": "Bo", "task": "Up"}], **overrides})
    pipeline = project.LiftingPosturePipeline(config, segmenter=FakePose(config.model))
    return run_pipeline(pipeline, source, config.output_dir)


def page_data(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    assert "\r" not in text and "/*PLAYER" not in text and "/*THEME*/" not in text
    return json.loads(re.search(r'const DATA=(\{.*?\}), CLIP="([^"]*)";', text)[1])


def test_a_run_writes_the_session_with_a_picture_of_every_lift(tmp_path):
    result = run(tmp_path)
    assert result.extras["session"].name == "synthetic_session.html"
    assert "logbook" not in result.extras
    data = page_data(result.extras["session"])
    assert "SAFELIFT" in data["note"] and data["target"] == 60
    assert data["kinds"] == ["bent back", "semi-squat", "bent knees"]
    assert [lift["person"] for lift in data["lifts"]] == ["Ann", "Bo"]
    assert [(lift["from"], lift["to"]) for lift in data["lifts"]] == \
        [(0, CUT - 1), (CUT, FRAMES - 1)]
    for lift, row in zip(data["lifts"], result.summary["lifts"], strict=True):
        assert lift["from"] <= lift["start"] <= lift["at"] <= lift["end"] <= lift["to"]
        assert lift["peak"] == row["peak_trunk_deg"] and len(lift["photo"]) > 500
        length = lift["to"] - lift["from"] + 1
        assert {len(lift[key]) for key in ("trunk", "bent", "side", "joints")} == {length}
        assert max(angle for angle in lift["trunk"] if angle is not None) == lift["peak"]
        assert all(len(joints) == 24 for joints in lift["joints"] if joints)
    rows = (tmp_path / "out/synthetic_lifts.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == ",".join(pages.LIFT_COLUMNS) and len(rows) == 3


def test_the_parts_replace_the_cut_check(tmp_path):
    whole = [{"at": 0, "person": "Ann"}]
    result = run(tmp_path, **{"session.parts": whole})
    assert result.summary["cuts_s"] == []           # the picture does change at CUT
    (lift,) = page_data(result.extras["session"])["lifts"]
    assert lift["others"] == 1


def test_a_smaller_page_video_keeps_places_and_times(tmp_path):
    result = run(tmp_path, **{"session.width": 320, "session.fps": FPS / 2})
    data = page_data(result.extras["session"])
    assert (data["width"], data["fps"]) == (320, FPS / 2)
    assert data["lifts"][1]["from"] == pytest.approx(CUT / 2, abs=1)
    for lift in data["lifts"]:
        assert max(max(joints[::2]) for joints in lift["joints"] if joints) <= 320


def test_a_large_video_goes_next_to_the_page(tmp_path):
    result = run(tmp_path, **{"session.embed_mb": 0})
    assert result.extras["session video"].is_file()
    assert 'CLIP="file:synthetic_session.mp4"' in \
        result.extras["session"].read_text(encoding="utf-8")


def test_the_parts_of_the_sample_lie_inside_it():
    config = load_config(CONFIG, project.LiftingPostureConfig)
    info = video_info(config.source)
    starts = [part.at for part in config.session.parts]
    assert len(starts) == 16 and starts[-1] < info.duration - 3
    assert {part.person for part in config.session.parts} == \
        {f"Person {letter}" for letter in "ABCD"}
    assert config.source.stat().st_size < 10e6
