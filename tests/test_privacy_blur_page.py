"""The check page of privacy-blur without a model: which places wait for a person, what the page
says about them, and that what a person pulled there is covered on the next run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import supervision as sv
from conftest import PROJECTS_DIR, load_project_module

from core.config import ModelConfig, load_config
from core.models import Segmenter
from core.review_table import DrawnBox
from core.runner import run_pipeline
from core.video import VideoWriter, read_frames

logic = load_project_module("privacy-blur", "logic")
review = load_project_module("privacy-blur", "review_page")
project = load_project_module("privacy-blur", "pipeline")

WH = (320, 240)
FPS = 25
PERSON = (140, 80, 170, 170)


def covers(*boxes, track_id=None) -> list:
    return [logic.Cover(logic.region_from_box(box, WH), box, track_id) for box in boxes]


def log_of(frames: list) -> review.CoverLog:
    """A log in which every entry lists the boxes covered on that frame."""
    log = review.CoverLog(WH)
    for index, boxes in enumerate(frames):
        found = covers(*boxes)
        log.add(index, found, logic.union_mask([c.region for c in found], (WH[1], WH[0])))
    return log


# ---- the places to look at ---------------------------------------------------------------------


def test_a_place_covered_before_and_after_a_gap_is_found_once():
    log = log_of([[PERSON]] * 20 + [[]] * 12 + [[PERSON]] * 20)
    (place,), = [log.places(FPS)]
    (gap,) = place
    assert (gap.first, gap.last, gap.before, gap.after) == (20, 31, True, True)
    assert review.reason(place, FPS) == "bare for 0.5 s, covered before and after"


def test_a_cover_that_ends_or_begins_in_the_middle_of_the_picture():
    (ended,), = [log_of([[PERSON]] * 20 + [[]] * 60).places(FPS)]
    assert [(gap.first, gap.last) for gap in ended] == [(20, 44)]  # the first second of it
    assert "ended in the middle" in review.reason(ended, FPS)
    (began,), = [log_of([[]] * 60 + [[PERSON]] * 20).places(FPS)]
    assert [(gap.first, gap.last) for gap in began] == [(35, 59)]
    assert "began in the middle" in review.reason(began, FPS)


def test_people_who_walk_out_and_single_false_alarms_are_not_listed():
    at_the_edge = (0, 80, 30, 170)
    assert log_of([[at_the_edge]] * 20 + [[]] * 40).places(FPS) == []
    assert log_of([[]] * 20 + [[PERSON]] * 3 + [[]] * 40).places(FPS) == []
    assert log_of([[PERSON]] * 60).places(FPS) == [] and log_of([]).places(FPS) == []


def test_a_person_who_walks_on_leaves_no_gap():
    moving = [[(20 + 4 * n, 80, 50 + 4 * n, 170)] for n in range(60)]
    assert log_of(moving).places(FPS) == []


def test_gaps_of_one_place_are_one_place_to_look_at():
    blink = [[PERSON]] * 12 + [[]] * 4
    other = (40, 80, 70, 170)
    frames = [*blink, *blink, *([[PERSON]] * 12)]
    frames = [boxes + [other] * (n not in range(20, 26)) for n, boxes in enumerate(frames)]
    places = log_of(frames).places(FPS)
    assert [len(place) for place in places] == [2, 1]
    assert review.reason(places[0], FPS) == "bare 2 times, 0.3 s in all, covered in between"


# ---- what a person pulled ----------------------------------------------------------------------


def box(kind: str, corners=PERSON, first=0, last=29) -> DrawnBox:
    return DrawnBox(kind=kind, first=first, last=last, boxes=[(first, *corners)])


def test_a_box_covers_from_its_first_to_its_last_frame():
    fix = box("cover", first=5, last=7)
    counts = [len(review.apply_fixes([], [fix], frame, WH)[1]) for frame in (4, 5, 7, 8)]
    assert counts == [0, 1, 1, 0]


def test_who_may_stay_visible_loses_only_their_own_cover():
    neighbour = (165, 80, 195, 170)
    left, by_hand = review.apply_fixes(covers(PERSON, neighbour), [box("keep")], 3, WH)
    assert [c.box for c in left] == [neighbour] and by_hand == []


def test_covering_wins_over_keeping():
    left, by_hand = review.apply_fixes(covers(PERSON), [box("cover"), box("keep")], 3, WH)
    assert left == [] and [c.box for c in by_hand] == [PERSON]


# ---- end to end --------------------------------------------------------------------------------


class Scripted(Segmenter):
    """Sees the person except on the ``blind`` frames."""

    def __init__(self, blind=()) -> None:
        self.device, self.calls, self.blind = "cpu", 0, set(blind)

    @property
    def class_names(self) -> dict[int, str]:
        return {0: "person"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        index, self.calls = self.calls, self.calls + 1
        if index in self.blind:
            return sv.Detections.empty()
        return sv.Detections(np.array([PERSON], np.float32), confidence=np.array([0.9], np.float32),
                             class_id=np.array([0]))


FRAMES = 60
BLIND = range(20, 34)


@pytest.fixture(scope="module")
def film(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("privacy") / "street.mp4"
    picture = np.random.default_rng(1).integers(0, 255, (30, 40, 3), np.uint8)
    picture = np.kron(picture, np.ones((8, 8, 1), np.uint8))
    with VideoWriter(path, fps=FPS, crf=10) as writer:
        for _ in range(FRAMES):
            writer.write(picture)
    return path


def run(film: Path, out: Path, blind=BLIND, **changes):
    config = project.PrivacyBlurConfig(**{
        "source": film, "output_dir": out, "model": ModelConfig(backend="yolo-seg"),
        "tracker": {"minimum_consecutive_frames": 1},
        "privacy": {"hold_frames": 2, "show_panel": False}, "page": {"title": "Check"}, **changes})
    return run_pipeline(project.PrivacyBlurPipeline(config, segmenter=Scripted(blind)), film, out)


def page_data(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    line = next(line for line in text.splitlines() if line.startswith("const D="))
    return json.JSONDecoder().raw_decode(line[line.index("{"):])[0]


def saved_review(data: dict, path: Path, boxes=(), answers=()) -> Path:
    path.write_text(json.dumps({"made_for": data["recording"], "boxes": list(boxes),
                                "answers": list(answers)}), encoding="utf-8")
    return path


def test_the_page_lists_the_gap_and_agrees_with_the_summary(film, tmp_path):
    result = run(film, tmp_path)
    data = page_data(result.extras["page"])
    (place,) = data["stretches"]
    # Two frames from memory, then nothing until the person is seen again.
    assert (place["first"], place["last"], place["title"]) == (22, 33, "Place 1")
    assert place["doubt"] == "bare for 0.5 s, covered before and after"
    assert place["facts"] == {"Bare": "0.5 s", "Gaps": "1", "Height": "90 px"}
    assert place["where"] == [[22, *PERSON], [33, *PERSON]] and place["picture"]
    assert sum(value for _, value in data["curves"][0]["points"]) == \
        result.summary["regions"]["held"] == 2
    assert data["facts"][0][0] == f"{100 * result.summary['anonymised_share']['mean']:.1f} %"
    assert data["frames"] == FRAMES and data["gate"]["watch"]
    assert data["recording"]["file"] == "street.mp4" and "fixes" not in result.summary


def test_a_short_gap_is_in_the_table_but_not_on_the_work_list(film, tmp_path):
    data = page_data(run(film, tmp_path, blind=range(20, 24)).extras["page"])
    assert [(s["doubt"], s["facts"]["Bare"]) for s in data["stretches"]] == [("", "2 frames")]
    assert ["1", "places bare for a shorter time"] in data["facts"]


def test_nothing_to_look_at_and_nobody_at_all(film, tmp_path):
    assert page_data(run(film, tmp_path / "a", blind=()).extras["page"])["stretches"] == []
    data = page_data(run(film, tmp_path / "b", blind=range(FRAMES)).extras["page"])
    assert data["stretches"] == [] and data["facts"][0][0] == "0.0 %"


def test_without_a_page_section_there_is_no_page(film, tmp_path):
    result = run(film, tmp_path, page=None)
    assert "page" not in result.extras and not list(tmp_path.glob("*.html"))


def test_a_pulled_box_is_covered_on_the_next_run_and_waits_to_be_checked(film, tmp_path):
    first = page_data(run(film, tmp_path / "a").extras["page"])
    pulled = json.loads(box("cover", first=22, last=33).model_dump_json())
    fixes = saved_review(first, tmp_path / "r.json", [pulled])
    result = run(film, tmp_path / "b", fixes=fixes)
    data = page_data(result.extras["page"])
    (stretch,) = data["stretches"]
    assert stretch["title"] == "Cover 1" and "by hand" in stretch["doubt"]
    assert data["boxes"] == [pulled]
    assert result.summary["fixes"] == {"file": "r.json", "covered_by_hand": 1,
                                       "kept_visible": 0, "frames_changed": 12}
    x0, y0, x1, y1 = PERSON
    original = list(read_frames(film))[27][y0:y1, x0:x1].astype(float)
    before, after = (list(read_frames(tmp_path / name / "street_annotated.mp4"))[27]
                     [y0:y1, x0:x1].astype(float) for name in "ab")
    assert np.abs(before - original).mean() < 6 < 20 < np.abs(after - original).mean()


def test_somebody_who_may_stay_is_shown(film, tmp_path):
    first = page_data(run(film, tmp_path / "a", blind=()).extras["page"])
    pulled = json.loads(box("keep", first=10, last=20).model_dump_json())
    fixes = saved_review(first, tmp_path / "r.json", [pulled])
    result = run(film, tmp_path / "b", blind=(), fixes=fixes)
    (stretch,) = [s for s in page_data(result.extras["page"])["stretches"]
                  if s["title"].startswith("Keep")]
    assert "does anybody else show" in stretch["doubt"]
    x0, y0, x1, y1 = PERSON
    shown = [np.abs(a[y0:y1, x0:x1].astype(float) - b[y0:y1, x0:x1]).mean() for a, b in
             zip(read_frames(film), read_frames(result.video_path), strict=True)]
    assert max(shown[10:21]) < 6 and min(shown[:10] + shown[21:]) > 20


def test_answers_are_carried_over_while_the_place_is_the_same(film, tmp_path):
    first = page_data(run(film, tmp_path / "a").extras["page"])
    (place,) = first["stretches"]
    given = {key: place[key] for key in ("id", "title", "first", "last")}
    fixes = saved_review(first, tmp_path / "r.json",
                         answers=[{**given, "answer": review.FINE, "note": "a statue"}])
    (again,) = page_data(run(film, tmp_path / "b", fixes=fixes).extras["page"])["stretches"]
    assert (again["answer"], again["note"]) == (review.FINE, "a statue")
    other = page_data(run(film, tmp_path / "c", blind=range(20, 40), fixes=fixes)
                      .extras["page"])["stretches"]
    assert [s["answer"] for s in other] == [""]


def test_a_hand_cover_never_brings_a_person_back(film, tmp_path):
    """A small box lies on a large, strongly blurred person: blurring the original again with the
    small box's strength would show more than before."""
    first = page_data(run(film, tmp_path / "a", blind=()).extras["page"])
    small = json.loads(box("cover", (148, 110, 162, 124)).model_dump_json())
    fixes = saved_review(first, tmp_path / "r.json", [small])
    result = run(film, tmp_path / "b", blind=(), fixes=fixes)
    detail = [np.abs(np.diff(next(iter(read_frames(path)))[112:122, 150:160].astype(float),
                             axis=0)).mean()
              for path in (tmp_path / "a" / "street_annotated.mp4", result.video_path)]
    assert detail[1] <= detail[0] + 0.5


def test_a_review_of_another_video_or_project_is_refused(film, tmp_path):
    first = page_data(run(film, tmp_path / "a").extras["page"])
    other = {**first, "recording": {**first["recording"], "width": 640}}
    with pytest.raises(ValueError, match="another video"):
        run(film, tmp_path / "b", fixes=saved_review(other, tmp_path / "r.json"))
    wrong = json.loads(box("correction").model_dump_json())
    with pytest.raises(ValueError, match="another project"):
        run(film, tmp_path / "b", fixes=saved_review(first, tmp_path / "s.json", [wrong]))


def test_the_default_config_has_a_page_with_credit_and_no_fixes():
    config = load_config(PROJECTS_DIR / "privacy-blur" / "config.yaml",
                         project.PrivacyBlurConfig)
    assert config.fixes is None and "CC BY 3.0" in config.page.note
    off = load_config(PROJECTS_DIR / "privacy-blur" / "config.yaml",
                      project.PrivacyBlurConfig, {"page.width": 640})
    assert off.page.width == 640
