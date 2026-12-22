"""Alert review: the questions, the decision, neighbours, and the pipeline around a fake
detector and a fake model - no weights, no GPU.

The rule under test everywhere: an alert is only set aside when every answer clears it;
errors, doubt, delay and confusion keep it.
"""

from __future__ import annotations

import csv
import json
import sys
import threading
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import supervision as sv
from conftest import PROJECTS_DIR, load_project_module

from core.config import EventsConfig, load_config
from core.events import Event, EventSource
from core.projects import PROJECTS_DIR as CORE_PROJECTS_DIR
from core.runner import run_pipeline
from core.video import VideoInfo, VideoWriter

logic = load_project_module("alert-review", "logic")
pipeline = load_project_module("alert-review", "pipeline")
vlm = load_project_module("alert-review", "vlm")

FALL, HAT, VEST = logic.FALL, logic.HARD_HAT, logic.VEST


# --------------------------------------------------------------------------- questions


@pytest.mark.parametrize("kind", logic.KINDS)
def test_question_lists_every_option_in_both_orders_and_never_mentions_an_alert(kind):
    given, turned = logic.question(kind, "given"), logic.question(kind, "reversed")
    for option in logic.OPTIONS[kind]:
        assert option.text in given and option.text in turned
    assert logic.options(kind, "reversed") == logic.options(kind, "given")[::-1]
    for word in ("alert", "alarm", "fall", "violation", "missing"):
        assert word not in given.lower()


def test_what_clears_an_alert():
    clears = {kind: [o.short for o in logic.OPTIONS[kind] if o.clears] for kind in logic.KINDS}
    assert clears[HAT] == ["hard hat"] and clears[VEST] == ["hi-vis vest"]
    # lying down never clears a fall, on a bed either; nor does an unclear picture
    assert clears[FALL] == ["sitting on a seat", "bending, on the feet", "standing",
                            "nobody there"]


def answer(kind, short, view="now", order="given", cleared=0.99, mass=1.0):
    option = next(o for o in logic.OPTIONS[kind] if o.short == short)
    return logic.Answer(view, order, option, 0.9, cleared, mass)


def decide(kind, *rounds):
    case = logic.Case(1, kind, 0, (0, 0, 1, 1))
    for n, answers in enumerate(rounds, 1):
        case.add(list(answers), final=n == len(rounds), limits=LIMITS)
    return case.verdict


LIMITS = logic.Limits(min_certainty=0.9, min_letter_mass=0.5)


def test_read_answer_follows_the_shown_order():
    read = logic.read_answer(HAT, "now", "reversed", [0.1, 0.1, 0.1, 0.7], 0.9)
    assert read.option.short == "hard hat" and read.probability == 0.7
    with pytest.raises(ValueError):
        logic.read_answer(HAT, "now", "given", [1.0], 1.0)


def test_set_aside_needs_every_answer():
    hat, cap = answer(HAT, "hard hat"), answer(HAT, "soft headwear")
    assert decide(HAT, [hat, hat]).decision == logic.SET_ASIDE
    verdict = decide(HAT, [hat, cap])
    assert verdict.kept and verdict.reason == "soft headwear"
    assert decide(HAT, []).kept and not decide(HAT, []).reviewed


def test_a_fall_waits_for_the_later_look():
    bending, floor = answer(FALL, "bending, on the feet"), answer(FALL, "lying on the floor")
    case = logic.Case(1, FALL, 0, (0, 0, 1, 1))
    case.add([bending, bending], final=False, limits=LIMITS)
    assert case.verdict is None
    case.add([floor], final=True, limits=LIMITS)
    assert case.verdict.kept and case.verdict.reason == "lying on the floor"
    standing = answer(FALL, "standing")
    assert decide(FALL, [bending], [standing]).reason == "bending, on the feet, then standing"


def test_collapsing_onto_a_bed_is_kept():
    assert decide(FALL, [answer(FALL, "bending, on the feet")],
                  [answer(FALL, "lying on a bed")]).kept


def test_an_unsure_model_keeps_the_alert():
    assert decide(HAT, [answer(HAT, "hard hat", mass=0.2)]).kept  # it wanted to say something else
    verdict = decide(HAT, [answer(HAT, "hard hat", cleared=0.73)])
    assert verdict.kept and verdict.reason == "not sure: hard hat"


def test_options_that_both_clear_the_alert_share_the_certainty():
    shown = logic.options(FALL, "given")
    odds = {"bending, on the feet": 0.5, "standing": 0.45, "lying on the floor": 0.05}
    read = logic.read_answer(FALL, "now", "given", [odds.get(o.short, 0.0) for o in shown], 1.0)
    assert read.probability == 0.5 and read.cleared == pytest.approx(0.95)
    assert read.clears(LIMITS)


# --------------------------------------------------------------------------- neighbours


def person_mask(x0, y0, x1, y1, shape=(100, 200)):
    mask = np.zeros(shape, bool)
    mask[y0:y1, x0:x1] = True
    return mask


def test_neighbours_measures_other_people_inside_the_box():
    boxes = np.array([[10, 10, 50, 90], [40, 10, 80, 90]], float)
    masks = np.stack([person_mask(10, 10, 45, 90), person_mask(40, 10, 80, 90)])
    around = logic.neighbours((10, 10, 50, 90), boxes, masks)
    assert around.own_iou == 1.0
    assert around.share == pytest.approx(5 / 40)        # x 45..50: the overlap 40..45 is ours
    assert not around.others[:, :45].any() and around.others[50, 60]
    alone = logic.neighbours((10, 10, 50, 90), boxes[:1], masks[:1])
    assert alone.share == 0.0
    nobody = logic.neighbours((10, 10, 50, 90), np.zeros((0, 4)), None)
    assert nobody.others is None


# --------------------------------------------------------------------------- the reviewer


class FakeLooker:
    """Answers from a script: ``{(kind, view index)}`` is not visible to a model, so it picks
    the option whose short name ``see(picture)`` returns."""

    device = "fake"

    def __init__(self, see):
        self.see, self.pictures = see, []

    def choose(self, image, text, count):
        self.pictures.append(image)
        short = self.see(image, text)
        kind = next(k for k in logic.KINDS if logic.QUESTION[k] in text)
        order = "given" if text == logic.question(kind, "given") else "reversed"
        probabilities = [0.98 if o.short == short else 0.02 / (count - 1)
                         for o in logic.options(kind, order)]
        return probabilities, 1.0


class FakePeople:
    device = "fake"

    def __init__(self, boxes=(), shape=(120, 200)):
        self.boxes, self.shape = boxes, shape

    def predict(self, frame):
        if not self.boxes:
            return sv.Detections.empty()
        masks = np.stack([person_mask(*b, shape=self.shape) for b in self.boxes])
        return sv.Detections(xyxy=np.array(self.boxes, float), mask=masks)


def reviewer(see, boxes=(), **settings):
    looker = FakeLooker(see)
    return pipeline.Reviewer(looker, FakePeople(boxes),
                             pipeline.ReviewConfig(**settings)), looker


FRAME = np.full((120, 200, 3), 60, np.uint8)
BOX = (10, 10, 50, 90)


def test_reviewer_stops_at_the_first_answer_that_keeps():
    review, looker = reviewer(lambda *_: "bare head")
    answers = review.first(HAT, FRAME, BOX)
    assert [a.option.short for a in answers] == ["bare head"] and len(looker.pictures) == 1


def test_a_neighbour_is_painted_out_and_the_person_shown_alone():
    frame = FRAME.copy()
    frame[10:90, 45:80] = (0, 255, 255)                 # the neighbour's yellow vest

    def see(picture, _):
        yellow = (picture[..., 2] > 200) & (picture[..., 0] < 60)
        return "hi-vis vest" if yellow.sum() > 50 else "clothes without vest"

    review, looker = reviewer(see, [(10, 10, 45, 90), (45, 10, 80, 90)])
    answers = review.first(VEST, frame, BOX)
    assert [(a.view, a.option.short) for a in answers] == [
        ("now", "hi-vis vest"), ("now", "hi-vis vest"), ("alone", "clothes without vest")]
    # nobody else in the box: no extra question
    review, looker = reviewer(see, [(10, 10, 50, 90)])
    assert {a.view for a in review.first(VEST, frame, BOX)} == {"now"}


def test_two_people_nobody_fits_the_box():
    review, _ = reviewer(lambda *_: "hi-vis vest", [(10, 10, 25, 90), (32, 10, 50, 90)])
    with pytest.raises(pipeline.TwoPeople):
        review.first(VEST, FRAME, BOX)


# --------------------------------------------------------------------------- the pipeline


class FakeDetector(EventSource):
    """Emits scripted events; its pictures carry the frame number in one corner."""

    def __init__(self, script):
        self.script = script

    def start(self, info):
        self.started = info

    def process(self, frame, index):
        for event in self.script.get(index, []):
            self.events.emit(event)
        return frame.copy()

    def summary(self):
        return {"detector_ran": True}


def make_config(**changes):
    config = load_config(PROJECTS_DIR / "alert-review" / "config.yaml",
                         pipeline.AlertReviewConfig, {"source": __file__})
    return config.model_copy(update={"events": EventsConfig.model_validate(
        {"evidence": {"clips": False}, "webhook": {"url_env": "NOT_SET_IN_TESTS"}}), **changes})


def make_video(path, frames=40, fps=10):
    """Frame ``i`` is a flat grey of brightness ``6 * i``, so a picture tells its time."""
    with VideoWriter(path, fps=fps) as writer:
        for i in range(frames):
            writer.write(np.full((120, 200, 3), 6 * i, np.uint8))
    return path


def time_of(picture):
    return (float(np.median(picture)) + 2) / 6          # the codec darkens by up to 4 levels


def run(tmp_path, script, see, *, boxes=(), frames=40, **changes):
    config = make_config(**changes)
    built = pipeline.AlertReviewPipeline(config, FakeDetector(script), FakeLooker(see),
                                         FakePeople(boxes))
    result = run_pipeline(built, make_video(tmp_path / "v.mp4", frames), tmp_path / "out")
    events = [json.loads(line) for line in
              result.events_path.read_text(encoding="utf-8").splitlines()]
    return result, events, built


def fall(index, episode="down-1", kind="fall", severity="warning"):
    return Event(kind, index, severity, track_id=1, box=BOX, episode=episode,
                 values={"down_s": 1.0}, message="P1 fell")


def test_a_real_fall_goes_out_at_once_with_type_and_severity_unchanged(tmp_path):
    result, events, _ = run(tmp_path, {5: [fall(5)]}, lambda *_: "lying on the floor")
    (event,) = events
    assert (event["type"], event["severity"], event["frame"]) == ("fall", "warning", 5)
    assert event["values"]["down_s"] == 1.0
    review = event["values"]["review"]
    assert review["decision"] == "kept" and review["decided_s"] == 0.5
    assert event["evidence"]["snapshot"]
    assert result.table[0]["decision"] == "kept"


def test_a_false_fall_is_set_aside_two_seconds_later_with_its_snapshot(tmp_path):
    seen = []

    def see(picture, _):
        seen.append(round(time_of(picture)))
        return "bending, on the feet"

    result, events, _ = run(tmp_path, {5: [fall(5)]}, see)
    assert seen == [5, 5, 25, 25]                       # both orders now, both orders at +2 s
    (event,) = events
    assert (event["type"], event["severity"]) == ("alert_set_aside", "info")
    assert event["values"]["original_type"] == "fall"
    assert event["values"]["original_severity"] == "warning"
    assert event["frame"] == 5 and event["evidence"]["snapshot"]
    assert result.table[0]["decided_s"] == 2.5
    assert result.summary["set_aside"] == 1 and result.summary["review"]["questions"] == 4


def test_someone_falling_during_the_two_seconds_is_kept(tmp_path):
    _, events, _ = run(tmp_path, {5: [fall(5)]}, lambda picture, _: "bending, on the feet"
                       if time_of(picture) < 10 else "lying on the floor")
    assert [e["type"] for e in events] == ["fall"]


def test_an_alert_near_the_end_uses_the_last_frame(tmp_path):
    result, events, _ = run(tmp_path, {35: [fall(35)]}, lambda *_: "standing")
    assert [e["type"] for e in events] == ["alert_set_aside"]
    assert events[0]["evidence"]["snapshot"] and result.summary["alerts"] == 1


def test_a_kept_incident_is_not_questioned_again_but_a_set_aside_one_is(tmp_path):
    script = {5: [fall(5)], 30: [fall(30, kind="down_too_long", severity="alarm")]}
    _, events, _ = run(tmp_path, script, lambda *_: "lying on the floor")
    assert [(e["type"], e["severity"]) for e in events] == [("fall", "warning"),
                                                            ("down_too_long", "alarm")]
    assert events[1]["values"]["review"]["seen"] == "same incident, already kept"
    _, events, _ = run(tmp_path / "b", script, lambda picture, _: "standing"
                       if time_of(picture) < 28 else "lying on the floor")
    assert [e["type"] for e in events] == ["alert_set_aside", "down_too_long"]


def violation(index, *missing):
    return Event("ppe_violation", index, "warning", track_id=3, box=BOX, episode="violation-1",
                 values={"missing": list(missing)}, message="person 3")


def test_each_missing_item_is_decided_on_its_own(tmp_path):
    def see(_, text):
        return "hard hat" if "head" in text.splitlines()[2] else "clothes without vest"

    result, events, _ = run(tmp_path, {4: [violation(4, HAT, VEST)]}, see, check="ppe")
    kept = next(e for e in events if e["type"] == "ppe_violation")
    aside = next(e for e in events if e["type"] == "alert_set_aside")
    assert kept["values"]["missing"] == [VEST] and aside["values"]["missing"] == [HAT]
    assert "hard hat" in aside["message"]
    assert len(result.table) == 2


def test_other_events_pass_through_untouched(tmp_path):
    info = Event("got_down", 3, "info", track_id=1, box=BOX, values={"a": 1}, message="slow")
    result, events, _ = run(tmp_path, {3: [info]}, lambda *_: "standing")
    assert events[0]["type"] == "got_down" and events[0]["values"] == {"a": 1}
    assert result.summary["alerts"] == 0 and result.summary["other_events"] == {"got_down": 1}
    with result.table_path.open(encoding="utf-8", newline="") as handle:
        assert next(csv.reader(handle)) == list(pipeline.COLUMNS)


def test_a_failing_model_keeps_the_alert(tmp_path):
    def broken(*_):
        raise RuntimeError("CUDA out of memory")

    result, events, _ = run(tmp_path, {5: [fall(5)]}, broken)
    assert events[0]["type"] == "fall" and events[0]["values"]["review"]["reviewed"] is False
    assert result.summary["kept_without_review"] == 1


def test_two_people_and_a_missing_box_are_kept_without_a_question(tmp_path):
    _, events, _ = run(tmp_path, {4: [violation(4, VEST)]}, lambda *_: "hi-vis vest",
                       boxes=[(10, 10, 25, 90), (32, 10, 50, 90)])
    assert events[0]["values"]["review"]["seen"] == "two people in the box"
    _, events, built = run(tmp_path / "b", {4: [replace(violation(4, VEST), box=None)]},
                           lambda *_: "hi-vis vest")
    assert events[0]["type"] == "ppe_violation" and built.reviewer.questions == 0


def test_too_many_alerts_at_once_are_passed_on(tmp_path):
    script = {5: [fall(5, episode=f"down-{n}") for n in range(4)]}
    review = make_config().review.model_copy(update={"max_waiting": 2})
    _, events, _ = run(tmp_path, script, lambda *_: "standing", review=review)
    kinds = [e["type"] for e in events]
    assert kinds.count("fall") == 2 and kinds.count("alert_set_aside") == 2


def test_without_review_every_alert_is_kept_and_no_model_is_built(tmp_path):
    review = make_config().review.model_copy(update={"enabled": False})
    result, events, built = run(tmp_path, {5: [fall(5)]}, None, review=review)
    assert built.reviewer is None and events[0]["type"] == "fall"
    assert result.summary["kept"] == 1


def test_a_live_source_never_waits_and_passes_the_alert_on_after_the_timeout(monkeypatch):
    release = threading.Event()

    def slow(*_):
        release.wait(5)
        return "standing"

    config = make_config()
    built = pipeline.AlertReviewPipeline(config, FakeDetector({0: [fall(0)]}), FakeLooker(slow),
                                         FakePeople())
    sent = []
    built.events = SimpleNamespace(emit=sent.append)
    clock = [100.0]
    monkeypatch.setattr(pipeline, "monotonic", lambda: clock[0])
    built.start(VideoInfo(200, 120, 10.0, None, realtime=True))
    try:
        built.process(FRAME.copy(), 0)
        built.process(FRAME.copy(), 30)
        assert sent == [] and len(built.pending) == 1
        clock[0] += config.review.timeout_s + 1
        built.process(FRAME.copy(), 31)
        assert [e.type for e in sent] == ["fall"]
        assert sent[0].values["review"]["seen"] == "no answer in time"
    finally:
        release.set()
        built.table()
    assert len(sent) == 1                               # never reported twice


# --------------------------------------------------------------------------- configs, files


def test_both_configs_build_their_detector_with_the_overrides(monkeypatch):
    for name, project, key in (("config.yaml", "fall-detection", "detection"),
                               ("config-ppe.yaml", "ppe-compliance", "vest")):
        config = load_config(PROJECTS_DIR / "alert-review" / name, pipeline.AlertReviewConfig)
        inner = load_project_module(project, "pipeline")
        monkeypatch.setattr(inner, "build_segmenter",
                            lambda c: SimpleNamespace(device="fake", class_names={0: "person"}))
        built = pipeline.build_detector(config)
        section = getattr(built.config, key)
        for dotted, value in config.detector.items():
            if dotted.startswith(f"{key}."):
                assert getattr(section, dotted.split(".")[1]) == value


def test_loading_another_project_keeps_this_ones_modules(monkeypatch):
    """As in ``run.py``: ``logic`` is already imported from this folder under that name."""
    mine = SimpleNamespace(owner="alert-review")
    monkeypatch.setitem(sys.modules, "logic", mine)
    name = "visionforge_project_fall_detection__pipeline"
    monkeypatch.delitem(sys.modules, name, raising=False)
    loaded = load_project_module("fall-detection", "pipeline")
    assert loaded.FallAnalytics.__name__ == "FallAnalytics"
    assert sys.modules["logic"] is mine
    assert CORE_PROJECTS_DIR == PROJECTS_DIR


def test_verified_marker(tmp_path):
    import hashlib

    (tmp_path / "a.bin").write_bytes(b"weights")
    digest = hashlib.sha256(b"weights").hexdigest()
    assert not vlm.is_ready(tmp_path)
    with pytest.raises(ValueError, match="SHA-256"):
        vlm.verify(tmp_path, {"a.bin": "0" * 64})
    vlm.verify(tmp_path, {"a.bin": digest})
    assert vlm.is_ready(tmp_path)
    (tmp_path / "a.bin").write_bytes(b"cut")
    assert not vlm.is_ready(tmp_path)


def test_a_full_gpu_is_an_error_not_a_silent_switch(monkeypatch):
    import torch

    monkeypatch.setattr(vlm, "select_device", lambda prefer: "cuda:0")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (4 * 2**30, 16 * 2**30))
    with pytest.raises(RuntimeError, match="--review-device cpu"):
        vlm.pick_device("auto")


def test_the_tile_stays_inside_the_picture():
    for box in ((0, 0, 20, 20), (180, 100, 260, 160), (-10, -10, 400, 400)):
        assert pipeline.tile(FRAME, box).shape == (220, 220, 3)


def test_cards_fit_small_and_large_pictures():
    case = logic.Case(1, FALL, 0, BOX)
    case.give_up("a very long reason that has to be broken into several lines to fit the card")
    item = pipeline.Pending(case, fall(0), 0.0, FRAME, tiles=[pipeline.tile(FRAME, BOX)])
    for shape in ((120, 200, 3), (720, 1280, 3), (1920, 1080, 3)):
        scene = np.zeros(shape, np.uint8)
        pipeline.draw_cards(scene, [item] * 3)
        assert scene.any()
