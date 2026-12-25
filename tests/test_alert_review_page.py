"""The second look page of alert review and ``call_back.py``: what the page holds after a run with
the fake detector and the fake model, the doubts, and the alerts a person sends on later (no
weights, no network)."""

from __future__ import annotations

import json
import urllib.error

import pytest
from conftest import PROJECTS_DIR, load_project_module
from test_alert_review import (
    BOX,
    HAT,
    LIMITS,
    VEST,
    FakeDetector,
    FakeLooker,
    FakePeople,
    fall,
    make_config,
    make_video,
    run,
    violation,
)

from core.config import NULL, WebhookConfig, load_config
from core.runner import run_pipeline

logic = load_project_module("alert-review", "logic")
pipeline = load_project_module("alert-review", "pipeline")
pages = load_project_module("alert-review", "second_look_page")
back = load_project_module("alert-review", "call_back")

BENDING, STANDING, FLOOR = "bending, on the feet", "standing", "lying on the floor"


def page_data(path) -> dict:
    text = path.read_text(encoding="utf-8")
    return json.JSONDecoder().raw_decode(text, text.index("const DATA=") + len("const DATA="))[0]


def look(tmp_path, script, see, **more) -> tuple[dict, list[dict], object]:
    result, events, _ = run(tmp_path, script, see, **more)
    return page_data(result.extras["second look"]), events, result


# --------------------------------------------------------------------------- the page


def test_a_set_aside_fall_shows_both_pictures_and_every_answer(tmp_path):
    data, events, result = look(tmp_path, {5: [fall(5)]}, lambda *_: BENDING)
    (alert,) = data["alerts"]
    assert alert["aside"] and alert["reviewed"] and alert["seen"] == BENDING
    assert (alert["type"], alert["severity"], alert["person"]) == ("fall", "warning", 1)
    assert alert["id"] == events[0]["id"]                # call_back.py finds it in the log
    assert (alert["at"], alert["decided"]) == (0.5, 2.5)
    assert [(v["name"], v["at"], len(v["answers"])) for v in alert["looks"]] == [
        ("At the alert", 0.5, 2), ("2.0 s later", 2.5, 2)]
    assert all(v["picture"] and a["clears"] for v in alert["looks"] for a in v["answers"])
    assert alert["asked"] == logic.QUESTION[logic.FALL]
    assert alert["box"] == list(BOX)                     # the video is narrower than the page's
    assert result.extras["second look"].name == "v_second_look.html"


def test_sent_on_and_set_aside_match_the_summary_and_the_table(tmp_path):
    def see(_, text):
        return "hard hat" if "head" in text.splitlines()[2] else "clothes without vest"

    data, _, result = look(tmp_path, {4: [violation(4, HAT, VEST)]}, see, check="ppe")
    assert data["check"] == "ppe"
    assert [(a["kind"], a["aside"], a["title"]) for a in data["alerts"]] == [
        (row["check"], row["decision"] == logic.SET_ASIDE, title)
        for row, title in zip(result.table, ["No hard hat", "No safety vest"], strict=True)]
    assert sum(a["aside"] for a in data["alerts"]) == result.summary["set_aside"] == 1


def test_an_alert_nobody_asked_about_has_a_picture_and_no_answer(tmp_path):
    script = {5: [fall(5)], 30: [fall(30, kind="down_too_long", severity="alarm")]}
    data, _, _ = look(tmp_path, script, lambda *_: FLOOR)
    later = data["alerts"][1]
    assert not later["aside"] and not later["reviewed"] and later["asked"] == ""
    assert later["looks"][0]["picture"] and later["looks"][0]["answers"] == []
    assert later["doubt"] == ""                          # it belongs to an incident sent on


def test_nothing_raised_no_page_section_and_another_video(tmp_path):
    data, _, _ = look(tmp_path, {}, lambda *_: FLOOR)
    assert data["alerts"] == [] and data["parts"] == [[0, 4.0, 0]]
    result, _, _ = run(tmp_path / "b", {5: [fall(5)]}, lambda *_: FLOOR, page=None)
    assert "second look" not in result.extras
    assert not list((tmp_path / "b" / "out").glob("*_second_look.html"))
    config = load_config(PROJECTS_DIR / "alert-review" / "config.yaml",
                         pipeline.AlertReviewConfig, {"source": __file__, "page": NULL})
    assert config.page is None


@pytest.mark.parametrize("name", ["config.yaml", "config-ppe.yaml"])
def test_the_note_says_what_the_page_is_not(name):
    config = load_config(PROJECTS_DIR / "alert-review" / name, pipeline.AlertReviewConfig)
    assert "Not a safety device" in config.page.note and "licen" in config.page.note.lower()


# --------------------------------------------------------------------------- doubts


def made(number=1, *answers, decision=logic.SET_ASIDE, reviewed=True, reason="", episode="a",
         at=0.0):
    read = [logic.Answer(view, "given", next(o for o in logic.OPTIONS[logic.FALL]
                                             if o.short == short), p, p, 1.0)
            for view, short, p in answers]
    return pages.Look(number, logic.FALL, "fall", "warning", 1, episode, f"e{number}", at, at,
                      BOX, logic.Verdict(decision, reason, reviewed), read)


def test_doubts_come_from_the_answers_and_the_detector_only():
    sure, low = ("now", STANDING, 0.99), ("now", BENDING, 0.92)
    aside = made(1, sure, sure)
    assert pages.doubt(aside, [aside], LIMITS) == ""
    again = made(2, sure, at=1.8)
    assert pages.doubt(aside, [aside, again], LIMITS) == "The detector raised it again 1.8 s later"
    other = made(2, sure, at=1.8, episode="b")
    assert pages.doubt(aside, [aside, other], LIMITS) == ""
    sent = made(2, ("now", FLOOR, 0.99), decision=logic.KEPT)
    assert "was sent on" in pages.doubt(aside, [aside, sent], LIMITS)
    assert "only just sure enough: 92%" in pages.doubt(made(1, sure, low), [], LIMITS)


def test_doubts_of_alerts_sent_on():
    split = made(1, ("now", BENDING, 0.97), ("now", FLOOR, 0.99), decision=logic.KEPT)
    assert pages.doubt(split, [split], LIMITS) == (
        f"Two answers to the same picture: {BENDING}, then {FLOOR}")
    weak = made(1, ("now", STANDING, 0.7), decision=logic.KEPT)
    assert "not sure enough: standing, 70%" in pages.doubt(weak, [weak], LIMITS)
    unseen = made(1, decision=logic.KEPT, reviewed=False, reason="model error")
    assert pages.doubt(unseen, [unseen], LIMITS) == "Sent on without a look: model error"


# --------------------------------------------------------------------------- call back


@pytest.fixture
def held(tmp_path):
    """The event log of a run with one alert set aside, and a file of answers calling it back."""
    built = pipeline.AlertReviewPipeline(make_config(), FakeDetector({5: [fall(5)]}),
                                         FakeLooker(lambda *_: BENDING), FakePeople())
    result = run_pipeline(built, make_video(tmp_path / "v.mp4"), tmp_path / "out")
    data = page_data(result.extras["second look"])
    answers = tmp_path / "v_answers.json"
    answers.write_text(json.dumps({"page": "second-look", "key": data["key"],
                                   "events": "v_events.jsonl", "answers": {
                                       data["alerts"][0]["id"]: {"a": "real", "by": "night desk",
                                                                 "n": "slid off"}}}),
                       encoding="utf-8")
    return answers, result.events_path


def log_of(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


ENV = {"VISIONFORGE_WEBHOOK_URL": "https://hooks.example/abc"}
QUICK = WebhookConfig(retries=0, backoff_s=0)


def test_a_called_back_alert_is_sent_once_with_its_own_type_and_time(held):
    answers, events = held
    sent = []
    added, failed = back.call_back(answers, events, QUICK, environ=ENV,
                                   opener=lambda request, _: sent.append(json.loads(request.data)))
    assert len(added) == len(sent) == 1 and failed == []
    before, after = log_of(events)
    assert (after["type"], after["severity"]) == ("fall", "warning")
    assert (after["video_s"], after["frame"]) == (before["video_s"], before["frame"])
    assert after["id"] == before["id"] + "-back" and "original_type" not in after["values"]
    review = after["values"]["review"]
    assert (review["decision"], review["by"], review["note"]) == ("called back", "night desk",
                                                                  "slid off")
    assert before["type"] == "alert_set_aside"           # the first decision stays in the log
    assert back.call_back(answers, events, QUICK, environ=ENV, opener=None) == ([], [])


def test_what_did_not_arrive_is_tried_again(held):
    answers, events = held

    def refuse(*_):
        raise urllib.error.URLError("refused")

    added, failed = back.call_back(answers, events, QUICK, environ=ENV, opener=refuse)
    assert added == [] and len(failed) == 1 and len(log_of(events)) == 1
    added, failed = back.call_back(answers, events, QUICK, environ=ENV, opener=lambda *_: None)
    assert len(added) == 1 and failed == [] and len(log_of(events)) == 2


def test_log_only_sends_nothing_and_other_answers_call_nothing_back(held):
    answers, events = held
    added, _ = back.call_back(answers, events, QUICK, send=False, environ={})
    assert len(added) == 1
    records = log_of(events)[:1]
    for said in ({"a": "not"}, {"a": "cannot"}, {}):
        assert back.called_back(records, {records[0]["id"]: said}) == []
