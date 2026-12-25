"""The event desk: what it makes of an events file, and that every project's words fit."""

from __future__ import annotations

import json
import re

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from core.config import EventsConfig, load_config
from core.desk import (
    DeskConfig,
    desk_data,
    event_files,
    is_sample,
    load_words,
    show,
    write_desk,
)
from core.desk import Media as DeskMedia
from core.events import Event, EventSource
from core.paths import ASSETS_DIR, REPO_ROOT
from core.runner import run_pipeline
from core.video import VideoWriter

WORDS = {
    "title": "Gate <1>", "subject": {"one": "person", "many": "people"},
    "types": {"fall": "Fall", "down_too_long": "On the floor too long"},
    "facts": {"down_s": {"label": "Down since", "unit": "s"},
              "time_s": {"label": "On the floor", "unit": "s"}, "how": {"label": "Ended"}},
    "columns": ["how"], "measure": {"value": "time_s", "label": "On the floor", "unit": "s"},
    "test_values": ["staged"], "opens": "picture",
}


def event(number, kind, severity, at, track=None, episode=None, evidence=None, **values):
    return {"schema": "visionforge.event/1", "id": f"run-{number:05d}",
            "time": "2026-12-24T08:00:01.000Z", "type": kind, "severity": severity,
            "message": f"{kind} at {at}", "project": "demo", "camera": "gate", "run": "run",
            "frame": int(at * 10), "video_s": at, "track_id": track, "zone": None,
            "box": [10, 10, 40, 60] if track is not None else None, "episode": episode,
            "values": values, "evidence": evidence}


@pytest.fixture
def run(tmp_path):
    """One recording: a fall that becomes an alarm, one that does not, and two remarks."""
    folder = tmp_path / "gate-1"
    (folder / "gate_evidence").mkdir(parents=True)
    picture = np.full((90, 160, 3), 90, np.uint8)
    for name in ("a", "b"):
        cv2.imwrite(str(folder / f"gate_evidence/{name}.jpg"), picture)
    with VideoWriter(folder / "gate_evidence/a.mp4", 10) as writer:
        for _ in range(12):
            writer.write(picture)
    proof = {"snapshot": "gate_evidence/a.jpg", "clip": "gate_evidence/a.mp4"}
    later = {"snapshot": "gate_evidence/b.jpg", "clip": "gate_evidence/a.mp4"}
    events = [
        event(1, "fall", "warning", 3.0, 7, "down-1", proof | {"clip_from_s": 1, "clip_to_s": 5},
              down_s=2.5, staged=""),
        event(2, "down_too_long", "alarm", 6.0, 7, "down-1",
              later | {"clip_from_s": 4, "clip_to_s": 8}, down_s=2.5, staged="yes"),
        event(3, "down_ended", "info", 9.0, 7, "down-1", how="got_up", time_s=6.5, down_s=None),
        event(4, "fall", "warning", 12.0, 8, "down-2", down_s=11.0),
        event(5, "got_down", "info", 13.0, 9, "down-3", time_s=1.0),
        event(6, "shift_report", "info", 14.0),
    ]
    path = folder / "gate_events.jsonl"
    path.write_bytes("\n".join(map(json.dumps, events)).encode())
    (folder / "gate_summary.json").write_text(json.dumps(
        {"video": {"width": 160, "height": 90, "fps": 10}, "frames_processed": 200}))
    return path


def test_the_worst_alarm_comes_first_when_the_project_ranks_them(run, tmp_path):
    assert [x["title"] for x in data_of([run], tmp_path)["incidents"]] == [
        "On the floor too long", "Fall"]
    rank = {"value": "down_s", "worst": "largest", "label": "Down", "unit": "s"}
    data = data_of([run], tmp_path, rank=rank)
    assert [x["rank"] for x in data["incidents"]] == [11.0, 2.5]
    data = data_of([run], tmp_path, rank=rank | {"worst": "smallest"})
    assert [x["rank"] for x in data["incidents"]] == [2.5, 11.0]
    data = data_of([run], tmp_path, rank=rank | {"value": "time_s"})  # not every alarm has it
    assert data["incidents"][-1]["rank"] is None


def data_of(files, tmp_path, **changes):
    words = DeskConfig.model_validate(WORDS | changes)
    return desk_data(files, words, DeskMedia(tmp_path / "desk.html", words.embed_mb))


def test_events_of_one_episode_become_one_alarm(run, tmp_path):
    data = data_of([run], tmp_path)
    first, second = data["incidents"]
    assert first["title"] == "On the floor too long", "the most severe event names it"
    assert (first["t0"], first["t1"]) == (6.0, 9.0)
    assert [step["t"] for step in first["log"]] == [3.0, 6.0, 9.0]
    assert first["facts"] == [["Down since", "2.5 s"], ["On the floor", "6.5 s"],
                              ["Ended", "got up"]], "completed by the later events"
    assert (first["clip"]["from"], first["clip"]["to"]) == (1, 8), "one file, both alarms"
    assert first["test"] and first["who"] == "Person 7" and data["opens"] == "picture"
    assert second["title"] == "Fall" and second["clip"] is None and not second["test"]
    assert data["notes"] == ["Shift_report at 14.0"] and data["cameras"][0]["length"] == 20


def test_every_subject_has_a_record_even_without_an_alarm(run, tmp_path):
    rows = {row["name"]: row for row in data_of([run], tmp_path)["records"]}
    assert list(rows) == ["Person 7", "Person 8", "Person 9"]
    assert len(rows["Person 7"]["ids"]) == 1 and rows["Person 7"]["total"] == 6.5
    assert rows["Person 7"]["cells"] == ["got up"] and rows["Person 7"]["thumb"]
    assert rows["Person 9"]["ids"] == [] and rows["Person 9"]["total"] == 1.0


def test_two_recordings_share_a_desk_and_keep_their_names(run, tmp_path):
    other = tmp_path / "gate-2" / run.name
    other.parent.mkdir()
    other.write_bytes(run.read_bytes().replace(b'"run": "run"', b'"run": "two"'))
    data = data_of([run, other], tmp_path)
    assert [camera["name"] for camera in data["cameras"]] == ["gate", "gate (gate-2)"]
    assert len({incident["id"] for incident in data["incidents"]}) == 4
    assert data["key"] != data_of([run], tmp_path)["key"], "answers belong to one desk"


def test_page_is_complete_and_text_from_files_stays_text(run, tmp_path):
    events = run.read_text(encoding="utf-8").replace("fall at 3.0", "</script><b>x")
    run.write_bytes(events.encode())
    page = write_desk([run], tmp_path / "desk.html", DeskConfig.model_validate(WORDS))
    text = page.read_text(encoding="utf-8")
    assert "<title>Gate &lt;1&gt;</title>" in text and "</script><b>x" not in text
    assert not re.search(r"/\*(THEME|DATA)\*/|<!--MEDIA-->", text)
    named = set(re.findall(r'"(?:src|thumb|picture)":"(\d+)"', text))
    assert named and named <= set(re.findall(r'id="m-(\d+)"', text))
    assert b"\r" not in page.read_bytes()


def test_large_clips_stay_beside_the_page(run, tmp_path):
    data = data_of([run], tmp_path, embed_mb=0)
    assert data["incidents"][0]["clip"]["src"] == "file:gate-1/gate_evidence/a.mp4"


def test_missing_evidence_is_no_error(run, tmp_path):
    for path in (run.parent / "gate_evidence").iterdir():
        path.unlink()
    first = data_of([run], tmp_path)["incidents"][0]
    assert first["clip"] is None and first["picture"] == "" and first["thumb"] == ""


def test_wrong_words_are_refused(run, tmp_path):
    with pytest.raises(ValueError, match="colour"):
        data_of([run], tmp_path, columns=["colour"])
    with pytest.raises(ValidationError, match="every id once"):
        DeskConfig(decisions=[{"id": "a", "label": "A"}, {"id": "a", "label": "B"}])


@pytest.mark.parametrize(("value", "text"), [
    (True, "yes"), (3.0, "3"), (0.125, "0.12"), (123.46, "123.5"), (["no_vest", 2], "no vest, 2")])
def test_show(value, text):
    assert show(value) == text


class Bell(EventSource):
    """A pipeline that rings once."""

    def start(self, info):
        self.info = info

    def process(self, frame, index):
        if index == 3:
            self.events.emit(Event("bell", index, "warning", message="it rang"))
        return frame

    def summary(self):
        return {}

    def table(self):
        return []


def test_a_run_writes_its_desk(tmp_path):
    source = tmp_path / "yard.mp4"
    with VideoWriter(source, 10) as writer:
        for _ in range(12):
            writer.write(np.zeros((64, 96, 3), np.uint8))
    words = tmp_path / "desk.yaml"
    words.write_text("title: Yard bell")
    result = run_pipeline(Bell(), source, tmp_path / "out", events=EventsConfig(desk=words))
    page = result.extras["event desk"]
    assert page.name == "yard_desk.html" and "it rang" in page.read_text(encoding="utf-8").lower()
    assert event_files(tmp_path / "out") == [result.events_path]


@pytest.mark.parametrize("path", sorted((REPO_ROOT / "projects").glob("*/desk.yaml")),
                         ids=lambda path: path.parent.name)
def test_project_words_name_things_the_project_writes(path):
    words, folder = load_words(path), path.parent
    code = "\n".join(file.read_text(encoding="utf-8") for file in folder.glob("*.py"))
    numbers = [extra.value for extra in (words.measure, words.rank) if extra]
    keys = [*words.facts, *words.test_values, *numbers]
    if words.subject.id not in ("track_id", "camera"):
        keys.append(words.subject.id)
    missing = [key for key in keys if not re.search(rf'["\']{key}["\']|\b{key}\b\s*[:=]', code)]
    missing += [kind for kind in words.types
                if not re.search(rf'["\']({kind}|{kind.removeprefix("camera_")})["\']', code)]
    assert not missing
    assert set(words.columns) <= set(words.facts)
    from core.config import ProjectConfig

    class Loose(ProjectConfig):
        model_config = {"extra": "ignore"}

    assert load_config(folder / "config.yaml", Loose).events.desk == path


def test_the_credit_of_a_sample_is_not_shown_for_another_video(tmp_path):
    words, own = REPO_ROOT / "projects/near-miss/desk.yaml", ASSETS_DIR / "near-miss/sample.mp4"
    copy, other = tmp_path / "upload.mp4", tmp_path / "sample.mp4"
    copy.write_bytes(own.read_bytes())
    other.write_bytes(b"another video")
    assert is_sample(words, own) and is_sample(words, copy) and not is_sample(words, other)
    assert not is_sample(words, "rtsp://camera")
    assert "Jack Kennedy" in load_words(words, sample=True).note
    assert "Jack Kennedy" not in load_words(words).note
