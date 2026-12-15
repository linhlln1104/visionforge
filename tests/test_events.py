"""core.events: the event format, evidence (ring, clips, gaps, disk limit), the webhook and
the runner's hub - on synthetic frames and a fake opener; no model, no network beyond
127.0.0.1."""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.error
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

import core.video
from core.config import (
    EventsConfig,
    EvidenceConfig,
    ProjectConfig,
    WebhookConfig,
    load_config,
)
from core.events import (
    NULL_HUB,
    SCHEMA,
    SIGNATURE_HEADER,
    Event,
    EventHub,
    EventSource,
    EvidenceRecorder,
    NullHub,
    WebhookSender,
    make_receiver,
    redact_url,
    sign,
    verify_signature,
)
from core.runner import run_pipeline
from core.video import VideoInfo, VideoWriter, video_info

FPS = 10.0
SIZE = (64, 48)


def frame(value: int = 0) -> np.ndarray:
    return np.full((SIZE[1], SIZE[0], 3), value % 256, np.uint8)


def hub(tmp_path: Path, config: EventsConfig | None = None, **kwargs) -> EventHub:
    options = {"fps": FPS, "frame_size": SIZE, "project": "demo", "camera": "cam 1",
               "started": datetime(2026, 12, 15, 4, 0, 0, tzinfo=UTC), "log": lambda _: None,
               "environ": {}}
    options.update(kwargs)
    return EventHub(config or EventsConfig(), tmp_path, "clip", **options)


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# -- the format ---------------------------------------------------------------------------

def test_event_checks_its_fields_and_converts_numpy_values():
    event = Event("fall", np.int64(12), "alarm", track_id=np.int32(3),
                  box=np.array([1, 2, 3, 4], np.float32))
    assert event.frame == 12 and event.track_id == 3 and event.box == (1.0, 2.0, 3.0, 4.0)
    for bad in ({"type": "Fall!"}, {"severity": "critical"}, {"frame": -1},
                {"box": (1, 2, 3)}, {"box": (0, 0, float("nan"), 1)}):
        with pytest.raises(ValueError):
            Event(**{"type": "fall", "frame": 0, **bad})


def test_records_have_ids_times_and_no_local_paths(tmp_path):
    events = hub(tmp_path, EventsConfig(evidence=EvidenceConfig(enabled=False)))
    first = events.emit(Event("fall", 15, "warning", track_id=2, box=(1, 2, 30, 40),
                              values={"drop": np.float32(0.5), "n": np.int64(3)},
                              episode="down-1", message="P2 fell"))
    second = events.emit(Event("down_ended", 25, values={"status": "recovered"}))
    events.frame(25, frame())
    with pytest.raises(TypeError, match="path"):
        events.emit(Event("bad", 26, values={"file": tmp_path / "x.jpg"}))
    stats = events.close()

    records = lines(tmp_path / "clip_events.jsonl")
    assert [r["id"] for r in records] == [first, second]
    assert first != second and first.startswith(events.run_id) and first.endswith("-00001")
    one = records[0]
    assert one["schema"] == SCHEMA and one["project"] == "demo" and one["camera"] == "cam-1"
    assert one["time"] == "2026-12-15T04:00:01.500Z", "a file: run start + video time"
    assert one["video_s"] == 1.5 and one["box"] == [1.0, 2.0, 30.0, 40.0]
    assert one["values"] == {"drop": 0.5, "n": 3} and one["evidence"] is None
    text = (tmp_path / "clip_events.jsonl").read_text(encoding="utf-8")
    assert str(tmp_path) not in text and "\\\\" not in text
    assert stats["events"] == 2 and stats["by_type"] == {"down_ended": 1, "fall": 1}


def test_a_live_source_stamps_events_with_the_wall_clock(tmp_path):
    events = hub(tmp_path, EventsConfig(evidence=EvidenceConfig(enabled=False)), live=True)
    events.emit(Event("fall", 10))
    events.frame(10, frame())
    events.close()
    stamped = datetime.fromisoformat(lines(events.path)[0]["time"].replace("Z", "+00:00"))
    assert abs((datetime.now(UTC) - stamped).total_seconds()) < 5


# -- evidence -----------------------------------------------------------------------------

def recorder(tmp_path: Path, **evidence) -> EvidenceRecorder:
    return EvidenceRecorder(tmp_path / "evidence", FPS, EvidenceConfig(**evidence),
                            log=lambda _: None)


def test_the_ring_holds_seconds_of_video_not_a_number_of_frames(tmp_path):
    ring = recorder(tmp_path, before_s=1.0)  # 10 frames at 10 fps
    for index in range(0, 101, 5):  # a live source that skips every other ... frame
        ring.push(index, frame(index))
        ring.flush()
    assert [index for index, _ in ring.ring] == [90, 95, 100]
    for index in range(101, 131):  # a file: every frame
        ring.push(index, frame(index))
        ring.flush()
    assert [index for index, _ in ring.ring] == list(range(120, 131))
    ring.close()


def test_overlapping_clip_windows_share_one_clip_up_to_max_clip_s(tmp_path):
    clips = recorder(tmp_path, before_s=2.0, after_s=1.0, max_clip_s=5.0)
    assert clips.clip("a.mp4", 30) == "a.mp4"           # 10 .. 40
    assert clips.clip("b.mp4", 35) == "a.mp4"           # overlaps: a now runs to 45
    assert clips._clips[0].until == 45
    assert clips.clip("c.mp4", 75) == "c.mp4"           # 55 .. 85: separate
    assert clips.clip("d.mp4", 100) == "d.mp4", "overlaps c, but c would last 5.5 s"
    clips.close()


def test_a_clip_covers_before_and_after_and_is_written(tmp_path):
    clips = recorder(tmp_path, before_s=1.0, after_s=0.5)
    for index in range(40):
        clips.push(index, frame(index * 5))
        clips.flush()
        if index == 20:
            clips.clip("e.mp4", 20)
    clips.close()
    info = video_info(tmp_path / "evidence" / "e.mp4")
    assert info.total_frames == 16 and info.fps == FPS, "frames 10 .. 25"
    assert clips.stats()["clips"] == 1 and clips.bytes_written > 0


def test_a_stream_gap_is_shortened_in_the_clip(tmp_path):
    clips = recorder(tmp_path, before_s=5.0, after_s=5.0, max_gap_s=1.0)
    for index in [*range(0, 10), *range(130, 140)]:  # 12 s without frames in between
        clips.push(index, frame(index))
        clips.flush()
        if index == 5:
            clips.clip("gap.mp4", 5)
    clips.close()
    frames = video_info(tmp_path / "evidence" / "gap.mp4").total_frames
    assert clips.gaps_shortened == 1
    assert frames == 10 + 10 + 1, "frames 0-9, 1 s held with a caption, then frame 130 only"


def test_snapshots_mark_the_box_scaled_to_the_annotated_frame(tmp_path):
    events = hub(tmp_path, frame_size=(32, 24))  # the annotated frame is twice as large
    events.emit(Event("fall", 3, "warning", box=(8, 6, 16, 12)))
    events.frame(3, frame(128))
    events.close()
    record = lines(events.path)[0]
    snapshot = tmp_path / record["evidence"]["snapshot"]
    assert record["evidence"]["snapshot"] == f"clip_evidence/{record['id']}.jpg"
    image = core.video.cv2.imread(str(snapshot))
    assert image.shape == (48, 64, 3)
    red = (image[:, :, 2] > 180) & (image[:, :, 1] < 100)
    ys, xs = np.nonzero(red)
    assert 8 < xs.min() < 16 and 32 < xs.max() < 40, "the box is drawn at 2x: 16 .. 32"
    assert record["evidence"]["clip"] == f"clip_evidence/{record['id']}.mp4"


def test_an_event_can_bring_its_own_snapshot_image_and_extra_images(tmp_path):
    events = hub(tmp_path, frame_size=(32, 24))
    kept = frame(200)  # an earlier annotated frame the pipeline kept (same size as the rest)
    heat = np.zeros((10, 12, 3), np.uint8)
    event = Event("helmet_violation", 3, "warning", box=(8, 6, 16, 12), image=kept,
                  extras={"heat_map": heat})
    kept[:] = 0  # the event holds its own copy
    events.emit(event)
    events.frame(3, frame(5))
    events.close()
    record = lines(events.path)[0]
    assert "image" not in record and "extras" not in record
    expected = f"clip_evidence/{record['id']}_heat_map.jpg"
    assert record["evidence"]["extras"] == {"heat_map": expected}
    snapshot = core.video.cv2.imread(str(tmp_path / record["evidence"]["snapshot"]))
    extra = core.video.cv2.imread(str(tmp_path / record["evidence"]["extras"]["heat_map"]))
    assert extra.shape == (10, 12, 3)
    away_from_box = snapshot[2, 60]
    assert abs(int(away_from_box[0]) - 200) < 30, "the kept image, not the frame finished"
    assert events.recorder.stats()["extras"] == 1


def test_an_event_emitted_after_the_last_frame_gets_its_own_image_but_no_clip(tmp_path):
    events = hub(tmp_path, frame_size=(32, 24))
    events.frame(1, frame(5))
    events.emit(Event("helmet_violation", 1, "warning", image=frame(120)))
    events.close()
    evidence = lines(events.path)[0]["evidence"]
    assert "snapshot" in evidence and "clip" not in evidence


def test_event_extras_need_simple_names_and_images_three_channels():
    with pytest.raises(ValueError):
        Event("x", 0, extras={"Heat Map": np.zeros((2, 2, 3))})
    with pytest.raises(ValueError):
        Event("x", 0, image=np.zeros((2, 2)))


def test_info_events_get_no_evidence_unless_they_ask(tmp_path):
    events = hub(tmp_path)
    events.emit(Event("note", 1, "info"))
    events.emit(Event("pickup", 1, "info", evidence=True))
    events.emit(Event("cut", 1, "alarm", evidence=False))
    events.frame(1, frame())
    events.close()
    assert [r["evidence"] is not None for r in lines(events.path)] == [False, True, False]


def test_evidence_stops_at_the_disk_limit_with_a_message(tmp_path):
    said: list[str] = []
    events = hub(tmp_path, EventsConfig(evidence=EvidenceConfig(max_disk_mb=0.001)),
                 log=said.append)
    big = np.random.default_rng(0).integers(0, 255, (48, 64, 3), np.uint8)
    for index in range(1, 6):
        events.emit(Event("fall", index, "warning"))
        events.frame(index, big)
        events.recorder.flush()
        time.sleep(0.2)  # let the writer catch up so the next event sees the bytes
    stats = events.close()
    with_evidence = [r for r in lines(events.path) if r["evidence"]]
    assert 1 <= len(with_evidence) < 5 and stats["events"] == 5, "events are still logged"
    assert stats["evidence"]["limit_hit"]
    assert any("max_disk_mb" in line for line in said)


def test_a_new_run_replaces_the_previous_runs_evidence(tmp_path):
    folder = tmp_path / "clip_evidence"
    folder.mkdir()
    (folder / "old.jpg").write_bytes(b"x")
    (folder / "notes.txt").write_text("mine", encoding="utf-8")
    hub(tmp_path).close()
    assert not (folder / "old.jpg").exists() and (folder / "notes.txt").exists()


# -- webhook ------------------------------------------------------------------------------

class FakeOpener:
    """Answers with the given outcomes in turn (an int is a status, an exception is raised)."""

    def __init__(self, *outcomes) -> None:
        self.outcomes = list(outcomes)
        self.requests = []

    def __call__(self, request, timeout):
        self.requests.append(request)
        outcome = self.outcomes.pop(0) if self.outcomes else 204
        if isinstance(outcome, BaseException):
            raise outcome
        if isinstance(outcome, float):
            time.sleep(outcome)
            return 204
        return outcome


def http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://x/", code, "error", {}, None)


def sender(opener, url="https://user:pw@hooks.example/abc?token=SECRET", log=None, **config):
    secret = config.pop("secret", None)
    return WebhookSender(url, WebhookConfig(**{"backoff_s": 0.01, **config}), secret=secret,
                         log=log or (lambda _: None), opener=opener)


def test_webhook_retries_server_errors_and_timeouts_then_delivers():
    opener = FakeOpener(http_error(503), TimeoutError(), urllib.error.URLError("refused"), 204)
    post = sender(opener, retries=4)
    post.send({"id": "a", "type": "fall"})
    post.close(wait_s=5)
    assert post.stats()["sent"] == 1 and post.attempts == 4 and post.failed == 0
    assert json.loads(opener.requests[0].data) == {"id": "a", "type": "fall"}


def test_webhook_gives_up_after_its_retries_and_on_a_client_error():
    said: list[str] = []
    post = sender(FakeOpener(*[http_error(500)] * 10), retries=2, log=said.append)
    post.send({"id": "a"})
    post.close(wait_s=5)
    assert post.failed == 1 and post.attempts == 3
    assert "SECRET" not in " ".join(said) and "user" not in " ".join(said)
    assert "https://hooks.example/..." in said[-1]

    final = sender(FakeOpener(http_error(404)), retries=5)
    final.send({"id": "b"})
    final.close(wait_s=5)
    assert final.failed == 1 and final.attempts == 1


def test_webhook_close_waits_only_close_wait_s_for_a_dead_endpoint():
    post = sender(FakeOpener(*[TimeoutError()] * 50), retries=10, backoff_s=1.0)
    for number in range(3):
        post.send({"id": str(number)})
    started = time.perf_counter()
    post.close(wait_s=0.5)
    assert time.perf_counter() - started < 1.5
    assert post.sent == 0 and post.undelivered + post.failed == 3 and post.undelivered >= 2


def test_webhook_signs_the_body_with_hmac_sha256():
    opener = FakeOpener()
    post = sender(opener, secret="s3cret")
    post.send({"id": "a", "type": "fall"})
    post.close(wait_s=5)
    request = opener.requests[0]
    header = request.get_header(SIGNATURE_HEADER.capitalize())
    assert header == sign(request.data, "s3cret") and header.startswith("sha256=")
    assert verify_signature(request.data, header, "s3cret")
    assert not verify_signature(request.data + b" ", header, "s3cret")


def test_webhook_dry_run_prints_instead_of_sending():
    opener, said = FakeOpener(), []
    post = sender(opener, url=None, dry_run=True, log=said.append)
    post.send({"id": "a", "type": "fall", "severity": "alarm"})
    post.close(wait_s=5)
    assert opener.requests == [] and "would POST" in said[0] and post.sent == 1


def test_webhook_url_and_secret_come_only_from_the_environment(tmp_path):
    opener = FakeOpener()
    environ = {"VISIONFORGE_WEBHOOK_URL": "http://127.0.0.1:9/hook?k=1",
               "VISIONFORGE_WEBHOOK_SECRET": "k"}
    said: list[str] = []
    events = hub(tmp_path, EventsConfig(evidence=EvidenceConfig(enabled=False)),
                 environ=environ, opener=opener, log=said.append)
    events.emit(Event("note", 1, "info"))           # below webhook.min_severity (warning)
    events.emit(Event("fall", 1, "alarm"))
    events.frame(1, frame())
    stats = events.close()
    assert len(opener.requests) == 1 and stats["webhook"]["sent"] == 1
    assert opener.requests[0].get_header(SIGNATURE_HEADER.capitalize()) is not None
    assert "k=1" not in " ".join(said) and "http://127.0.0.1:9/..." in said[0]
    off = hub(tmp_path / "off")
    assert off.sender is None, "no variable, no webhook"
    off.close()
    with pytest.raises(ValidationError, match="environment"):
        WebhookConfig(url_env="https://hooks.example/abc")


def test_webhook_delivers_to_the_local_test_receiver(tmp_path):
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", 7891)) == 0:
            pytest.skip("127.0.0.1:7891 is in use")
    server = make_receiver(7891, out=tmp_path / "got.jsonl", secret="k", fail_first=1,
                           log=lambda _: None)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        post = WebhookSender("http://127.0.0.1:7891/", WebhookConfig(backoff_s=0.05),
                             secret="k", log=lambda _: None)
        post.send({"id": "a", "type": "fall"})
        post.send({"id": "a", "type": "fall"})  # at least once: the receiver sees a repeat
        post.close(wait_s=10)
    finally:
        server.shutdown()
        server.server_close()
    assert post.sent == 2 and post.attempts == 3, "the first POST got a 503 and was retried"
    assert [r["id"] for r in server.received] == ["a", "a"]
    assert [json.loads(line)["repeat"] for line in
            (tmp_path / "got.jsonl").read_text(encoding="utf-8").splitlines()] == [False, True]


def test_redact_url_keeps_only_scheme_host_and_port():
    assert redact_url("https://u:p@h.example:8443/x/y?token=z") == "https://h.example:8443/..."


# -- config -------------------------------------------------------------------------------

def test_events_config_is_optional_strict_and_overridable(tmp_path):
    (tmp_path / "c.yaml").write_text("source: a.mp4\noutput_dir: out\n", encoding="utf-8")
    assert load_config(tmp_path / "c.yaml", ProjectConfig).events is None
    config = load_config(tmp_path / "c.yaml", ProjectConfig,
                         {"events.webhook.dry_run": True, "events.evidence.before_s": 2})
    assert config.events.webhook.dry_run and config.events.evidence.before_s == 2
    for bad in ({"events": {"evidense": {}}}, {"events": {"camera": "a/b"}},
                {"events": {"evidence": {"before_s": -1}}},
                {"events": {"webhook": {"min_severity": "loud"}}},
                {"events": {"webhook": {"url_env": "http://x"}}}):
        with pytest.raises(ValidationError):
            ProjectConfig.model_validate({"source": "a.mp4", "output_dir": "o", **bad})


# -- through the runner -------------------------------------------------------------------

class Blinker(EventSource):
    """Draws a square; emits a warning when it appears (frame 10) and info at the end."""

    def __init__(self, events: EventsConfig | None) -> None:
        self.config = ProjectConfig.model_validate(
            {"source": "x.mp4", "output_dir": "o",
             "events": None if events is None else events.model_dump()})

    def start(self, info: VideoInfo) -> None:
        self.indices: list[int] = []

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        self.indices.append(index)
        scene = frame.copy()
        if index >= 10:
            scene[10:30, 20:40] = 255
        if index == 10:
            self.events.emit(Event("square", index, "warning", track_id=1,
                                   box=(20, 10, 40, 30), message="square appeared"))
        return scene

    def summary(self) -> dict:
        self.events.emit(Event("video_end", self.indices[-1]))  # after the last frame
        return {"frames": len(self.indices)}

    def table(self) -> list[dict]:
        return [{"index": index} for index in self.indices]


@pytest.fixture
def clip(tmp_path: Path) -> Path:
    path = tmp_path / "clip.mp4"
    with VideoWriter(path, fps=FPS, crf=18) as writer:
        for index in range(60):
            writer.write(frame(index * 4))
    return path


def test_runner_owns_the_hub_and_lists_the_outputs(clip, tmp_path, capsys):
    pipeline = Blinker(EventsConfig(evidence=EvidenceConfig(before_s=1.0, after_s=1.0)))
    result = run_pipeline(pipeline, clip, tmp_path / "out")

    assert pipeline.events is NULL_HUB, "detached after the run"
    assert result.events_path == tmp_path / "out" / "clip_events.jsonl"
    assert result.extras["event log"] == result.events_path
    records = lines(result.events_path)
    assert [r["type"] for r in records] == ["square", "video_end"]
    square = records[0]
    assert square["project"] == "tests" and square["camera"] == "clip"
    assert square["evidence"]["clip_from_s"] == 0.0 and square["evidence"]["clip_to_s"] == 2.0
    assert records[1]["evidence"] is None
    assert (result.evidence_dir / f"{square['id']}.jpg").is_file()
    assert video_info(result.evidence_dir / f"{square['id']}.mp4").total_frames == 21
    stats = result.summary["event_log"]
    assert stats["events"] == 2 and stats["evidence"]["clips"] == 1
    saved = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert saved["event_log"]["file"] == "clip_events.jsonl" and "started_at" in saved
    assert "[events] clip_events.jsonl" in capsys.readouterr().out


def test_without_an_events_section_nothing_changes(clip, tmp_path):
    pipeline = Blinker(None)
    result = run_pipeline(pipeline, clip, tmp_path / "out")
    assert isinstance(pipeline.events, NullHub) and result.events_path is None
    assert not (tmp_path / "out" / "clip_events.jsonl").exists()
    assert "event_log" not in result.summary and result.summary["frames"] == 60
    assert result.summary["started_at"].endswith("Z")


def test_a_pipeline_that_cannot_emit_gets_no_events_log(clip, tmp_path, capsys):
    class Plain:
        def start(self, info):
            pass

        def process(self, frame, index):
            return frame

        def summary(self):
            return {}

        def table(self):
            return []

    result = run_pipeline(Plain(), clip, tmp_path / "out", events=EventsConfig())
    assert result.events_path is None and "does not emit events" in capsys.readouterr().out


# -- live: reconnecting -------------------------------------------------------------------

class Capture:
    """``count`` numbered frames, then the stream "drops"."""

    def __init__(self, first: int, count: int) -> None:
        self.next, self.last = first, first + count
        self.released = False

    def read(self):
        time.sleep(0.005)
        if self.next >= self.last:
            return False, None
        self.next += 1
        return True, frame(self.next - 1)

    def release(self) -> None:
        self.released = True


def test_a_dropped_stream_is_opened_again_and_the_outage_is_logged():
    captures = [Capture(0, 5), Capture(5, 5)]
    said: list[str] = []
    calls: list[int] = []

    def reopen():  # down, then back, then down for good
        calls.append(1)
        if len(calls) == 2:
            return captures[1]
        raise OSError("down")

    latest = core.video._LatestFrames(captures[0], stall_seconds=1.0, reconnect_seconds=1.5,
                                      reopen=reopen, label="rtsp://cam", log=said.append)
    values = [int(f[0, 0, 0]) for f in latest.frames(None)]
    assert values[-1] == 9 and values == sorted(values), "frames of both connections, in order"
    assert len(latest.outages) == 2, "the second connection dropped for good at the end"
    assert latest.outages[0]["reconnected"] and latest.outages[0]["attempts"] == 2
    assert not latest.outages[1]["reconnected"]
    assert all(capture.released for capture in captures)
    assert any("reconnected" in line for line in said)


def test_reconnecting_gives_up_after_reconnect_seconds():
    def reopen():
        raise OSError("still down")

    latest = core.video._LatestFrames(Capture(0, 3), stall_seconds=1.0, reconnect_seconds=0.5,
                                      reopen=reopen, log=lambda _: None)
    started = time.perf_counter()
    assert len(list(latest.frames(None))) == 3
    assert time.perf_counter() - started < 2 and latest.outages[0]["reconnected"] is False
