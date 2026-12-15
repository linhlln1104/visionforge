"""Events: one format for "something happened", with evidence and webhook delivery.

A pipeline reports what it decided - a fall, an abandoned bag, a missing hard hat, a blocked
camera - where it decides it::

    from core.events import Event, EventSource

    class MyPipeline(EventSource):          # gives the pipeline ``self.events``
        def process(self, frame, index):
            ...
            if fell:
                self.events.emit(Event("fall", index, "warning", track_id=7, box=xyxy,
                                       values={"descent_s": 0.6}, message="P7 fell"))

With an ``events:`` section in the project's config, :func:`core.runner.run_pipeline` opens
an :class:`EventHub` for the run and every event becomes:

* one JSON line in ``<stem>_events.jsonl`` next to the other outputs (:func:`Event` fields
  plus an id, the time, the project, the camera and the run; schema ``visionforge.event/1``);
* for events at or above ``evidence.min_severity``: a snapshot (the annotated frame, the
  object boxed) and a clip from ``before_s`` before to ``after_s`` after the event, in
  ``<stem>_evidence/`` (:class:`EvidenceRecorder`);
* for events at or above ``webhook.min_severity``: a POST of the same JSON to the URL in the
  environment variable ``VISIONFORGE_WEBHOOK_URL`` (:class:`WebhookSender`).

Nothing of this ever waits in the video loop: frames for the clips are JPEG-encoded on one
worker thread, clips and snapshots are written on another, the webhook posts from a third.
Without an ``events:`` section ``self.events`` is a :class:`NullHub` that ignores everything,
so a pipeline behaves exactly as before.

Delivery is at least once: a POST that timed out may have arrived, and is sent again.
Receivers drop repeats by the event's ``id``. To try it::

    python -m core.events receive --port 7891          # prints what arrives (127.0.0.1 only)
    VISIONFORGE_WEBHOOK_URL=http://127.0.0.1:7891/ python projects/fall-detection/run.py
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import inspect
import json
import math
import os
import queue
import re
import secrets
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.config import EventsConfig, EvidenceConfig, Severity, WebhookConfig
from core.video import VideoWriter, utc_now

SCHEMA = "visionforge.event/1"
SEVERITIES: tuple[str, ...] = ("info", "warning", "alarm")
SIGNATURE_HEADER = "X-Visionforge-Signature"
Log = Callable[[str], None]


def severity_rank(severity: str) -> int:
    """``info`` 0, ``warning`` 1, ``alarm`` 2."""
    return SEVERITIES.index(severity)


# --------------------------------------------------------------------------- the format


@dataclass
class Event:
    """What a pipeline reports; the hub adds the id, the times, the camera and the evidence.

    ``frame`` is the frame index the event is about (usually the ``index`` being processed;
    ``frame / fps`` is its video time). ``box`` is ``x0, y0, x1, y1`` in pixels of the input
    frame. ``values`` holds the numbers behind the decision (JSON types only, never a path).
    ``episode`` groups the events of one incident (start, alarm, end). ``evidence``: ``None``
    follows ``evidence.min_severity``, ``True`` / ``False`` force it on or off.

    ``image`` (optional) is the picture to snapshot instead of the frame being finished: an
    earlier annotated frame the pipeline kept, for an event decided after its object left
    the view or at a scene cut. It must be the size of the annotated frames; ``box`` is still
    in input-frame pixels. ``extras`` (optional) are further images saved next to the
    snapshot as ``<id>_<name>.jpg`` (a heat map, a crop), listed in ``evidence.extras``.
    Neither goes into the JSON line; both are copied when the event is emitted.
    """

    type: str
    frame: int
    severity: Severity = "info"
    track_id: int | None = None
    zone: str | None = None
    box: tuple[float, float, float, float] | None = None
    values: dict[str, Any] = field(default_factory=dict)
    episode: str | None = None
    message: str = ""
    evidence: bool | None = None
    image: np.ndarray | None = field(default=None, repr=False, compare=False)
    extras: dict[str, np.ndarray] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", str(self.type)):
            raise ValueError(f"event type {self.type!r}: lower case letters, digits and '_'")
        if self.severity not in SEVERITIES:
            raise ValueError(f"event severity {self.severity!r}: one of {SEVERITIES}")
        self.frame = int(self.frame)
        if self.frame < 0:
            raise ValueError("event frame must not be negative")
        if self.track_id is not None:
            self.track_id = int(self.track_id)
        if self.box is not None:
            box = tuple(float(v) for v in np.asarray(self.box, dtype=float).reshape(-1))
            if len(box) != 4 or not all(math.isfinite(v) for v in box):
                raise ValueError(f"event box must be 4 finite numbers x0, y0, x1, y1: {box}")
            self.box = box
        if self.image is not None:
            self.image = np.array(self.image, dtype=np.uint8, copy=True)
            if self.image.ndim != 3 or self.image.shape[2] != 3:
                raise ValueError("event image must be a BGR image (height, width, 3)")
        extras = {}
        for name, image in dict(self.extras).items():
            if not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", str(name)):
                raise ValueError(f"event extra {name!r}: lower case letters, digits and '_'")
            extras[name] = np.array(image, dtype=np.uint8, copy=True)
        self.extras = extras


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        raise TypeError("an event must not carry a file path (it may name the user and is "
                        "sent to the webhook); give a plain value instead")
    raise TypeError(f"not JSON serialisable in an event: {type(value).__name__}")


def to_json(record: dict) -> str:
    """One event record as one line of JSON (numpy numbers become plain numbers)."""
    return json.dumps(record, ensure_ascii=False, default=_json_default)


def safe_name(text: str, limit: int = 64) -> str:
    """``text`` reduced to letters, digits, ``-``, ``_`` and ``.`` (for camera names)."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(text)).strip("-.")
    return cleaned[:limit] or "camera"


def new_run_id(started: datetime) -> str:
    """``20261215T041300Z-3fa9c1``: the start time and 6 random hex digits."""
    return f"{started.astimezone(UTC):%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


# --------------------------------------------------------------------------- no events


class NullHub:
    """The hub of a run without events: every call does nothing."""

    enabled = False

    def emit(self, event: Event) -> None:
        return None

    def frame(self, index: int, annotated: np.ndarray) -> None:
        return None

    def close(self) -> dict:
        return {}


NULL_HUB = NullHub()


class EventSource:
    """Mixin for a pipeline that emits events: ``self.events.emit(Event(...))``.

    ``self.events`` is a :class:`NullHub` until :func:`core.runner.run_pipeline` attaches the
    run's :class:`EventHub` (only when the config has an ``events:`` section), so the
    pipeline runs unchanged in tests and without events.
    """

    events: EventHub | NullHub = NULL_HUB


# --------------------------------------------------------------------------- evidence


@dataclass
class _Clip:
    name: str
    start: int
    until: int
    frames: list[tuple[int, np.ndarray]]
    submitted: bool = False


def mark_snapshot(image: np.ndarray, box: tuple[float, float, float, float] | None,
                  label: str) -> np.ndarray:
    """Draw the event's box (thick red, black outline) and a caption on ``image`` in place."""
    height, width = image.shape[:2]
    if box is not None:
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        pad = max(4, round(min(width, height) / 150))
        corners = (max(0, x0 - pad), max(0, y0 - pad)), (min(width - 1, x1 + pad),
                                                          min(height - 1, y1 + pad))
        cv2.rectangle(image, *corners, (0, 0, 0), 7, cv2.LINE_AA)
        cv2.rectangle(image, *corners, (40, 40, 240), 3, cv2.LINE_AA)
    text = label.encode("ascii", "replace").decode("ascii")
    scale = max(0.45, min(width, height) / 900)
    thickness = max(1, round(scale * 2))
    (text_w, text_h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    top = height - text_h - base - 12
    cv2.rectangle(image, (0, top), (min(width, text_w + 16), height), (0, 0, 0), -1)
    cv2.putText(image, text, (8, height - base - 6), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), thickness, cv2.LINE_AA)
    return image


class EvidenceRecorder:
    """Snapshots and clips of the moments around events, written off the video loop.

    The loop hands every annotated frame to :meth:`push`; an encoder thread JPEG-encodes it
    into a ring that holds the last ``before_s`` seconds **of video time** (on a live source
    that skips frames a frame count would hold far more). A clip starts with the ring's
    frames and collects frames until ``after_s`` after its event, then a writer thread turns
    it into an H.264 ``.mp4``; events whose windows overlap share one clip, up to
    ``max_clip_s``. A stream gap longer than ``max_gap_s`` is shown for ``max_gap_s`` with a
    caption, not as a long frozen frame. Writing stops at ``max_disk_mb``.

    Nothing here blocks the loop: if the encoder falls behind, frames are left out of the
    ring and counted (``frames_dropped``).
    """

    def __init__(self, folder: Path, fps: float, config: EvidenceConfig, *,
                 log: Log = print) -> None:
        self.folder = folder
        self.fps = fps
        self.config = config
        self.log = log
        self.before = round(config.before_s * fps)
        self.after = round(config.after_s * fps)
        self.max_clip = max(1, round(config.max_clip_s * fps))
        self.max_gap = round(config.max_gap_s * fps)
        self.limit_bytes = int(config.max_disk_mb * 2**20)
        self.ring: deque[tuple[int, np.ndarray]] = deque(maxlen=self.before + 2)
        self._lock = threading.Lock()
        self._clips: list[_Clip] = []      # still collecting frames
        self._encode_q: queue.Queue = queue.Queue(maxsize=max(8, round(fps)))
        self._write_q: queue.Queue = queue.Queue()
        self._pending_jobs = 0
        self.snapshots = self.clips = self.extras = 0
        self.frames_dropped = self.snapshots_dropped = self.refused_for_disk = 0
        self.gaps_shortened = 0
        self.bytes_written = 0
        self.limit_hit = False
        self.encode_s = self.write_s = 0.0
        self.peak_ring_bytes = 0
        self._ring_bytes = 0
        folder.mkdir(parents=True, exist_ok=True)
        for old in [*folder.glob("*.jpg"), *folder.glob("*.mp4")]:  # the previous run's
            old.unlink()
        self._encoder = threading.Thread(target=self._encode_loop, daemon=True,
                                         name="events-encode")
        self._writer = threading.Thread(target=self._write_loop, daemon=True,
                                        name="events-write")
        self._encoder.start()
        self._writer.start()

    # -- called from the video loop -------------------------------------------------------

    def push(self, index: int, frame: np.ndarray) -> None:
        """Keep a copy of this annotated frame for the clips (dropped if the encoder lags)."""
        if self._encode_q.full():
            self.frames_dropped += 1
            return
        self._encode_q.put_nowait((index, frame.copy()))

    def flush(self) -> None:
        """Wait until every frame pushed so far is in the ring (for tests)."""
        self._encode_q.join()

    def has_room(self) -> bool:
        """False once this run's evidence reached ``max_disk_mb`` (counting what is queued)."""
        average = self.bytes_written / max(1, self.snapshots + self.clips) \
            if self.snapshots + self.clips else 2**20
        full = self.bytes_written + self._pending_jobs * average >= self.limit_bytes
        if full:
            self.refused_for_disk += 1
            if not self.limit_hit:
                self._limit_reached()
        return not full

    def _limit_reached(self) -> None:
        self.limit_hit = True
        self.log(f"[events] evidence stopped: {self.folder.name} reached "
                 f"events.evidence.max_disk_mb = {self.config.max_disk_mb:g} MB. Events are "
                 "still logged, without snapshots or clips; raise the limit or free the folder.")

    def snapshot(self, name: str, image: np.ndarray,
                 box: tuple[float, float, float, float] | None, label: str) -> bool:
        """Queue a snapshot; ``image`` is copied. False when it cannot be written."""
        with self._lock:
            if self._pending_jobs >= 64:
                self.snapshots_dropped += 1
                return False
            self._pending_jobs += 1
        self._write_q.put(("snapshot", name, image.copy(), box, label))
        return True

    def image(self, name: str, image: np.ndarray) -> bool:
        """Queue an extra evidence image, written as it is. False when it cannot be."""
        with self._lock:
            if self._pending_jobs >= 64:
                self.snapshots_dropped += 1
                return False
            self._pending_jobs += 1
        self._write_q.put(("image", name, image))
        return True

    def clip(self, name: str, index: int) -> str | None:
        """The clip that will cover ``index - before_s .. index + after_s``: a clip still
        collecting frames is extended when it overlaps, otherwise ``name`` is started.
        Returns the clip's file name (``None`` with ``clips: false``)."""
        if not self.config.clips:
            return None
        with self._lock:
            current = self._clips[-1] if self._clips else None
            if current is not None and not current.submitted \
                    and index - self.before <= current.until \
                    and index + self.after - current.start <= self.max_clip:
                current.until = max(current.until, index + self.after)
                return current.name
            start = max(0, index - self.before)
            clip = _Clip(name, start, index + self.after,
                         [item for item in self.ring if item[0] >= start])
            self._clips.append(clip)
            self._pending_jobs += 1
            return clip.name

    def close(self, timeout: float = 300.0) -> None:
        """Finish every clip with the frames there are and wait for the writer."""
        self._encode_q.put(None)
        self._encoder.join(timeout)
        with self._lock:
            for clip in self._clips:  # the video ended before their "after" time
                self._submit(clip)
            self._clips = []
        self._write_q.put(None)
        self._writer.join(timeout)
        if self._writer.is_alive():
            self.log(f"[events] evidence still being written after {timeout:g} s: "
                     "some clips may be incomplete")

    # -- worker threads ---------------------------------------------------------------------

    def _submit(self, clip: _Clip) -> None:
        if not clip.submitted:
            clip.submitted = True
            self._write_q.put(("clip", clip))

    def _encode_loop(self) -> None:
        params = [cv2.IMWRITE_JPEG_QUALITY, self.config.jpeg_quality]
        while (item := self._encode_q.get()) is not None:
            try:
                self._encode(*item, params)
            finally:
                self._encode_q.task_done()

    def _encode(self, index: int, frame: np.ndarray, params: list[int]) -> None:
        started = time.perf_counter()
        data = cv2.imencode(".jpg", frame, params)[1]
        self.encode_s += time.perf_counter() - started
        with self._lock:
            if len(self.ring) == self.ring.maxlen:
                self._ring_bytes -= self.ring[0][1].nbytes
            self.ring.append((index, data))
            self._ring_bytes += data.nbytes
            while self.ring and self.ring[0][0] < index - self.before:  # bounded by time
                self._ring_bytes -= self.ring.popleft()[1].nbytes
            still = []
            for clip in self._clips:
                if clip.start <= index:
                    clip.frames.append((index, data))
                if index >= clip.until:
                    self._submit(clip)
                else:
                    still.append(clip)
            self._clips = still
        self.peak_ring_bytes = max(self.peak_ring_bytes, self._ring_bytes)

    def _write_loop(self) -> None:
        while (job := self._write_q.get()) is not None:
            started = time.perf_counter()
            try:  # a promised file is always written: the limit is checked when promising
                if job[0] == "snapshot":
                    path = self._write_snapshot(*job[1:])
                elif job[0] == "image":
                    path = self._write_image(*job[1:])
                else:
                    path = self._write_clip(job[1])
                if path is not None and path.exists():
                    self.bytes_written += path.stat().st_size
            except Exception as error:  # noqa: BLE001 - evidence must never end the run
                self.log(f"[events] could not write evidence: {type(error).__name__}: {error}")
            finally:
                with self._lock:
                    self._pending_jobs -= 1
                self.write_s += time.perf_counter() - started

    def _write_snapshot(self, name: str, image: np.ndarray, box, label: str) -> Path:
        path = self.folder / name
        cv2.imwrite(str(path), mark_snapshot(image, box, label), [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.snapshots += 1
        return path

    def _write_image(self, name: str, image: np.ndarray) -> Path:
        path = self.folder / name
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.extras += 1
        return path

    def _write_clip(self, clip: _Clip) -> Path | None:
        frames = sorted(dict(clip.frames).items())  # one per index, in order
        if not frames:
            return None
        path = self.folder / clip.name
        with VideoWriter(path, fps=self.fps, crf=26) as writer:
            previous_index, previous = None, None
            for index, data in frames:
                image = cv2.imdecode(data, cv2.IMREAD_COLOR)
                gap = 1 if previous_index is None else index - previous_index
                if gap - 1 > self.max_gap:  # a stalled stream: say so, do not pad it all
                    self.gaps_shortened += 1
                    held = mark_snapshot(previous.copy(), None,
                                         f"no frames for {(gap - 1) / self.fps:.1f} s")
                    for _ in range(self.max_gap):
                        writer.write(held)
                    gap = 1
                for _ in range(gap):  # skipped frames repeat, so the clip plays at real speed
                    writer.write(image)
                previous_index, previous = index, image
        self.clips += 1
        return path

    def stats(self) -> dict:
        return {
            "folder": self.folder.name,
            "snapshots": self.snapshots,
            "clips": self.clips,
            "extras": self.extras,
            "mb": round(self.bytes_written / 2**20, 2),
            "limit_hit": self.limit_hit,
            "frames_dropped": self.frames_dropped,
            "snapshots_dropped": self.snapshots_dropped,
            "events_refused_for_disk": self.refused_for_disk,
            "gaps_shortened": self.gaps_shortened,
            "ring_peak_mb": round(self.peak_ring_bytes / 2**20, 2),
            "encode_s_on_worker": round(self.encode_s, 2),
            "write_s_on_worker": round(self.write_s, 2),
        }


# --------------------------------------------------------------------------- delivery


def redact_url(url: str) -> str:
    """``https://user:pw@host:8443/hook?token=x`` -> ``https://host:8443/...``: logs never
    show a path, a query or credentials (webhook URLs often carry a token)."""
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or "?"
    if parts.port:
        host += f":{parts.port}"
    return f"{parts.scheme}://{host}/..."


def sign(body: bytes, secret: str) -> str:
    """Value of the ``X-Visionforge-Signature`` header: ``sha256=<hex HMAC of the body>``."""
    return "sha256=" + hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()


def verify_signature(body: bytes, header: str | None, secret: str) -> bool:
    """What a receiver checks: the header matches the body for this secret."""
    return header is not None and hmac.compare_digest(sign(body, secret), header)


Opener = Callable[[urllib.request.Request, float], int]
"""Sends one request with a timeout and returns the HTTP status (raises on failure)."""


def _urlopen(request: urllib.request.Request, timeout: float) -> int:
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        response.read()
        return response.status


class WebhookSender:
    """POSTs event records as JSON on a background thread; :meth:`send` never blocks.

    Connection errors, timeouts, HTTP 5xx and 429 are retried ``retries`` times, waiting
    ``backoff_s``, then twice as long each time (at most 30 s); any other 4xx is final. When
    ``max_queue`` records are waiting, new ones are dropped and counted (they are still in
    the events log). :meth:`close` waits at most ``close_wait_s`` for what is still queued.
    With ``dry_run`` nothing is sent: each record is printed instead.
    """

    def __init__(self, url: str | None, config: WebhookConfig, *, secret: str | None = None,
                 log: Log = print, opener: Opener | None = None) -> None:
        if url is None and not config.dry_run:
            raise ValueError("a webhook needs a URL or dry_run")
        self.url, self.config, self.secret, self.log = url, config, secret, log
        self.opener = opener or _urlopen
        self.mode = "dry_run" if config.dry_run else "on"
        self._q: queue.Queue = queue.Queue()
        self._abort = threading.Event()
        self._pending = 0
        self._lock = threading.Lock()
        self.sent = self.failed = self.dropped = self.attempts = self.undelivered = 0
        self.latency_max_s = 0.0
        self._thread = threading.Thread(target=self._loop, name="events-webhook", daemon=True)
        self._thread.start()

    def send(self, record: dict) -> bool:
        """Queue one record; False (and counted) when the queue is full."""
        with self._lock:
            if self._pending >= self.config.max_queue:
                self.dropped += 1
                return False
            self._pending += 1
        self._q.put((time.perf_counter(), record))
        return True

    def close(self, wait_s: float | None = None) -> None:
        wait_s = self.config.close_wait_s if wait_s is None else wait_s
        self._q.put(None)
        self._thread.join(wait_s)
        if self._thread.is_alive():
            self._abort.set()  # stop retrying; a request in flight ends on its own timeout
            self._thread.join(0.2)
        with self._lock:
            self.undelivered = self._pending
        if self.undelivered:
            self.log(f"[events] webhook: {self.undelivered} event(s) not delivered within "
                     f"close_wait_s = {wait_s:g} s (they are in the events log)")

    def _done(self, outcome: str) -> None:
        with self._lock:
            self._pending -= 1
            setattr(self, outcome, getattr(self, outcome) + 1)

    def _loop(self) -> None:
        while (item := self._q.get()) is not None:
            if self._abort.is_set():
                continue  # close gave up: left as undelivered
            queued, record = item
            body = to_json(record).encode("utf-8")
            if self.mode == "dry_run":
                self.log(f"[events] webhook dry run: would POST {len(body)} bytes: "
                         f"{record.get('type')} {record.get('severity')} {record.get('id')}")
                self._done("sent")
                continue
            self._post(queued, record, body)

    def _post(self, queued: float, record: dict, body: bytes) -> None:
        headers = {"Content-Type": "application/json", "User-Agent": "visionforge-events/1",
                   "X-Visionforge-Event-Id": str(record.get("id"))}
        if self.secret:
            headers[SIGNATURE_HEADER] = sign(body, self.secret)
        reason = ""
        for attempt in range(self.config.retries + 1):
            self.attempts += 1
            try:
                request = urllib.request.Request(self.url, data=body, headers=headers,
                                                 method="POST")
                self.opener(request, self.config.timeout_s)
                self.latency_max_s = max(self.latency_max_s, time.perf_counter() - queued)
                self._done("sent")
                return
            except urllib.error.HTTPError as error:
                final = 400 <= error.code < 500 and error.code != 429
                reason = f"HTTP {error.code}"
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
                final = isinstance(error, ValueError)  # a malformed URL will not get better
                reason = type(error).__name__
            if final or attempt == self.config.retries or self._abort.is_set():
                break
            if self._abort.wait(min(30.0, self.config.backoff_s * 2 ** attempt)):
                break
        self._done("failed")
        self.log(f"[events] webhook: gave up on {record.get('id')} to {redact_url(self.url)} "
                 f"after {attempt + 1} attempt(s): {reason}")

    def stats(self) -> dict:
        return {"mode": self.mode, "sent": self.sent, "failed": self.failed,
                "dropped": self.dropped, "undelivered": self.undelivered,
                "attempts": self.attempts,
                "latency_max_s": round(self.latency_max_s, 3)}


# --------------------------------------------------------------------------- the hub


class EventHub:
    """The events of one run: the log, the evidence and the webhook.

    The runner calls :meth:`frame` after every ``process`` and :meth:`close` at the end; a
    pipeline only calls :meth:`emit`. An event emitted while processing frame ``index`` is
    completed when that frame's annotated image arrives: its snapshot is that image.
    """

    enabled = True

    def __init__(self, config: EventsConfig, output_dir: str | Path, stem: str, *,
                 fps: float, frame_size: tuple[int, int], project: str, camera: str,
                 live: bool = False, started: datetime | None = None, log: Log = print,
                 opener: Opener | None = None, environ: dict[str, str] | None = None) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        environ = os.environ if environ is None else environ
        self.config = config
        self.fps = float(fps)
        self.frame_size = frame_size
        self.project, self.camera, self.live = project, safe_name(camera), live
        self.started = started or datetime.now(UTC)
        self.run_id = new_run_id(self.started)
        self.log = log
        self.path = output_dir / f"{stem}_events.jsonl"
        self._file = self.path.open("w", encoding="utf-8", newline="\n")
        self._count = 0
        self._pending: list[tuple[Event, dict]] = []
        self._by_type: Counter[str] = Counter()
        self._by_severity: Counter[str] = Counter()
        self._evidence_min = severity_rank(config.evidence.min_severity)
        self._webhook_min = severity_rank(config.webhook.min_severity)
        self.loop_s = 0.0
        self.frames = 0
        self.closed = False

        evidence = config.evidence
        self.recorder = EvidenceRecorder(output_dir / f"{stem}_evidence", self.fps, evidence,
                                         log=log) if evidence.enabled else None
        webhook = config.webhook
        url = environ.get(webhook.url_env) or None
        secret = environ.get(webhook.secret_env) or None if webhook.secret_env else None
        self.sender = WebhookSender(url, webhook, secret=secret, log=log, opener=opener) \
            if url or webhook.dry_run else None
        if self.sender is None:
            hook = f"webhook off ({webhook.url_env} not set)"
        elif self.sender.mode == "dry_run":
            hook = "webhook dry run"
        else:
            hook = (f"webhook to {redact_url(url)} for {webhook.min_severity} and above"
                    + (", signed" if secret else ""))
        proof = (f"evidence for {evidence.min_severity} and above "
                 f"({evidence.before_s:g} s before, {evidence.after_s:g} s after)"
                 if evidence.enabled else "no evidence")
        log(f"[events] {self.path.name}, {proof}, {hook}")

    # -- the pipeline's side ----------------------------------------------------------------

    def emit(self, event: Event) -> str:
        """Record ``event``; returns its id. It is written once its frame is finished."""
        started = time.perf_counter()
        if not isinstance(event, Event):
            raise TypeError(f"emit takes a core.events.Event, got {type(event).__name__}")
        self._count += 1
        record = {
            "schema": SCHEMA,
            "id": f"{self.run_id}-{self._count:05d}",
            "time": None,
            "type": event.type,
            "severity": event.severity,
            "message": event.message,
            "project": self.project,
            "camera": self.camera,
            "run": self.run_id,
            "frame": event.frame,
            "video_s": round(event.frame / self.fps, 3),
            "track_id": event.track_id,
            "zone": event.zone,
            "box": None if event.box is None else [round(v, 1) for v in event.box],
            "episode": event.episode,
            "values": event.values,
            "evidence": None,
        }
        to_json(record)  # fail here, in the pipeline, on a value that is not JSON
        if self.closed:
            raise RuntimeError("this run's events are closed: emit while the run is going")
        self._pending.append((event, record))
        self.loop_s += time.perf_counter() - started
        return record["id"]

    # -- the runner's side ------------------------------------------------------------------

    def frame(self, index: int, annotated: np.ndarray) -> None:
        """The annotated frame ``index`` is done: complete its events, keep it for clips."""
        started = time.perf_counter()
        self.frames += 1
        pending, self._pending = self._pending, []
        for event, record in pending:
            self._complete(event, record, index, annotated)
        if self.recorder is not None:
            self.recorder.push(index, annotated)
        self.loop_s += time.perf_counter() - started

    def _time(self, record: dict) -> str:
        if self.live:  # the wall clock, now
            return utc_now()
        return _iso(self.started + timedelta(seconds=record["video_s"]))

    def _complete(self, event: Event, record: dict, index: int,
                  annotated: np.ndarray | None) -> None:
        wanted = event.evidence if event.evidence is not None \
            else severity_rank(event.severity) >= self._evidence_min
        recorder = self.recorder
        picture = event.image if event.image is not None else annotated
        if wanted and recorder is not None and picture is not None and recorder.has_room():
            name = record["id"]
            label = f"{event.type} ({event.severity})  t = {record['video_s']:.1f} s" \
                + (f"  {event.message}" if event.message else "")
            box = None
            if event.box is not None:
                sx = picture.shape[1] / self.frame_size[0]
                sy = picture.shape[0] / self.frame_size[1]
                x0, y0, x1, y1 = event.box
                box = (x0 * sx, y0 * sy, x1 * sx, y1 * sy)
            folder = recorder.folder.name
            evidence: dict[str, Any] = {}
            if recorder.snapshot(f"{name}.jpg", picture, box, label):
                evidence["snapshot"] = f"{folder}/{name}.jpg"
            extras = {key: f"{folder}/{name}_{key}.jpg" for key, image in event.extras.items()
                      if recorder.image(f"{name}_{key}.jpg", image)}
            if extras:
                evidence["extras"] = extras
            clip = recorder.clip(f"{name}.mp4", index) if index >= 0 else None
            if clip is not None:
                evidence["clip"] = f"{folder}/{clip}"
                evidence["clip_from_s"] = round(max(0, index - recorder.before) / self.fps, 2)
                evidence["clip_to_s"] = round((index + recorder.after) / self.fps, 2)
            record["evidence"] = evidence or None
        self._write(record)

    def _write(self, record: dict) -> None:
        record["time"] = self._time(record)
        self._file.write(to_json(record) + "\n")
        self._file.flush()
        self._by_type[record["type"]] += 1
        self._by_severity[record["severity"]] += 1
        if self.sender is not None and severity_rank(record["severity"]) >= self._webhook_min:
            self.sender.send(record)

    def close(self) -> dict:
        """Write what is pending, finish the evidence, wait (briefly) for the webhook.
        Returns the run's event statistics (also put in the summary JSON)."""
        if self.closed:
            return self._stats
        started = time.perf_counter()
        pending, self._pending = self._pending, []
        for event, record in pending:  # emitted after the last frame: no evidence
            self._complete(event, record, -1, None)
        self.closed = True
        if self.recorder is not None:
            self.recorder.close()
        if self.sender is not None:
            self.sender.close()
        self._file.close()
        self._stats = {
            "file": self.path.name,
            "run": self.run_id,
            "camera": self.camera,
            "events": sum(self._by_type.values()),
            "by_type": dict(sorted(self._by_type.items())),
            "by_severity": {s: self._by_severity[s] for s in SEVERITIES
                            if self._by_severity[s]},
            "loop_ms_per_frame": round(self.loop_s * 1000 / max(1, self.frames), 3),
            "close_s": round(time.perf_counter() - started, 2),
            "evidence": None if self.recorder is None else self.recorder.stats(),
            "webhook": None if self.sender is None else self.sender.stats(),
        }
        return self._stats


def project_of(pipeline: object) -> str:
    """The folder a pipeline's class is defined in (``fall-detection``); only the name."""
    try:
        return Path(inspect.getfile(type(pipeline))).resolve().parent.name
    except (TypeError, OSError):
        return "visionforge"


def open_hub(config: EventsConfig | None, pipeline: object, output_dir: Path, stem: str, *,
             fps: float, frame_size: tuple[int, int], camera: str, live: bool,
             started: datetime, log: Log = print) -> EventHub | NullHub:
    """The run's hub: an :class:`EventHub` when ``config`` is on and the pipeline can emit
    (it has ``events``, e.g. from :class:`EventSource`), else :data:`NULL_HUB`."""
    if config is None or not config.enabled:
        return NULL_HUB
    if not isinstance(getattr(pipeline, "events", None), EventHub | NullHub):
        log(f"[events] events: is on, but {type(pipeline).__name__} does not emit events "
            "(it is not a core.events.EventSource): no events log")
        return NULL_HUB
    return EventHub(config, output_dir, stem, fps=fps, frame_size=frame_size,
                    project=project_of(pipeline), camera=config.camera or camera, live=live,
                    started=started, log=log)


# --------------------------------------------------------------------------- test receiver


def make_receiver(port: int = 7891, *, out: Path | None = None, secret: str | None = None,
                  fail_first: int = 0, log: Log = print) -> ThreadingHTTPServer:
    """A webhook receiver on 127.0.0.1 only, for trying the webhook out.

    It answers 204, prints one line per event (``repeat`` when the id was seen before - the
    sender delivers at least once), appends each body to ``out`` if given, checks the
    signature when ``secret`` is given (401 if wrong) and answers 503 to the first
    ``fail_first`` requests (to see the retries). ``server.received`` lists the events.
    """
    state = {"requests": 0}
    seen: set[str] = set()
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - the http.server API
            body = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
            with lock:
                state["requests"] += 1
                number = state["requests"]
            if number <= fail_first:
                self._answer(503)
                return
            if secret is not None and not verify_signature(
                    body, self.headers.get(SIGNATURE_HEADER), secret):
                log(f"[receive] request {number}: bad or missing signature - refused")
                self._answer(401)
                return
            try:
                record = json.loads(body)
            except ValueError:
                self._answer(400)
                return
            with lock:
                repeat = record.get("id") in seen
                seen.add(record.get("id"))
                server.received.append(record)
                if out is not None:
                    with out.open("a", encoding="utf-8", newline="\n") as handle:
                        handle.write(json.dumps({"received": utc_now(), "repeat": repeat,
                                                 "event": record}) + "\n")
            log(f"[receive] {record.get('time')} {record.get('camera')} {record.get('type')} "
                f"({record.get('severity')}) {record.get('message', '')}"
                + ("  [repeat]" if repeat else ""))
            self._answer(204)

        def _answer(self, status: int) -> None:
            self.send_response(status)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.received = []  # type: ignore[attr-defined]
    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m core.events",
                                     description="Tools for core.events.")
    commands = parser.add_subparsers(dest="command", required=True)
    receive = commands.add_parser("receive", help="a test webhook receiver on 127.0.0.1")
    receive.add_argument("--port", type=int, default=7891)
    receive.add_argument("--out", type=Path, help="append each event to this JSON-lines file")
    receive.add_argument("--secret-env", default="VISIONFORGE_WEBHOOK_SECRET",
                         help="check signatures with the secret in this variable, if set")
    receive.add_argument("--fail-first", type=int, default=0, metavar="N",
                         help="answer 503 to the first N requests (to see the retries)")
    args = parser.parse_args(argv)
    secret = os.environ.get(args.secret_env) or None
    server = make_receiver(args.port, out=args.out, secret=secret, fail_first=args.fail_first)
    print(f"[receive] listening on http://127.0.0.1:{args.port}/ "
          f"({'checking signatures' if secret else 'signatures not checked'}); Ctrl+C stops",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print(f"[receive] {len(server.received)} event(s) received", file=sys.stderr)


if __name__ == "__main__":
    main()
