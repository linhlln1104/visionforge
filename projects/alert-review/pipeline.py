"""Alert review: run an existing alerting demo -> hold back each of its alerts -> show a
vision-language model the moment, two seconds later for a fall, or the person alone when others
stand in the way -> pass the alert on, or set it aside for a person to look at later.

The questions and the decision are in ``logic.py``, the model in ``vlm.py``. The detectors are
``projects/fall-detection`` and ``projects/ppe-compliance``, unchanged.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import monotonic
from typing import Any, Literal

import cv2
import numpy as np
from logic import (
    ALONE,
    FALL,
    KEPT,
    KIND_TEXT,
    LATER,
    NOW,
    ORDERS,
    SET_ASIDE,
    Answer,
    Case,
    Limits,
    neighbours,
    options,
    question,
    read_answer,
)
from pydantic import Field
from second_look_page import Look, SecondLookPage, SecondLookRecorder, small_jpeg
from vlm import Looker, QwenLooker

from core.annotate import FONT, WHITE, PanelAnchor, draw_panel
from core.config import ProjectConfig, StrictModel, load_config
from core.events import Event, EventSource, NullHub
from core.models import Segmenter, build_segmenter
from core.projects import PROJECTS_DIR, load_project_module
from core.review import save_image
from core.runner import FramePipeline
from core.video import VideoInfo

MARK = (255, 255, 0)            # cyan in BGR: a neutral pointer, not an alarm colour
RED, GREY, AMBER = (60, 60, 235), (150, 150, 150), (0, 200, 255)
LONG_SIDE = 1280                # pictures are scaled to this before the model sees them
COLUMNS = ("alert", "time_s", "check", "track", "decision", "seen", "reviewed", "decided_s",
           "event_type", "answers")

# check -> (project, its pipeline class, its config class)
DETECTORS = {"falls": ("fall-detection", "FallDetectionPipeline", "FallDetectionConfig"),
             "ppe": ("ppe-compliance", "PPECompliancePipeline", "PPEConfig")}
FALL_EVENTS = ("fall", "found_down", "down_too_long")
PPE_EVENT = "ppe_violation"
SET_ASIDE_EVENT = "alert_set_aside"


# --------------------------------------------------------------------------- config


class ReviewConfig(StrictModel):
    enabled: bool = True
    """False passes every alert on unchanged (to compare)."""
    device: str = "auto"
    later_s: float = Field(2.0, gt=0, le=10)
    """A fall that does not look like one yet is looked at again this long after the alert."""
    neighbour_share: float = Field(0.02, ge=0, le=1)
    """With more of the box than this covered by other people, the marked person is also shown
    alone, the others painted grey."""
    min_own_iou: float = Field(0.5, ge=0, le=1)
    """Others in the box and nobody fitting it better than this: the alert is kept unseen."""
    min_certainty: float = Field(0.9, ge=0, le=1)
    """An answer counts against an alert only from this probability on."""
    min_letter_mass: float = Field(0.5, ge=0, le=1)
    max_waiting: int = Field(8, ge=1)
    """Alerts under review at a time; one more is passed on without a review."""
    timeout_s: float = Field(30.0, gt=0)
    """Live sources: an alert still undecided this long after it was raised is passed on."""

    def limits(self) -> Limits:
        return Limits(self.min_certainty, self.min_letter_mass)


class AlertReviewConfig(ProjectConfig):
    """``config.yaml`` schema. ``model`` finds the people for the "alone" picture; the
    detector's own models come from its project's config."""

    check: Literal["falls", "ppe"] = "falls"
    detector: dict[str, Any] = Field(default_factory=dict)
    """Overrides of the detector's own config, by dotted key."""
    review: ReviewConfig = Field(default_factory=ReviewConfig)
    panel: PanelAnchor = "top-right"
    show_s: float = Field(2.5, ge=0)
    """How long the card with a verdict stays on the video."""
    page: SecondLookPage | None = None
    """Also write ``<stem>_second_look.html``, where a person goes through both lists
    (``second_look_page.py``)."""


def build_detector(config: AlertReviewConfig) -> FramePipeline:
    """The source demo with its own config, our overrides and our device."""
    project, pipeline_name, config_name = DETECTORS[config.check]
    module = load_project_module(project)
    overrides = {"model.device": config.model.device, **config.detector}
    if config.check == "ppe":
        overrides.setdefault("ppe_model.device", config.model.device)
        overrides.setdefault("panel", "top-left")  # the cards are drawn at the bottom right
    settings = load_config(PROJECTS_DIR / project / "config.yaml",
                           getattr(module, config_name), overrides)
    return getattr(module, pipeline_name)(settings)


# --------------------------------------------------------------------------- pictures


def mark(image: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    """``image`` scaled to the common size with a thin box just outside ``box``."""
    scale = LONG_SIDE / max(image.shape[:2])
    out = cv2.resize(image, None, fx=scale, fy=scale,
                     interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    x0, y0, x1, y1 = (int(round(v * scale)) for v in box)
    cv2.rectangle(out, (x0 - 4, y0 - 4), (x1 + 4, y1 + 4), MARK, 2, cv2.LINE_AA)
    return out


def paint_out(image: np.ndarray, others: np.ndarray) -> np.ndarray:
    """The other people as flat grey shapes."""
    out = image.copy()
    out[cv2.dilate(others.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 128
    return out


# --------------------------------------------------------------------------- the second look


class TwoPeople(Exception):
    """Nobody can say whom the alert is about."""


class Reviewer:
    """Asks the model about one alert. Runs on one worker thread, never in the video loop."""

    def __init__(self, looker: Looker, people: Segmenter, config: ReviewConfig) -> None:
        self.looker, self.people, self.config = looker, people, config
        self.limits = config.limits()
        self.questions = 0
        self.seconds = 0.0

    def look(self, kind: str, view: str, image: np.ndarray, box,
             shown: dict[str, bytes] | None = None) -> list[Answer]:
        """Both orders of the options, stopping at the first answer that keeps the alert.
        ``shown`` receives the picture for the page."""
        started = monotonic()
        marked, answers = mark(image, box), []
        if shown is not None:
            shown[view] = small_jpeg(marked)
        for order in ORDERS:
            probabilities, mass = self.looker.choose(marked, question(kind, order),
                                                     len(options(kind, order)))
            answers.append(read_answer(kind, view, order, probabilities, mass))
            self.questions += 1
            if not answers[-1].clears(self.limits):
                break
        self.seconds += monotonic() - started
        return answers

    def first(self, kind: str, image: np.ndarray, box,
              shown: dict[str, bytes] | None = None) -> list[Answer]:
        """The moment of the alert; for PPE also the person alone when others are in the box."""
        answers = self.look(kind, NOW, image, box, shown)
        if kind == FALL or not answers[-1].clears(self.limits):
            return answers
        found = self.people.predict(image)
        around = neighbours(box, found.xyxy, found.mask)
        if around.others is None or around.share <= self.config.neighbour_share:
            return answers
        if around.own_iou < self.config.min_own_iou:
            raise TwoPeople
        return answers + self.look(kind, ALONE, paint_out(image, around.others), box, shown)


# --------------------------------------------------------------------------- pipeline


class Inbox(NullHub):
    """Stands in for the detector's event hub and holds what it reports."""

    enabled = True

    def __init__(self) -> None:
        self.waiting: list[Event] = []

    def emit(self, event: Event) -> None:
        self.waiting.append(event)

    def take(self) -> list[Event]:
        taken, self.waiting = self.waiting, []
        return taken


@dataclass
class Pending:
    """A :class:`logic.Case` with its event, its pictures and the answer being worked out."""

    case: Case
    event: Event
    raised: float
    image: np.ndarray | None
    later: np.ndarray | None = None
    job: Future | None = None
    final: bool = False
    tiles: list[np.ndarray] = field(default_factory=list)
    shown: dict[str, bytes] | None = None
    """View -> the picture the model got, when the page is written."""
    later_index: int | None = None
    event_id: str | None = None

    def see_later(self, frame: np.ndarray, index: int) -> None:
        self.later, self.later_index = frame, index
        self.tiles.append(tile(frame, self.case.box))


class AlertReviewPipeline(EventSource):
    """Implements ``core.runner.FramePipeline`` around another pipeline."""

    def __init__(self, config: AlertReviewConfig, detector: FramePipeline | None = None,
                 looker: Looker | None = None, people: Segmenter | None = None) -> None:
        self.config = config
        self.detector = detector or build_detector(config)
        self.reviewer: Reviewer | None = None
        if config.review.enabled:
            self.reviewer = Reviewer(looker or QwenLooker(config.review.device),
                                     people or build_segmenter(config.model), config.review)

    def start(self, info: VideoInfo) -> None:
        self.info, self.fps = info, info.fps
        self.inbox = Inbox()
        self.detector.events = self.inbox
        self.detector.start(info)
        self.pending: list[Pending] = []
        self.done: list[Pending] = []
        self.passed: Counter[str] = Counter()   # events that are not alerts, passed on
        self.kept_episodes: set[tuple[str, str]] = set()
        self.last_index, self.last_frame = -1, None
        self.closed = False
        page = self.config.page
        self.page = None if page is None else SecondLookRecorder(page, info)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="second-look")
        if self.reviewer is not None:
            self.reviewer.questions, self.reviewer.seconds = 0, 0.0

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        scene = self.detector.process(frame, index)
        self.last_index, self.last_frame = index, frame
        if self.page is not None:
            self.page.add(frame, index)
        for event in self.inbox.take():
            self._receive(event, frame, scene, index)
        for item in list(self.pending):
            case = item.case
            if item.later is None and case.due is not None and index >= case.due:
                item.see_later(frame.copy(), index)
            self._advance(item, index, wait=not self.info.realtime)
        return self._draw(scene.copy(), index)

    # ------------------------------------------------------------------ alerts

    def _receive(self, event: Event, frame: np.ndarray, scene: np.ndarray, index: int) -> None:
        """Turn an event of the detector into the claims to check; pass the rest straight on."""
        if event.type in FALL_EVENTS:
            claims = [(FALL, event)]
        elif event.type == PPE_EVENT:  # one claim per missing item: each can be right or wrong
            claims = [(kind, replace(event, values={**event.values, "missing": [kind]},
                                     message=f"person {event.track_id}: {KIND_TEXT[kind]}"))
                      for kind in event.values["missing"]]
        else:
            self.passed[event.type] += 1
            self.events.emit(event)
            return
        picture = scene.copy()  # one annotated copy, shared by the claims of this event
        for kind, claim in claims:
            claim = replace(claim, image=claim.image if claim.image is not None else picture)
            box = claim.box
            case = Case(len(self.pending) + len(self.done) + 1, kind, index, box or (0, 0, 0, 0),
                        due=index + round(self.config.review.later_s * self.fps)
                        if kind == FALL else None)
            item = Pending(case, claim, monotonic(), frame.copy(),
                           tiles=[] if box is None else [tile(frame, box)],
                           shown=None if self.page is None else {})
            self.pending.append(item)
            if self.reviewer is None:
                case.give_up("review is off")
            elif box is None:
                case.give_up("no box")
            elif (kind, claim.episode) in self.kept_episodes:
                case.give_up("same incident, already kept")
            elif len(self.pending) > self.config.review.max_waiting:
                case.give_up("too many alerts at once")
            else:
                item.job = self.worker.submit(self.reviewer.first, kind, item.image, box,
                                              item.shown)
                item.final = kind != FALL

    def _advance(self, item: Pending, index: int, *, wait: bool) -> None:
        """Move one alert on as far as it goes now. A file waits for each answer, so its
        result does not depend on speed; a live source never waits."""
        case = item.case
        while case.verdict is None:
            if item.job is None:  # the first look cleared it: the later one decides
                if item.later is None:
                    break
                item.job = self.worker.submit(self.reviewer.look, case.kind, LATER, item.later,
                                              case.box, item.shown)
                item.final = True
            if not wait and not item.job.done():
                if monotonic() - item.raised > self.config.review.timeout_s:
                    case.give_up("no answer in time")
                break
            self._collect(item)
        if case.verdict is not None:
            self._report(item, index)

    def _collect(self, item: Pending) -> None:
        job, item.job = item.job, None
        try:
            item.case.add(job.result(), final=item.final,
                          limits=self.config.review.limits())
        except TwoPeople:
            item.case.give_up("two people in the box")
        except Exception as error:  # noqa: BLE001 - an alert must survive any model failure
            print(f"[review] alert {item.case.number} kept, the second look failed: "
                  f"{type(error).__name__}: {error}")
            item.case.give_up("the second look failed")

    def _report(self, item: Pending, index: int) -> None:
        """Send the alert on: unchanged but for the verdict, or as ``alert_set_aside``."""
        case, event = item.case, item.event
        verdict = case.verdict
        case.decided_frame = index
        review = {"decision": verdict.decision, "seen": verdict.reason,
                  "reviewed": verdict.reviewed, "check": case.kind,
                  "decided_s": round(index / self.fps, 2),
                  "answers": [{"view": a.view, "order": a.order, "saw": a.option.short,
                               "p": round(a.probability, 3),
                               "p_clears": round(a.cleared, 3)} for a in case.answers]}
        values = {**event.values, "review": review}
        if verdict.kept:
            self.kept_episodes.add((case.kind, event.episode))
            sent = replace(event, values=values)
        else:
            values.update(original_type=event.type, original_severity=event.severity)
            sent = replace(event, type=SET_ASIDE_EVENT, severity="info", evidence=True,
                           values=values,
                           message=f"{event.message} - looks like: {verdict.reason}")
        item.event_id = self.events.emit(sent)
        if item.shown is not None and NOW not in item.shown and event.box is not None:
            item.shown[NOW] = small_jpeg(mark(item.image, case.box))  # nobody asked the model
        item.image = item.later = item.job = None
        item.event = replace(event, image=None)
        self.pending.remove(item)
        self.done.append(item)

    def _close(self) -> None:
        """The video is over: the last frame stands in for the later look of open alerts."""
        if self.closed:
            return
        self.closed = True
        for item in list(self.pending):
            if item.later is None and item.case.due is not None:
                item.see_later(self.last_frame, self.last_index)
            self._advance(item, self.last_index, wait=True)
        self.worker.shutdown(wait=True)

    # ------------------------------------------------------------------ drawing

    def _draw(self, scene: np.ndarray, index: int) -> np.ndarray:
        if self.reviewer is None:
            return scene
        recent = [i for i in self.done
                  if index - i.case.decided_frame <= self.config.show_s * self.fps]
        draw_cards(scene, sorted([*recent, *self.pending], key=lambda i: i.case.number)[-3:])
        kept = sum(i.case.verdict.kept for i in self.done)
        rows = [["alerts", len(self.done) + len(self.pending)], ["kept", kept],
                ["set aside", len(self.done) - kept], ["looking", len(self.pending)]]
        return draw_panel(scene, rows, title="Second look", anchor=self.config.panel)

    # ------------------------------------------------------------------ results

    def table(self) -> list[dict]:
        """One row per alert, in the order they were raised."""
        self._close()
        rows = []
        for item in sorted(self.done, key=lambda i: i.case.number):
            case = item.case
            rows.append(dict(zip(COLUMNS, (
                case.number, round(case.frame / self.fps, 2), case.kind, item.event.track_id,
                case.verdict.decision, case.verdict.reason, case.verdict.reviewed,
                round(case.decided_frame / self.fps, 2), item.event.type,
                " | ".join(f"{a.view}: {a.option.short} {a.probability:.2f}"
                           for a in case.answers)), strict=True)))
        return rows

    def summary(self) -> dict:
        rows = self.table()
        reviewer = self.reviewer
        return {
            "check": self.config.check,
            "alerts": len(rows),
            "kept": sum(r["decision"] == KEPT for r in rows),
            "set_aside": sum(r["decision"] == SET_ASIDE for r in rows),
            "kept_without_review": sum(not r["reviewed"] for r in rows),
            "by_check": {kind: dict(Counter(r["decision"] for r in rows if r["check"] == kind))
                         for kind in dict.fromkeys(r["check"] for r in rows)},
            "review": {**self.config.review.model_dump(),
                       "device": getattr(getattr(reviewer, "looker", None), "device", None),
                       "questions": reviewer.questions if reviewer else 0,
                       "seconds": round(reviewer.seconds, 2) if reviewer else 0.0},
            "other_events": dict(self.passed),
            "detector": {"project": DETECTORS[self.config.check][0],
                         "overrides": self.config.detector, **self.detector.summary()},
            "note": ("Set aside is not deleted: every such alert is in the event log with its "
                     "snapshot. The model sees pictures only, and it does make mistakes."),
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """The two lists as a picture, and as a table even when there was no alert."""
        self._close()
        table = output_dir / f"{stem}_summary.csv"
        if not self.done:
            table.write_text(",".join(COLUMNS) + "\n", encoding="utf-8")
        files = {"lists": save_image(output_dir / f"{stem}_review.png",
                                     review_sheet(self.done, self.fps))}
        if self.page is not None:
            files |= self.page.finish(output_dir, stem, self.looks(), self.config.check,
                                      self.config.review.limits())
        return files

    def looks(self) -> list[Look]:
        """Every alert for the page, in the order they were raised."""
        return [Look(case.number, case.kind, event.type, event.severity, event.track_id,
                     event.episode, item.event_id, case.frame / self.fps,
                     case.decided_frame / self.fps, event.box, case.verdict, tuple(case.answers),
                     dict(item.shown or {}),
                     None if item.later_index is None else item.later_index / self.fps)
                for item in sorted(self.done, key=lambda i: i.case.number)
                for case, event in [(item.case, item.event)]]


# --------------------------------------------------------------------------- cards and lists


def wrap(text: str, width: int, scale: float) -> list[str]:
    """``text`` in lines of at most ``width`` pixels (a longer single word stays whole)."""
    lines = [""]
    for word in text.split():
        longer = f"{lines[-1]} {word}".strip()
        if lines[-1] and cv2.getTextSize(longer, FONT, scale, 1)[0][0] > width:
            lines.append(word)
        else:
            lines[-1] = longer
    return lines


def draw_cards(scene: np.ndarray, items: list[Pending]) -> None:
    """The latest alerts at the bottom right, in place: the picture, the verdict, the answer."""
    height, width = scene.shape[:2]
    unit = min(height / 720, width / 960)
    side, pad = round(132 * unit), round(8 * unit)
    wide = round(390 * unit)
    x, y = width - wide - pad, height - pad
    for item in reversed(items):
        y -= side + 2 * pad
        if y < 0:
            break
        verdict = item.case.verdict
        colour, title = (AMBER, "SECOND LOOK ...") if verdict is None else \
            (RED, "KEPT") if verdict.kept else (GREY, "SET ASIDE")
        card = scene[y:y + side + 2 * pad, x:x + wide]
        card[:] = (card * 0.12 + 18).astype(np.uint8)
        cv2.rectangle(scene, (x, y), (x + wide - 1, y + side + 2 * pad - 1), colour,
                      max(2, round(3 * unit)), cv2.LINE_AA)
        if item.tiles:
            card[pad:pad + side, pad:pad + side] = cv2.resize(item.tiles[-1], (side, side),
                                                              interpolation=cv2.INTER_AREA)
        left = x + side + 2 * pad + round(4 * unit)
        room = x + wide - pad - left
        cv2.putText(scene, title, (left, y + round(32 * unit)), FONT, 0.72 * unit, colour, 2,
                    cv2.LINE_AA)
        body = [f"alert {item.case.number}: {KIND_TEXT[item.case.kind]}"]
        if verdict is not None:
            body.append(("saw: " if verdict.reviewed else "") + verdict.reason)
        lines = [line for text in body for line in wrap(text, room, 0.56 * unit)]
        for n, line in enumerate(lines[:4]):
            cv2.putText(scene, line, (left, y + round((62 + 24 * n) * unit)), FONT, 0.56 * unit,
                        WHITE, max(1, round(unit)), cv2.LINE_AA)
        y -= pad


def tile(image: np.ndarray, box, side: int = 220) -> np.ndarray:
    """The surroundings of ``box``, as a square picture with the box drawn."""
    height, width = image.shape[:2]
    x0, y0, x1, y1 = box
    half = max(x1 - x0, y1 - y0, 48) * 0.7
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = int(max(0, cx - half)), int(max(0, cy - half))
    right, bottom = int(min(width, cx + half)), int(min(height, cy + half))
    crop = image[top:bottom, left:right].copy()
    out = np.zeros((side, side, 3), np.uint8)
    if crop.size == 0:
        return out
    thickness = max(1, round(max(crop.shape[:2]) / side * 2))
    cv2.rectangle(crop, (int(x0) - left, int(y0) - top), (int(x1) - left, int(y1) - top), MARK,
                  thickness)
    scale = side / max(crop.shape[:2])
    size = (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale)))
    crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    y, x = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
    out[y:y + crop.shape[0], x:x + crop.shape[1]] = crop
    return out


def review_sheet(items: list[Pending], fps: float, columns: int = 3) -> np.ndarray:
    """Kept alerts on top, set-aside ones below: the picture(s) the model saw and its answer."""
    side, gap, caption = 220, 10, 44
    cell = 2 * side + gap
    width = columns * (cell + gap) + gap
    blocks: list[np.ndarray] = []
    for title, colour, wanted in (("KEPT - sent on", RED, True),
                                  ("SET ASIDE - to look at later", GREY, False)):
        mine = sorted((i for i in items if i.case.verdict.kept is wanted),
                      key=lambda i: i.case.number)
        head = np.full((44, width, 3), 24, np.uint8)
        cv2.rectangle(head, (0, 0), (8, 44), colour, -1)
        cv2.putText(head, f"{title}: {len(mine)}", (20, 30), FONT, 0.8, WHITE, 2, cv2.LINE_AA)
        blocks.append(head)
        for start in range(0, len(mine), columns):
            row = np.full((side + caption + gap, width, 3), 24, np.uint8)
            for c, item in enumerate(mine[start:start + columns]):
                x = gap + c * (cell + gap)
                for k, picture in enumerate(item.tiles[:2]):
                    row[:side, x + k * (side + gap):x + k * (side + gap) + side] = picture
                case = item.case
                lines = (f"#{case.number}  {case.frame / fps:.1f} s  {KIND_TEXT[case.kind]}",
                         f"seen: {case.verdict.reason}" if case.verdict.reviewed
                         else f"not reviewed: {case.verdict.reason}")
                for n, text in enumerate(lines):
                    cv2.putText(row, text, (x, side + 17 + 20 * n), FONT, 0.48,
                                WHITE if n == 0 else (190, 190, 190), 1, cv2.LINE_AA)
            blocks.append(row)
    return np.vstack(blocks)


