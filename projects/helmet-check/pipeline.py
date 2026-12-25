"""Helmet check: segment people and motorbikes -> track the bikes (reset at every scene cut)
-> put each person on the bike they ride -> about 8 times a second per bike (at most 10 times),
a crop of the bike and its riders goes to a helmet classifier that reads every seat -> once a
bike has enough
readings it is judged once: riders, helmets, verdict -> a violation event with a snapshot,
the compliance rate per minute, a table of every bike. Faces are blurred.

The decisions are in ``logic.py``; this file wires the models, the tracker and the drawing.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from statistics import median

import classifier as helmet_classifier
import cv2
import numpy as np
import supervision as sv
from logic import (
    CHECKING,
    COMPLIANT,
    NOT_JUDGED,
    NOT_READ,
    VIOLATION,
    Bike,
    CutRules,
    FaceMemory,
    FaceRules,
    HelmetMonitor,
    JudgeRules,
    Reading,
    RiderRules,
    SceneCutDetector,
    assign_riders,
    at_edge,
    bike_label,
    blur_region,
    compliance_pct,
    crop_box,
    decode,
    face_band,
    rate_rows,
    union_box,
    verdict_text,
)
from pydantic import Field, field_validator, model_validator

from core.annotate import FONT, WHITE, PanelAnchor, draw_panel, draw_tag, text_scale
from core.config import ModelConfig, ProjectConfig, StrictModel
from core.events import Event, EventSource
from core.models import Segmenter, build_segmenter
from core.runner import write_table
from core.video import VideoInfo

STATUS_BGR = {
    CHECKING: (0, 200, 255),
    COMPLIANT: (80, 200, 80),
    VIOLATION: (60, 60, 235),
    NOT_JUDGED: (150, 150, 150),
    NOT_READ: (150, 150, 150),
}
BIKE_COLUMNS = ("bike", "shot", "first_s", "last_s", "status", "riders", "helmets", "no_helmet",
                "seats", "no_votes", "readings", "votes_needed", "riders_seen", "crop_px",
                "judged_s", "judged_by", "snapshot")
PERSON, MOTORCYCLE = "person", "motorcycle"


# --------------------------------------------------------------------------- config


class ClassifierConfig(StrictModel):
    weights: str | None = None
    """``null``: the pinned file, downloaded once into ``weights/helmet-check/``. Or a path
    to a copy (relative to this file)."""
    sha256: str | None = helmet_classifier.SHA256
    """Hash a copy given in ``weights`` must have; ``null`` accepts any file (another model
    with the same input and output)."""
    threads: int | None = Field(None, ge=1)
    """ONNX Runtime threads (default: its own choice)."""

    @field_validator("weights")
    @classmethod
    def _path(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        path = Path(value).expanduser()
        base = (info.context or {}).get("base_dir")
        if base is not None and not path.is_absolute():
            path = Path(base) / path
        return str(path.resolve())


class RidersConfig(StrictModel):
    min_overlap: float = Field(0.2, ge=0.0, le=1.0)
    centre_slack: float = Field(0.1, ge=0.0)
    head_above: float = Field(0.1)
    reach_into: float = Field(0.3)

    def rules(self) -> RiderRules:
        return RiderRules(**self.model_dump())


class CropConfig(StrictModel):
    margin: float = Field(0.15, ge=0.0, le=1.0)
    """The box of the bike and its riders is widened by this share on every side."""
    edge_px: float = Field(2.0, ge=0.0)
    """A box this close to the frame border may be cut off and is not read."""


class JudgeConfig(StrictModel):
    every_s: float = Field(0.12, ge=0.0)
    min_box_px: float = Field(100.0, ge=1.0)
    min_readings: int = Field(4, ge=1)
    max_readings: int = Field(10, ge=1)
    no_helmet_share: float = Field(0.5, gt=0.0, le=1.0)
    min_no_votes: int = Field(2, ge=1)
    judge_after_s: float = Field(0.2, ge=0.0)
    lost_s: float = Field(1.5, ge=0.0)
    count_child: bool = True

    @model_validator(mode="after")
    def _order(self) -> JudgeConfig:
        if self.max_readings < self.min_readings:
            raise ValueError("judge.max_readings must be >= judge.min_readings")
        return self

    def rules(self) -> JudgeRules:
        return JudgeRules(**self.model_dump())


class SceneCutConfig(StrictModel):
    enabled: bool = True
    threshold: float = Field(0.3, gt=0.0, le=1.0)
    min_gap_s: float = Field(1.0, ge=0.0)

    def rules(self) -> CutRules:
        return CutRules(self.threshold, self.min_gap_s)


class PrivacyConfig(StrictModel):
    blur_faces: bool = True
    """Blur every detected person's face in the video, the snapshots and the clips."""
    confidence: float = Field(0.1, ge=0.0, le=1.0)
    """People the detector is only this sure of are blurred too; below ``model.confidence``
    they count for nothing else."""
    head_min: tuple[float, float] = (0.17, 0.3)
    head_max: tuple[float, float, float] = (0.27, 0.45, 1.35)
    rider_top: float = Field(0.2, ge=0.0, le=1.0)
    below: float = Field(1.1, gt=0.0)
    width: float = Field(1.6, gt=0.0)
    hold_s: float = Field(0.5, ge=0.0)
    """Keep blurring a face this long after the detector misses the person."""

    def rules(self) -> FaceRules:
        return FaceRules(tuple(self.head_min), tuple(self.head_max), self.rider_top, self.below,
                         self.width)


def default_model() -> ModelConfig:
    return ModelConfig(classes=[PERSON, MOTORCYCLE], duplicate_iou=None)


class HelmetConfig(ProjectConfig):
    """``config.yaml`` schema."""

    model: ModelConfig = Field(default_factory=default_model)
    classifier: ClassifierConfig = Field(default_factory=ClassifierConfig)
    riders: RidersConfig = Field(default_factory=RidersConfig)
    crop: CropConfig = Field(default_factory=CropConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    scene_cut: SceneCutConfig = Field(default_factory=SceneCutConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    rate_bin_s: float = Field(60.0, gt=0.0)
    """Bin of the compliance rate table (``<stem>_per_minute.csv``)."""
    timeline_bin_s: float = Field(1.0, gt=0.0)
    """Bin of the running totals (``<stem>_timeline.csv``)."""
    snapshot_height: int = Field(320, ge=32)
    panel: PanelAnchor = "top-left"

    @model_validator(mode="after")
    def _classes(self) -> HelmetConfig:
        missing = {PERSON, MOTORCYCLE} - set(self.model.classes)
        if self.model.classes and missing:
            raise ValueError(f"model.classes must include {sorted(missing)}")
        return self


def detector_config(config: HelmetConfig) -> ModelConfig:
    """The model's settings with the confidence it must run at: low enough for the face blur.
    The pipeline drops what is below ``model.confidence`` before it judges anything."""
    model = config.model
    if not config.privacy.blur_faces:
        return model
    return model.model_copy(
        update={"confidence": min(model.confidence, config.privacy.confidence)})


# --------------------------------------------------------------------------- pipeline


class HelmetCheckPipeline(EventSource):
    """Implements ``core.runner.FramePipeline``; emits ``core.events`` (see README, Events)."""

    def __init__(self, config: HelmetConfig, segmenter: Segmenter | None = None,
                 classifier=None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(detector_config(config))
        self.classifier = classifier or helmet_classifier.load(
            config.classifier.weights, config.classifier.sha256, config.classifier.threads)
        names = {name: cid for cid, name in self.segmenter.class_names.items()}
        missing = [n for n in (PERSON, MOTORCYCLE) if n not in names]
        if missing:
            raise ValueError(f"the person/bike model has no class {missing}")
        self.person_id, self.bike_id = names[PERSON], names[MOTORCYCLE]
        self.rider_rules = config.riders.rules()
        self.face_rules = config.privacy.rules()

    # ------------------------------------------------------------------ setup

    def start(self, info: VideoInfo) -> None:
        from core.tracking import Tracker  # the tracker package is only needed for a run

        self.info = info
        self.fps = info.fps
        self.tracker = Tracker(info.fps, self.config.tracker)
        self.faces = FaceMemory(self.config.privacy.hold_s)
        self.monitor = HelmetMonitor(self.config.judge.rules(), self.classifier.positions)
        self.cuts = SceneCutDetector(self.config.scene_cut.rules())
        self.cut_times: list[float] = []
        self.readings: list[dict] = []
        self.crops: dict[int, np.ndarray] = {}      # bike number -> snapshot crop
        self.best_frames: dict[int, np.ndarray] = {}  # open bike -> annotated frame, best seen
        self.fresh: list[Bike] = []                 # bikes best seen in the current frame
        self.timeline: list[dict] = []
        self.last_t = 0.0
        self.last_index = -1
        self.classifier_calls = 0
        self.ended = False

    # ------------------------------------------------------------------ per frame

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        t = index / self.fps
        self.last_t, self.last_index = t, index
        height, width = frame.shape[:2]
        judged: list[Bike] = []
        cut = self.config.scene_cut.enabled and self.cuts.update(frame, t)
        if cut:  # the old shot's bikes are judged on what they have, pictured as best seen
            judged += self.monitor.new_shot(t)
            self.tracker.reset()
            self.faces.reset()
            self.cut_times.append(round(t, 3))

        found = self.segmenter.predict(frame)
        people = found[found.class_id == self.person_id] if len(found) else found
        bikes = found[found.class_id == self.bike_id] if len(found) else found
        sure = self._sure(people)
        tracked = self.tracker.update(bikes[self._sure(bikes)] if len(bikes) else bikes)
        rides = assign_riders(people.xyxy, tracked.xyxy, self.rider_rules) \
            if len(people) and len(tracked) else [-1] * len(people)

        scene = frame.copy()
        if self.config.privacy.blur_faces:
            self._blur_faces(scene, people, rides, sure, t)
        # from here on only the people the detector is sure of
        persons = people[sure] if len(people) else people
        who = [bike for bike, keep in zip(rides, sure, strict=True) if keep]

        shown: list[tuple[Bike, bool]] = []
        for row in range(len(tracked)):
            riders = [k for k, b in enumerate(who) if b == row]
            box = union_box([tracked.xyxy[row], *(persons.xyxy[k] for k in riders)])
            readable = bool(riders) and box[3] - box[1] >= self.config.judge.min_box_px \
                and not at_edge(box, width, height, self.config.crop.edge_px)
            bike = self.monitor.seen(int(tracked.tracker_id[row]), t, box, readable=readable)
            if readable and self.monitor.due(bike, t):
                judged += self._read(frame, scene, bike, box, t, len(riders))
            shown.append((bike, bool(riders)))
        judged += self.monitor.step(t)
        if self.info.total_frames and index >= self.info.total_frames - 1 and not self.ended:
            self.ended = True  # the last frame of a file: judge now, while the bikes show
            judged += self.monitor.finish(t)
        self._record_timeline(t, shown)
        self._draw(scene, shown, t)
        self._keep_best_frames(scene)
        for bike in judged:
            self._emit(index, bike)
        self._drop_closed_frames()
        return scene

    def _keep_best_frames(self, scene: np.ndarray) -> None:
        """The annotated frame of every bike read at its largest so far in this frame: the
        picture of its event, whenever it is judged (after it left, at a scene cut, at the end).
        """
        if self.fresh and self.events.enabled:
            kept = scene.copy()  # shared by the bikes of this frame; an Event copies it
            for bike in self.fresh:
                self.best_frames[bike.number] = kept
        self.fresh = []

    def _drop_closed_frames(self) -> None:
        """Only bikes still being read keep a frame (about 2.7 MB each at 720p)."""
        for number in [n for n in self.best_frames
                       if self.monitor.bikes[n - 1].status != CHECKING]:
            del self.best_frames[number]

    def _read(self, frame: np.ndarray, scene: np.ndarray, bike: Bike, box, t: float,
              riders_seen: int) -> list[Bike]:
        """One classifier reading of ``bike`` from the unblurred frame."""
        height, width = frame.shape[:2]
        x0, y0, x1, y1 = crop_box(box, self.config.crop.margin, width, height)
        crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            return []
        probabilities = self.classifier.predict(np.ascontiguousarray(crop))
        self.classifier_calls += 1
        states = decode(probabilities, self.classifier.classes)
        crop_h = box[3] - box[1]
        reading = Reading(t, states, crop_h, riders_seen)
        if crop_h > bike.best_height:  # the snapshot: the largest crop, faces blurred
            bike.best_height, bike.best_box, bike.best_s = crop_h, tuple(box), t
            self.crops[bike.number] = self._fit(scene[y0:y1, x0:x1].copy())
            self.fresh.append(bike)
        judged = self.monitor.observe(bike, reading)
        row = {"t_s": round(t, 3), "bike": bike.number, "shot": bike.shot,
               "x0": x0, "y0": y0, "x1": x1, "y1": y1,
               "crop_px": round(crop_h), "riders_seen": riders_seen}
        for seat, state, probs in zip(self.classifier.positions, states, probabilities,
                                      strict=True):
            row[seat] = state
            row[f"{seat}_p"] = round(float(np.max(probs)), 3)
        self.readings.append(row)
        return judged

    def _fit(self, crop: np.ndarray) -> np.ndarray:
        limit = self.config.snapshot_height
        if crop.shape[0] <= limit:
            return crop
        scale = limit / crop.shape[0]
        return cv2.resize(crop, (max(1, round(crop.shape[1] * scale)), limit),
                          interpolation=cv2.INTER_AREA)

    def _sure(self, found: sv.Detections) -> np.ndarray:
        """Which detections reach ``model.confidence``; the others are for the blur only."""
        if found.confidence is None:
            return np.ones(len(found), bool)
        return found.confidence >= self.config.model.confidence

    def _blur_faces(self, scene: np.ndarray, persons: sv.Detections, who: list[int],
                    sure: np.ndarray, t: float) -> None:
        """Every person detected now, the doubtful ones too, and for ``privacy.hold_s`` the
        faces the detector just lost."""
        masks = persons.mask if persons.mask is not None and len(persons) else None
        bands, known = [], []
        for k in range(len(persons)):
            band = face_band(tuple(float(v) for v in persons.xyxy[k]),
                             None if masks is None else masks[k], riding=who[k] >= 0,
                             rules=self.face_rules)
            if band is not None:
                bands.append(band)
                known.append(bool(sure[k]))
        for band in [*bands, *self.faces.update(t, bands, known)]:
            blur_region(scene, band)

    def _emit(self, index: int, bike: Bike) -> None:
        """``core.events``: one event per bike judged in violation. Its picture is the
        annotated frame where the bike was read at its largest, with the box it had there
        (by the time it is judged it may have left, and another bike stand in its place);
        the crop of the bike and its riders (faces blurred) goes along as an extra. The
        picture's own panel shows its time; ``values["seen_s"]`` has it too."""
        verdict = bike.verdict
        if verdict is None or not verdict.violation:
            return
        image = self.best_frames.get(bike.number)
        crop = self.crops.get(bike.number)
        self.events.emit(Event(
            "helmet_violation", index, "warning", track_id=bike.number,
            box=bike.box if image is None or bike.best_box is None else bike.best_box,
            values={"riders": verdict.riders, "no_helmet": verdict.no_helmet,
                    "helmets": verdict.helmets, "seats": list(verdict.seats),
                    "states": list(verdict.states), "no_votes": list(verdict.no_votes),
                    "readings": verdict.readings, "votes_needed": verdict.threshold,
                    "riders_seen": bike.riders_seen,
                    "crop_px": round(median(r.height_px for r in bike.readings)),
                    "shot": bike.shot, "first_s": round(bike.first_s, 2),
                    "judged_s": round(bike.judged_s, 2), "judged_by": bike.judged_by,
                    "seen_s": None if bike.best_s is None else round(bike.best_s, 2)},
            episode=f"bike-{bike.number}",
            # no kept frame (cannot happen for a judged bike): the current frame would show
            # whatever is there now, so no snapshot rather than a wrong one
            evidence=None if image is not None else False,
            image=image,
            extras={} if crop is None else {"crop": crop},
            message=f"bike {bike.number}: {verdict.no_helmet} of {verdict.riders} "
                    f"rider{'s' if verdict.riders != 1 else ''} without a helmet "
                    f"({verdict_text(verdict).split(': ', 1)[1]})"))

    def _record_timeline(self, t: float, shown: list[tuple[Bike, bool]]) -> None:
        moment = round(int(t // self.config.timeline_bin_s) * self.config.timeline_bin_s, 2)
        if self.timeline and self.timeline[-1]["time_s"] == moment:
            return
        judged = self.monitor.judged()
        share = compliance_pct(judged)
        self.timeline.append({
            "time_s": moment,
            "bikes_in_view": len(shown),
            "with_riders": sum(1 for _, ridden in shown if ridden),
            "judged_so_far": len(judged),
            "violations_so_far": sum(b.verdict.violation for b in judged),
            "compliance_pct_so_far": "" if share is None else share,
        })

    # ------------------------------------------------------------------ drawing

    def _draw(self, scene: np.ndarray, shown: list[tuple[Bike, bool]], t: float) -> None:
        scale = text_scale(scene) * 0.8
        thick = max(2, round(scene.shape[0] / 360))
        tags = []
        for bike, ridden in shown:
            status = bike.status
            x0, y0, x1, y1 = (round(v) for v in bike.box)
            colour = STATUS_BGR[status]
            if not ridden and status in (NOT_READ, NOT_JUDGED):
                cv2.rectangle(scene, (x0, y0), (x1, y1), colour, 1, cv2.LINE_AA)
                continue  # a parked or riderless bike: no tag
            cv2.rectangle(scene, (x0, y0), (x1, y1), colour,
                          thick + (1 if status == VIOLATION else 0), cv2.LINE_AA)
            tags.append((status == VIOLATION, bike_label(bike, self.config.judge.min_readings),
                         ((x0 + x1) // 2, max(14, y0 - 14)), colour))
        self._draw_panel(scene, shown, t)
        tags.sort(key=lambda tag: tag[0])  # violations on top of the others
        for _, text, centre, colour in tags:  # last: never under the panel
            draw_tag(scene, text, centre, color=colour, scale=scale)

    def _draw_panel(self, scene: np.ndarray, shown: list[tuple[Bike, bool]], t: float) -> None:
        judged = self.monitor.judged()
        share = compliance_pct(judged)
        rows = [
            ["bikes in view", len(shown)],
            ["bikes judged", len(judged)],
            ["all helmets", sum(not b.verdict.violation for b in judged)],
            ["violations", sum(b.verdict.violation for b in judged)],
            ["riders without", sum(b.verdict.no_helmet for b in judged)],
            ["compliance", "-" if share is None else f"{share:.0f} %"],
        ]
        if self.cut_times and t - self.cut_times[-1] < 1.5:
            rows.append(["scene cut: ids reset", ""])
        draw_panel(scene, rows, title=f"Helmet check  t = {t:.1f} s", anchor=self.config.panel)

    # ------------------------------------------------------------------ results

    def _finished(self) -> None:
        """Judge what is still open at the end (idempotent); their events bring the frame
        each bike was best seen in (no clip: the video has ended)."""
        if not self.ended:
            self.ended = True
            for bike in self.monitor.finish(self.last_t):
                self._emit(max(0, self.last_index), bike)
            self.best_frames.clear()

    def bike_rows(self) -> list[dict]:
        self._finished()
        rows = []
        for bike in self.monitor.bikes:
            if not bike.readings:
                continue  # never readable: parked, riderless, too small or at the edge
            v = bike.verdict
            rows.append({
                "bike": bike.number, "shot": bike.shot,
                "first_s": round(bike.first_s, 2), "last_s": round(bike.last_s, 2),
                "status": bike.status,
                "riders": "" if v is None else v.riders,
                "helmets": "" if v is None else v.helmets,
                "no_helmet": "" if v is None else v.no_helmet,
                "seats": "" if v is None else " ".join(
                    f"{s}:{'H' if st == 'helmet' else 'N'}" for s, st in zip(v.seats, v.states,
                                                                            strict=True)),
                "no_votes": "" if v is None else " ".join(str(n) for n in v.no_votes),
                "readings": len(bike.readings),
                "votes_needed": "" if v is None else v.threshold,
                "riders_seen": bike.riders_seen,
                "crop_px": round(median(r.height_px for r in bike.readings)),
                "judged_s": "" if bike.judged_s is None else round(bike.judged_s, 2),
                "judged_by": bike.judged_by,
                "snapshot": self._snapshot_name(bike) if bike.number in self.crops else "",
            })
        return rows

    @staticmethod
    def _snapshot_name(bike: Bike) -> str:
        return f"bike{bike.number:03d}_{bike.status.replace(' ', '_')}.jpg"

    def shot_rows(self) -> list[dict]:
        self._finished()
        rows = []
        starts = self.monitor.shot_starts
        for shot, start in enumerate(starts, start=1):
            end = starts[shot] if shot < len(starts) else self.last_t + 1 / self.fps
            members = [b for b in self.monitor.judged() if b.shot == shot]
            share = compliance_pct(members)
            rows.append({
                "shot": shot, "from_s": round(start, 2), "to_s": round(end, 2),
                "bikes_judged": len(members),
                "all_helmets": sum(not b.verdict.violation for b in members),
                "violations": sum(b.verdict.violation for b in members),
                "riders": sum(b.verdict.riders for b in members),
                "no_helmet": sum(b.verdict.no_helmet for b in members),
                "compliance_pct": "" if share is None else share,
                "not_judged": sum(1 for b in self.monitor.bikes
                                  if b.shot == shot and b.status == NOT_JUDGED),
            })
        return rows

    def table(self) -> list[dict]:
        """One row per shot (one per video without cuts): bikes judged, violations, rate."""
        return self.shot_rows()

    def summary(self) -> dict:
        bikes = self.bike_rows()
        judged = self.monitor.judged()
        share = compliance_pct(judged)
        return {
            "model": {
                "detector": {"backend": self.config.model.backend,
                             "weights": self.config.model.weights,
                             "classes": list(self.config.model.classes),
                             "confidence": self.config.model.confidence,
                             "imgsz": self.config.model.imgsz,
                             "device": self.segmenter.device},
                "classifier": {"repo": helmet_classifier.REPO_ID,
                               "revision": helmet_classifier.REVISION,
                               "file": Path(getattr(self.classifier, "path", "fake")).name,
                               "seats": list(self.classifier.positions),
                               "classes": list(self.classifier.classes),
                               "device": getattr(self.classifier, "device", "cpu")},
            },
            "rules": {
                "riders": asdict(self.rider_rules),
                "crop": self.config.crop.model_dump(),
                "judge": asdict(self.monitor.rules),
                "scene_cut": {**asdict(self.cuts.rules), "enabled": self.config.scene_cut.enabled},
                "privacy": self.config.privacy.model_dump(),
            },
            "scene_cuts_s": self.cut_times,
            "shots": self.shot_rows(),
            "bikes_judged": len(judged),
            "bikes_all_helmets": sum(not b.verdict.violation for b in judged),
            "violations": sum(b.verdict.violation for b in judged),
            "riders": sum(b.verdict.riders for b in judged),
            "riders_no_helmet": sum(b.verdict.no_helmet for b in judged),
            "compliance_pct": share,
            "bikes_not_judged": sum(1 for b in self.monitor.bikes if b.status == NOT_JUDGED),
            "classifier_calls": self.classifier_calls,
            "bikes": bikes,
            "note": ("A bike is judged once, from several classifier readings of the bike and "
                     "its riders; compliance = judged bikes on which every rider wears a "
                     "helmet / judged bikes. Every violation needs a human check: the "
                     "classifier always answers helmet or no helmet, even for a head it cannot "
                     "see. Faces are blurred (best effort); nobody is identified and "
                     "no plate is read."),
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """Bike table, per-minute rate, running totals, every reading, violation snapshots."""
        output_dir = Path(output_dir)
        rows = self.bike_rows()
        files: dict[str, Path] = {}
        bikes_path = output_dir / f"{stem}_bikes.csv"
        if rows:
            write_table(bikes_path, rows)
        else:
            bikes_path.write_text(",".join(BIKE_COLUMNS) + "\n", encoding="utf-8")
        files["bikes"] = bikes_path
        files["per minute"] = write_table(
            output_dir / f"{stem}_per_minute.csv",
            rate_rows(self.monitor.bikes, self.config.rate_bin_s, self.last_t + 1 / self.fps))
        files["timeline"] = write_table(output_dir / f"{stem}_timeline.csv", self.timeline)
        if self.readings:
            files["readings"] = write_table(output_dir / f"{stem}_readings.csv", self.readings)
        folder = output_dir / f"{stem}_bikes"
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("bike*.jpg"):
            old.unlink()
        tiles = []
        for bike in self.monitor.bikes:
            crop = self.crops.get(bike.number)
            if crop is None:
                continue
            cv2.imwrite(str(folder / self._snapshot_name(bike)), crop)
            if bike.verdict is not None and bike.verdict.violation:
                tiles.append((crop, [f"bike {bike.number}  shot {bike.shot}",
                                     verdict_text(bike.verdict),
                                     f"judged at {bike.judged_s:.1f} s"]))
        files["snapshots"] = folder
        sheet = output_dir / f"{stem}_violations.png"
        cv2.imwrite(str(sheet), contact_sheet(tiles, title=f"{len(tiles)} bikes with a rider "
                                                           "without a helmet"))
        files["sheet"] = sheet
        return files


def contact_sheet(tiles: list[tuple[np.ndarray, list[str]]], *, title: str,
                  tile_height: int = 240, columns: int = 5) -> np.ndarray:
    """One tile per violation: the snapshot crop, then its caption lines, on a dark sheet.
    (After ``contact_sheet`` in projects/ppe-compliance/pipeline.py.)"""
    scale, line = 0.5, 20
    caption_lines = max((len(lines) for _, lines in tiles), default=0)
    resized = []
    for crop, lines in tiles:
        factor = tile_height / crop.shape[0]
        width = max(1, round(crop.shape[1] * factor))
        resized.append((cv2.resize(crop, (width, tile_height), interpolation=cv2.INTER_AREA),
                        lines))
    tile_width = max([260, *(img.shape[1] for img, _ in resized)])
    cell_h = tile_height + caption_lines * line + 12
    rows = max(1, -(-len(resized) // columns))
    cols = max(1, min(columns, len(resized)))
    header = 40
    sheet = np.full((header + rows * cell_h + 8, cols * (tile_width + 8) + 8, 3), 32, np.uint8)
    cv2.putText(sheet, title if resized else f"{title}: none", (10, 27), FONT, 0.7, WHITE, 2,
                cv2.LINE_AA)
    for i, (img, lines) in enumerate(resized):
        r, c = divmod(i, columns)
        x, y = 8 + c * (tile_width + 8), header + r * cell_h
        sheet[y:y + tile_height, x:x + img.shape[1]] = img
        cv2.rectangle(sheet, (x, y), (x + img.shape[1] - 1, y + tile_height - 1),
                      STATUS_BGR[VIOLATION], 2)
        for k, text in enumerate(lines):
            colour = WHITE if k != 1 else (140, 140, 255)
            cv2.putText(sheet, text, (x + 2, y + tile_height + 16 + k * line), FONT, scale,
                        colour, 1, cv2.LINE_AA)
    return sheet
