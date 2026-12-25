"""Basketball shots: ball and players -> camera motion, cuts, rim -> ball path -> shots.

``process`` runs the model on every frame and keeps what the analysis needs: ball candidates,
player boxes with track ids, the frame-to-reference homography of the whole frame, and the
rim line moved into the frame by :class:`motion.RimTracker`. Whether a flight is a shot, and
how it ended, needs the frames after it reached the rim as well as before, so the analysis
runs once the video is done (``table``/``summary``, all of it in the model-free
``logic.py``). ``finish`` then draws the annotated video a second time from the frames kept
in memory as JPEG, now with the running score, and writes the shots table, a per-frame table
and the shot chart. With a ``page:`` section it also writes the shot log (``logbook_page.py``),
with a ``practice:`` section the page of a whole shooting practice (``practice_page.py``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np
from court import Court, CourtConfig
from logbook_page import (
    close_up,
    draw_flight,
    entries,
    height_curve,
    moment,
    write_page,
)
from logic import (
    MADE,
    MISSED,
    UNCLEAR,
    BallPoint,
    Candidate,
    NetLook,
    NetRules,
    Observation,
    Shot,
    ShotRules,
    at_the_rim,
    choose_ball,
    find_shots,
    fits_hands,
    from_rim_units,
    in_foot_zone,
    join_attempts,
    link_tracklets,
    nearest_person,
    net_change,
    percentage,
    rim_units,
    score_at,
    settle,
    static_candidates,
    trace_back,
    whole_percentage,
)
from motion import CameraMotion, RimTracker, apply_h
from practice_page import SHOT_COLUMNS as PRACTICE_COLUMNS
from practice_page import PracticePage, PracticeRecorder, doubts, floor_place
from pydantic import Field, model_validator
from rim_watch import RimWatch, Spot

from core.annotate import BLACK, WHITE, draw_panel, draw_tag, text_scale
from core.config import Point2, ProjectConfig, StrictModel, Units, scale_points
from core.logbook import LogbookPage, photo
from core.models import Segmenter, build_segmenter
from core.runner import write_table
from core.tracking import Tracker
from core.video import VideoInfo, VideoWriter, read_frame

REFERENCE_HEIGHT = 720
"""Pixel settings are given for a 720-pixel-high frame and scaled with the frame height."""

RESULT_BGR = {MADE: (0, 200, 0), MISSED: (0, 0, 230), UNCLEAR: (160, 160, 160)}
RIM_BGR = (0, 215, 255)
PERSON_BGR = (90, 90, 90)
BALL_BGR = (0, 255, 255)
SHOOTER_BGR = (255, 160, 0)
FEET_S = 0.35
"""A shooter is in the air for less than this before the ball leaves the hands."""
SHOT_COLUMNS = ["shot", "scene", "time_s", "result", "reason", "cross_u", "decided_s",
                "release_s", "release_x", "release_y", "shooter"]


class BallConfig(StrictModel):
    """Which detections may be the ball."""

    class_name: str = "basketball"
    """Name of the ball class among ``model.classes``."""
    confidence: float = Field(0.25, ge=0, le=1)
    foot_fraction: float = Field(0.3, ge=0, lt=1)
    """Drop candidates in this bottom fraction of a person box: shoes, not the ball."""
    static_radius_px: float = Field(6.0, gt=0)
    static_frames: int = Field(12, ge=2)
    """A candidate whose reference spot holds candidates on this many frames is static."""
    static_window_s: float = Field(5.0, gt=0)
    """... counted over this long before and after it."""


class PlayerConfig(StrictModel):
    class_name: str = "person"
    trace_back_s: float = Field(0.0, ge=0)
    """A ball that is first seen in the air is followed back along its curve for this long, to
    the hands it came from. For a camera that stands still; 0 turns it off."""
    confidence: float = Field(0.3, ge=0, le=1)
    reach: float = Field(0.5, ge=0)
    """The shooter is the person nearest the release, within this x their box height."""
    ball_share: tuple[float, float] = (0.07, 0.25)
    """... and the ball is between these shares of that height: not somebody who stands in
    front of the camera while another one shoots behind them."""


class CameraConfig(StrictModel):
    """Whole-frame camera motion and hard cuts (``motion.CameraMotion``)."""

    compensate: bool = True
    """Off: no motion compensation and no cut detection (one scene)."""
    width: int = Field(640, ge=160)
    min_inliers: int = Field(30, ge=4)
    cut_residual: float = Field(12.0, gt=0)
    """Mean grey-level difference (0-255) after warping above which a frame starts a scene."""


class RimTrackingConfig(StrictModel):
    """How the rim follows the camera (``motion.RimTracker``)."""

    follow: bool = True
    """Off: each rim stays where it was drawn (a camera on a tripod)."""
    side: float = Field(1.2, gt=0)
    above: float = Field(1.2, gt=0)
    below: float = Field(0.6, ge=0)


class RimConfig(StrictModel):
    """One rim: a line across it at the height of its centre, drawn on the frame at
    ``at_s``; it applies from that frame until the next hard cut."""

    start: Point2
    end: Point2
    units: Units = "relative"
    at_s: float = Field(0.0, ge=0)

    @model_validator(mode="after")
    def _validate(self) -> RimConfig:
        if self.units == "relative":
            for x, y in (self.start, self.end):
                if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                    raise ValueError(f"relative coordinates must be within [0, 1], got "
                                     f"({x}, {y}); set units: pixel to use pixel coordinates")
        if self.start == self.end:
            raise ValueError("rim start and end must differ")
        return self

    def to_pixels(self, width: int, height: int) -> np.ndarray:
        """``(2, 2)`` float pixels, start then end (not rounded)."""
        return scale_points([self.start, self.end], self.units, width, height)


class RimWatchConfig(StrictModel):
    """A close look at the rim without the model (``rim_watch.py``), for a camera that stands
    still: when it moves, the background behind the net moves too."""

    net: bool = False
    """Let the net decide between made and missed when it can be seen."""
    net_moved: float = Field(0.2, gt=0)
    """The net has moved when it changed by this share of its own contrast."""
    ball: bool = False
    """Fill the gaps of the detector with moving spots of the ball's size."""
    difference: float = Field(22.0, gt=0)
    """Grey levels (0-255) by which such a spot differs from the last two seconds."""


class LinkingConfig(StrictModel):
    """How detections are linked into a ball path (``logic.link_tracklets``)."""

    max_gap_s: float = Field(0.2, ge=0)
    gate_px: float = Field(20.0, gt=0)
    gate_speed: float = Field(0.6, ge=0)
    start_gate_px: float = Field(45.0, gt=0)
    min_points: int = Field(4, ge=2)
    min_extent_px: float = Field(30.0, ge=0)
    max_inside: float = Field(0.8, ge=0, le=1)


class ShotConfig(StrictModel):
    """Shot rules (``logic.find_shots``); distances in rim widths, times in seconds."""

    near: float = Field(0.75, ge=0)
    approach: float = Field(1.5, gt=0)
    from_above: float = Field(0.25, ge=0)
    bounce: float = Field(0.25, gt=0)
    unclear_band: float = Field(0.12, ge=0, lt=0.5)
    again_s: float = Field(0.6, ge=0)
    """The ball coming down again this soon after a decision is still the same shot."""
    largest_ball: float = Field(1.0, gt=0)
    """A ball at the rim is about half as wide as the rim. One that looks larger than this is
    close to the camera, not at the rim."""
    max_gap_s: float = Field(1.0, gt=0)
    interpolate_gap_s: float = Field(0.27, ge=0)
    below: float = Field(1.2, gt=0)
    decide_s: float = Field(1.5, gt=0)
    flight_s: float = Field(1.6, gt=0)
    release_gap_s: float = Field(0.3, gt=0)
    min_rise: float = Field(1.0, ge=0)
    fastest: float = Field(75.0, gt=0)
    """Rim widths per second; on the way back to the release a faster step is another ball."""

    def rules(self, fps: float) -> ShotRules:
        def frames(seconds: float) -> int:
            return max(1, round(seconds * fps))

        return ShotRules(
            near=self.near, approach=self.approach, from_above=self.from_above,
            bounce=self.bounce, band=self.unclear_band, max_gap=frames(self.max_gap_s),
            interpolate_gap=frames(self.interpolate_gap_s), below=self.below,
            decide=frames(self.decide_s), flight=frames(self.flight_s),
            release_gap=frames(self.release_gap_s), min_rise=self.min_rise,
            fastest=self.fastest / fps)


class RenderConfig(StrictModel):
    second_pass: bool = True
    """Draw the annotated video again once the shots are known (frames kept as JPEG)."""
    buffer_frames: int = Field(5400, ge=0)
    """At most this many frames are kept; a longer source keeps the first-pass video."""
    jpeg_quality: int = Field(92, ge=50, le=100)
    result_s: float = Field(1.5, gt=0)
    """How long a shot's result stays on screen."""


class BasketballShotsConfig(ProjectConfig):
    ball: BallConfig = Field(default_factory=BallConfig)
    players: PlayerConfig = Field(default_factory=PlayerConfig)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    rim_tracking: RimTrackingConfig = Field(default_factory=RimTrackingConfig)
    rims: list[RimConfig] = Field(default_factory=list)
    rim_watch: RimWatchConfig = Field(default_factory=RimWatchConfig)
    linking: LinkingConfig = Field(default_factory=LinkingConfig)
    shots: ShotConfig = Field(default_factory=ShotConfig)
    render: RenderConfig = Field(default_factory=RenderConfig)
    page: LogbookPage | None = None
    """Also write the shot log, ``<stem>_logbook.html`` (``logbook_page.py``)."""
    court: CourtConfig | None = None
    """The floor of a camera that stands still: shots get a place in metres (``court.py``)."""
    practice: PracticePage | None = None
    """Also write the shooting practice, ``<stem>_practice.html`` (``practice_page.py``)."""

    @model_validator(mode="after")
    def _still(self) -> BasketballShotsConfig:
        if self.court is not None and self.rim_tracking.follow:
            raise ValueError("court: needs a camera that stands still (rim_tracking.follow: false)")
        return self


@dataclass
class FrameRecord:
    frame: int
    scene: int
    to_ref: np.ndarray
    people: np.ndarray
    ids: list[int]
    candidates: list[Candidate]
    rim: np.ndarray | None
    feet: int = 0
    net: NetLook | None = None


@dataclass
class Analysis:
    ball: dict[int, BallPoint]
    observations: dict[int, Observation]
    shots: list[Shot]
    static: int = 0
    raw: int = 0
    loose: int = 0
    shot_of: dict[int, int] = field(default_factory=dict)


class BasketballShotsPipeline:
    """Implements ``core.runner.FramePipeline``; the analysis runs when the video is done."""

    def __init__(self, config: BasketballShotsConfig,
                 segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        names = {name.lower(): cid for cid, name in self.segmenter.class_names.items()}
        for role, name in (("ball", config.ball.class_name),
                           ("players", config.players.class_name)):
            if name.lower() not in names:
                raise ValueError(f"{role}.class_name {name!r} is not among the model classes "
                                 f"{list(self.segmenter.class_names.values())}")
        self.ball_id = names[config.ball.class_name.lower()]
        self.person_id = names[config.players.class_name.lower()]

    # -- FramePipeline -------------------------------------------------------------------

    def start(self, info: VideoInfo) -> None:
        cam, follow = self.config.camera, self.config.rim_tracking
        self.info = info
        self.px = info.height / REFERENCE_HEIGHT
        self.tracker = Tracker(info.fps, self.config.tracker)
        self.id_offset = 0
        self.max_id = 0
        self.motion = CameraMotion(width=cam.width, min_inliers=cam.min_inliers,
                                   cut_residual=cam.cut_residual)
        self.rim_tracker = RimTracker(side=follow.side, above=follow.above, below=follow.below)
        rims = sorted(self.config.rims, key=lambda r: r.at_s)
        self.rim_starts = [(max(0, math.ceil(r.at_s * info.fps - 0.5)),
                            r.to_pixels(info.width, info.height)) for r in rims]
        self.next_rim = 0
        self.watch = RimWatch(info.fps, difference=self.config.rim_watch.difference)
        self.records: list[FrameRecord] = []
        self.jpegs: list[bytes] = []
        self.buffer_full = False
        self.scene_frames: dict[int, np.ndarray] = {}
        self._analysis: Analysis | None = None
        self.court = None if self.config.court is None else \
            Court(self.config.court, info.width, info.height)
        self.practice = None if self.config.practice is None else \
            PracticeRecorder(self.config.practice, info)

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        detections = self.segmenter.predict(frame)
        if len(detections):
            ball = detections[(detections.class_id == self.ball_id)
                              & (detections.confidence >= self.config.ball.confidence)]
            people = detections[(detections.class_id == self.person_id)
                                & (detections.confidence >= self.config.players.confidence)]
        else:
            ball = people = detections
        boxes = people.xyxy if len(people) else np.empty((0, 4))

        cut = False
        if self.config.camera.compensate:
            step = self.motion.update(frame, boxes)
            to_ref, scene, cut = step.to_ref, step.shot, step.cut
        else:
            to_ref, scene = np.eye(3), 0
        if cut:  # a new scene: new player ids (numbered on from the last scene's), no rim
            self.tracker = Tracker(self.info.fps, self.config.tracker)
            self.id_offset = self.max_id
            self.rim_tracker.stop()
            self.watch.forget()
        tracked = self.tracker.update(people)
        ids = [int(t) + self.id_offset for t in tracked.tracker_id] if len(tracked) else []
        self.max_id = max([self.max_id, *ids])
        rim = self._rim(frame, index, boxes)
        if scene not in self.scene_frames:
            self.scene_frames[scene] = frame.copy()

        candidates, feet = [], 0
        for (x1, y1, x2, y2), conf in zip(ball.xyxy if len(ball) else [],
                                          ball.confidence if len(ball) else [], strict=True):
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if in_foot_zone(cx, cy, boxes, self.config.ball.foot_fraction):
                feet += 1
                continue
            rx, ry = apply_h(to_ref, [[cx, cy]])[0]
            inside = bool(np.any((boxes[:, 0] <= cx) & (cx <= boxes[:, 2])
                                 & (boxes[:, 1] <= cy) & (cy <= boxes[:, 3])))
            candidates.append(Candidate(index, float(cx), float(cy), float(rx), float(ry),
                                        float(conf), float(max(x2 - x1, y2 - y1)), inside))
        net, spots = self._look_at_rim(frame, rim, ball.xyxy if len(ball) else [], boxes)
        for spot in spots:
            if any(math.hypot(c.x - spot.x, c.y - spot.y) < spot.size for c in candidates):
                continue  # the detector has it
            rx, ry = apply_h(to_ref, [[spot.x, spot.y]])[0]
            candidates.append(Candidate(index, spot.x, spot.y, float(rx), float(ry),
                                        self.config.ball.confidence, spot.size, seen=False))
        self.records.append(FrameRecord(
            index, scene, to_ref, tracked.xyxy.copy() if len(tracked) else np.empty((0, 4)),
            ids, candidates, rim, feet, net))
        self._analysis = None
        self._keep(frame)
        if self.practice is not None:
            self.practice.add(frame, index, rim)
        return self._draw_first_pass(frame, index, tracked.xyxy if len(tracked) else
                                     np.empty((0, 4)), ids, candidates, rim)

    def _rim(self, frame: np.ndarray, index: int, boxes: np.ndarray) -> np.ndarray | None:
        """The rim on this frame: a configured rim starts here, or the current one moves."""
        starting = None
        while (self.next_rim < len(self.rim_starts)
               and index >= self.rim_starts[self.next_rim][0]):
            starting = self.rim_starts[self.next_rim][1]
            self.next_rim += 1
        if starting is not None:
            return self.rim_tracker.start(frame, starting, boxes).rim
        if not self.config.rim_tracking.follow:
            return self.rim_tracker.rim
        return self.rim_tracker.update(frame, boxes).rim

    def _look_at_rim(self, frame: np.ndarray, rim: np.ndarray | None, balls: np.ndarray,
                     people: np.ndarray) -> tuple[NetLook | None, list[Spot]]:
        cfg = self.config.rim_watch
        if rim is None:
            return None, []
        covering = np.vstack([np.reshape(balls, (-1, 4)), np.reshape(people, (-1, 4))])
        return (self.watch.net(frame, rim, covering) if cfg.net else None,
                self.watch.balls(frame, rim, people) if cfg.ball else [])

    def table(self) -> list[dict]:
        """One row per scene, and the total."""
        fps = self.info.fps
        shots = self.analysis().shots
        rows = []
        for scene in sorted({r.scene for r in self.records}):
            frames = [r for r in self.records if r.scene == scene]
            mine = [s for s in shots if s.scene == scene]
            rows.append({
                "scene": scene + 1,
                "from_s": round(frames[0].frame / fps, 2),
                "to_s": round(frames[-1].frame / fps, 2),
                "rim": "yes" if any(r.rim is not None for r in frames) else "no",
                "shots": len(mine),
                **{result: sum(s.result == result for s in mine)
                   for result in (MADE, MISSED, UNCLEAR)},
            })
        if len(rows) > 1:
            rows.append({"scene": "all", "from_s": rows[0]["from_s"], "to_s": rows[-1]["to_s"],
                         "rim": "", "shots": len(shots),
                         **{result: sum(s.result == result for s in shots)
                            for result in (MADE, MISSED, UNCLEAR)}})
        return rows

    def summary(self) -> dict:
        analysis = self.analysis()
        fps = self.info.fps
        shots = analysis.shots
        totals = score_at(shots, self.records[-1].frame if self.records else 0)
        cuts = [r.frame for r, prev in zip(self.records[1:], self.records, strict=False)
                if r.scene != prev.scene]
        scenes = sorted({r.scene for r in self.records})
        with_rim = sorted({r.scene for r in self.records if r.rim is not None})
        model = self.config.model
        return {
            "model": {"backend": model.backend, "weights": model.weights,
                      "imgsz": model.imgsz, "classes": model.classes,
                      "device": self.segmenter.device},
            "scenes": {"count": len(scenes), "cuts_at_s": [round(c / fps, 2) for c in cuts],
                       "with_rim": [s + 1 for s in with_rim]},
            "ball": {
                "frames": len(self.records),
                "on_path": len(analysis.ball),
                "loose_near_rim": analysis.loose,
                "candidates": analysis.raw,
                "dropped_feet": sum(r.feet for r in self.records),
                "dropped_static": analysis.static,
            },
            "totals": {**totals, "made_pct": percentage(totals[MADE], totals[MISSED]),
                       "made_pct_of": "made / (made + missed); unclear shots left out"},
            "shots": [self._shot_row(s) for s in shots],
            "render": "second pass with the shots" if self._second_pass_possible()
            else "first pass only (frames not kept)",
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        output_dir = Path(output_dir)
        rows = self.shot_rows()
        path = output_dir / f"{stem}_shots.csv"
        if rows:
            write_table(path, rows)
        else:  # no shots: the header alone
            columns = [*SHOT_COLUMNS, *(PRACTICE_COLUMNS if self.practice is not None else ())]
            path.write_text(",".join(columns) + "\n", encoding="utf-8", newline="\n")
        extras = {"shots": path}
        extras["frames"] = write_table(output_dir / f"{stem}_frames.csv", self.frame_rows())
        chart = output_dir / f"{stem}_chart.png"
        if not cv2.imwrite(str(chart), self.render_chart()):
            raise OSError(f"Could not write {chart}")
        extras["chart"] = chart
        video = output_dir / f"{stem}_annotated.mp4"
        # The kept frames are let go once the video is drawn: the pictures come first.
        pictures = {} if self.config.page is None else self.shot_pictures(video)
        if self._second_pass_possible():
            self.render_video(video)
        if self.config.page is not None:
            extras["logbook"] = self._logbook(output_dir / f"{stem}_logbook.html", video, pictures)
        if self.practice is not None:
            written = self.practice.finish(output_dir / f"{stem}_practice.html",
                                           self.practice_data())
            extras["practice"] = written["page"]
            if "video" in written:
                extras["practice video"] = written["video"]
        return extras

    # -- the shooting practice ---------------------------------------------------------------

    def _net_rules(self) -> NetRules:
        """The net at rest for half a second before the ball; then what it does after it."""
        return NetRules(self.config.rim_watch.net_moved, *map(self._frames, (0.5, 0.13, 0.8)))

    def _people(self) -> dict[int, dict[int, np.ndarray]]:
        return {r.frame: dict(zip(r.ids, r.people, strict=True)) for r in self.records}

    def practice_data(self) -> dict:
        nets = {r.frame: r.net for r in self.records if r.net is not None}
        rim = next((r.rim for r in self.records if r.rim is not None), None)
        return self.practice.page_data(
            self.analysis().shots, self.court, self.config.shots.rules(self.info.fps),
            self._net_rules(), nets, self._people(), rim, self.records[-1].frame + 1,
            self._frames(FEET_S))

    # -- the shot log --------------------------------------------------------------------

    def shot_pictures(self, video: Path) -> dict[int, list[tuple[str, bytes]]]:
        """Per shot number: the rim close up as the ball meets its height, the release (when it
        was seen) and the whole flight. From the kept frames, or else from the first-pass
        ``video``."""
        kept = self._second_pass_possible()
        if not kept and not video.is_file():
            return {}
        rules = self.config.shots.rules(self.info.fps)

        def look(frame: int, scene: int) -> tuple[np.ndarray, FrameRecord]:
            place, record = min(  # the nearest one: a live source skips frames
                ((k, r) for k, r in enumerate(self.records)
                 if r.scene == scene and r.rim is not None),
                key=lambda item: abs(item[1].frame - frame))
            image = cv2.imdecode(np.frombuffer(self.jpegs[place], np.uint8),
                                 cv2.IMREAD_COLOR) if kept else read_frame(video, record.frame)
            return image, record

        pictures = {}
        for shot in self.analysis().shots:
            colour = RESULT_BGR[shot.result]
            image, record = look(moment(shot), shot.scene)
            mine = [("At the rim" if shot.cross_u is not None else "Nearest to the rim",
                     photo(close_up(image, record.rim, shot, colour, rules)))]
            if shot.release is not None:
                image, record = look(shot.release.frame, shot.scene)
                for box, player in zip(record.people, record.ids, strict=True):
                    if player == shot.shooter:
                        cv2.rectangle(image, tuple(int(v) for v in box[:2]),
                                      tuple(int(v) for v in box[2:]), SHOOTER_BGR, 3, cv2.LINE_AA)
                draw_flight(image, record.rim, shot, RIM_BGR, rules, until=shot.release.frame)
                mine.append(("Release", photo(image)))
            image, record = look(shot.decided, shot.scene)
            draw_flight(image, record.rim, shot, colour, rules)
            mine.append(("Whole flight", photo(image)))
            pictures[shot.number] = mine
        return pictures

    def _logbook(self, out: Path, video: Path,
                 pictures: dict[int, list[tuple[str, bytes]]]) -> Path:
        analysis, fps = self.analysis(), self.info.fps
        records = entries(analysis.shots, self.config.shots.rules(fps), fps,
                          scenes=len({r.scene for r in self.records}) > 1, pictures=pictures)
        curve = height_curve(list(analysis.observations.values()), fps,
                             self._frames(self.config.linking.max_gap_s))
        runs = [list(run) for missing, run in groupby(self.records, lambda r: r.rim is None)
                if missing]
        no_rim = [(run[0].frame / fps, (run[-1].frame + 1) / fps) for run in runs]
        seconds = (self.records[-1].frame + 1) / fps
        return write_page(out, self.config.page, video, seconds, records, curve, no_rim)

    # -- analysis ------------------------------------------------------------------------

    def analysis(self) -> Analysis:
        if self._analysis is None:
            self._analysis = self._analyse()
        return self._analysis

    def _frames(self, seconds: float) -> int:
        return max(1, round(seconds * self.info.fps))

    def _analyse(self) -> Analysis:
        cfg, link = self.config, self.config.linking
        px = self.px
        rules = cfg.shots.rules(self.info.fps)
        net_rules = self._net_rules()
        ball: dict[int, BallPoint] = {}
        observations: dict[int, Observation] = {}
        shots: list[Shot] = []
        static_total = loose = 0
        raw = sum(len(r.candidates) for r in self.records)
        offset = 0
        for scene in sorted({r.scene for r in self.records}):
            records = [r for r in self.records if r.scene == scene]
            flat = [c for r in records for c in r.candidates]
            static = static_candidates(flat, cfg.ball.static_radius_px * px,
                                       cfg.ball.static_frames,
                                       self._frames(cfg.ball.static_window_s))
            static_total += int(static.sum())
            kept = {id(c) for c, s in zip(flat, static, strict=True) if not s}
            per_frame = [[c for c in r.candidates if id(c) in kept
                          and not self._in_front(c, r.rim, rules)] for r in records]
            tracklets = link_tracklets(per_frame, max_gap=self._frames(link.max_gap_s),
                                       gate_px=link.gate_px * px, gate_speed=link.gate_speed,
                                       start_gate=link.start_gate_px * px)
            chosen = choose_ball(tracklets, min_points=link.min_points,
                                 min_extent=link.min_extent_px * px, max_inside=link.max_inside)
            for point in chosen.values():
                point.tracklet += offset
            offset += len(tracklets)
            ball.update(chosen)

            points = []
            for record, mine in zip(records, per_frame, strict=True):
                if record.rim is None:
                    continue
                width = float(np.hypot(*(record.rim[1] - record.rim[0])))
                point = chosen.get(record.frame)
                if point is not None:
                    u, v = rim_units(point.x, point.y, record.rim)
                    points.append(Observation(record.frame, point.x, point.y, u, v, True,
                                              inside_box(point.x, point.y, record.people),
                                              point.seen, point.size / width))
                    continue
                near = []  # loose detections close to the rim: the ball in and under the net
                for c in mine:
                    u, v = rim_units(c.x, c.y, record.rim)
                    if (not c.in_person and -rules.near - 0.5 <= u <= 1.5 + rules.near
                            and -rules.approach <= v <= rules.below):
                        near.append((c.conf, Observation(record.frame, c.x, c.y, u, v, False,
                                                         seen=c.seen,
                                                         size=c.size / width)))
                if near:
                    points.append(max(near, key=lambda item: item[0])[1])
                    loose += 1
            observations.update({p.frame: p for p in points})
            found = find_shots(points, rules, scene)
            by_frame = {r.frame: r for r in records}
            nets = {r.frame: r.net for r in records if r.net is not None}
            for shot in found:
                passed = shot.decided if shot.cross_frame is None else shot.cross_frame
                settle(shot, net_change(nets, shot.arrival, passed, net_rules), net_rules)
            found = [shot for shot in found if at_the_rim(shot, cfg.shots.largest_ball)]
            found = join_attempts(found, self._frames(cfg.shots.again_s))
            for shot in found:
                self._attach(shot, by_frame)
            shots.extend(found)
        for number, shot in enumerate(shots, start=1):
            shot.number = number
        shot_of = {p.frame: s.number for s in shots for p in s.points}
        return Analysis(ball, observations, shots, static_total, raw, loose, shot_of)

    def _in_front(self, c: Candidate, rim: np.ndarray | None, rules: ShotRules) -> bool:
        """A ball that crosses the rim's place in the picture but is far too large to be there."""
        if rim is None or c.size <= self.config.shots.largest_ball * np.hypot(*(rim[1] - rim[0])):
            return False
        u, v = rim_units(c.x, c.y, rim)
        return -rules.near <= u <= 1 + rules.near and -rules.approach <= v <= rules.below

    def _attach(self, shot: Shot, by_frame: dict[int, FrameRecord]) -> None:
        """The shooter (nearest person at the release) and the crossing in the image."""
        if shot.release is not None:
            record, release = by_frame[shot.release.frame], shot.release
            pixels = 0.0 if record.rim is None else \
                release.size * float(np.hypot(*(record.rim[1] - record.rim[0])))
            able = fits_hands(pixels, record.people, self.config.players.ball_share)
            player, distance, height = nearest_person(
                release.x, release.y, record.people[able],
                [i for i, yes in zip(record.ids, able, strict=True) if yes])
            if player is not None and distance <= self.config.players.reach * height:
                shot.shooter, shot.thrown = player, release.frame
        if shot.shooter is None and self.config.players.trace_back_s > 0:
            self._trace_back(shot, by_frame)
        if shot.cross_u is not None and shot.cross_frame is not None:
            frames = [f for f, r in by_frame.items() if r.rim is not None]
            nearest = min(frames, key=lambda f: abs(f - shot.cross_frame))
            shot.cross_xy = from_rim_units(shot.cross_u, 0.0, by_frame[nearest].rim)

    def _trace_back(self, shot: Shot, by_frame: dict[int, FrameRecord]) -> None:
        """The shooter of a ball that was first seen in the air."""
        cfg = self.config.players
        flight = [p for p in shot.points if p.frame <= shot.arrival]
        sizes = [p.size for p in flight if p.seen]
        rim = by_frame[shot.arrival].rim
        if not sizes or rim is None:
            return
        width = float(np.hypot(*(rim[1] - rim[0])))
        frames = self._frames(cfg.trace_back_s)
        people = {f: dict(zip(by_frame[f].ids, by_frame[f].people, strict=True))
                  for f in range(flight[0].frame - frames, flight[0].frame + 1) if f in by_frame}
        found = trace_back(flight, people, float(np.median(sizes)) * width, frames,
                           cfg.ball_share, error=0.15 * width)
        if found is not None:
            shot.thrown, shot.shooter = found

    def _shot_row(self, shot: Shot) -> dict:
        fps = self.info.fps
        release = shot.release
        return {
            "shot": shot.number,
            "scene": shot.scene + 1,
            "time_s": round(shot.arrival / fps, 2),
            "result": shot.result,
            "reason": shot.reason,
            "cross_u": None if shot.cross_u is None else round(shot.cross_u, 2),
            "decided_s": round(shot.decided / fps, 2),
            "release_s": None if release is None else round(release.frame / fps, 2),
            "release_x": None if release is None else round(release.x),
            "release_y": None if release is None else round(release.y),
            "shooter": shot.shooter,
        }

    def shot_rows(self) -> list[dict]:
        """One row per shot (``<stem>_shots.csv``)."""
        shots = self.analysis().shots
        rows = [self._shot_row(s) for s in shots]
        if self.practice is not None:
            people, rules = self._people(), self.config.shots.rules(self.info.fps)
            for row, shot in zip(rows, shots, strict=True):
                _, place = floor_place(shot, self.court, people, self._frames(FEET_S))
                x, y = place or (None, None)
                row.update(zip(PRACTICE_COLUMNS, (
                    None if x is None else round(x, 1), None if y is None else round(y, 1),
                    None if place is None else round(self.court.distance(place), 1),
                    None if shot.net is None else round(shot.net, 2),
                    "; ".join(doubts(shot, rules, self.info.fps, self.config.rim_watch.net_moved)),
                ), strict=True))
        return rows

    def frame_rows(self) -> list[dict]:
        """One row per processed frame: the ball, the rim and the score so far."""
        analysis = self.analysis()
        rows = []
        for r in self.records:
            o = analysis.observations.get(r.frame)
            point = analysis.ball.get(r.frame)
            status = "path" if point is not None else "near rim" if o is not None else "none"
            x = point.x if point is not None else o.x if o is not None else None
            y = point.y if point is not None else o.y if o is not None else None
            score = score_at(analysis.shots, r.frame)
            rows.append({
                "time_s": round(r.frame / self.info.fps, 3),
                "frame": r.frame,
                "scene": r.scene + 1,
                "ball": status,
                "x": None if x is None else round(x, 1),
                "y": None if y is None else round(y, 1),
                "rim_x1": None if r.rim is None else round(float(r.rim[0, 0]), 1),
                "rim_y1": None if r.rim is None else round(float(r.rim[0, 1]), 1),
                "rim_x2": None if r.rim is None else round(float(r.rim[1, 0]), 1),
                "rim_y2": None if r.rim is None else round(float(r.rim[1, 1]), 1),
                "shot": analysis.shot_of.get(r.frame),
                **{key: score[key] for key in ("made", "missed", "unclear")},
            })
        return rows

    # -- drawing -------------------------------------------------------------------------

    def _keep(self, frame: np.ndarray) -> None:
        if not self.config.render.second_pass or self.buffer_full:
            return
        if len(self.jpegs) >= self.config.render.buffer_frames:
            self.buffer_full, self.jpegs = True, []
            return
        ok, data = cv2.imencode(".jpg", frame,
                                [cv2.IMWRITE_JPEG_QUALITY, self.config.render.jpeg_quality])
        self.jpegs.append(data.tobytes() if ok else b"")

    def _second_pass_possible(self) -> bool:
        return (self.config.render.second_pass and not self.buffer_full
                and len(self.jpegs) == len(self.records))

    def _draw_people(self, scene: np.ndarray, boxes: np.ndarray, ids: list[int],
                     highlight: int | None = None) -> None:
        scale = text_scale(scene) * 0.75
        for (x1, y1, x2, y2), pid in zip(boxes, ids, strict=True):
            mine = pid == highlight
            colour = SHOOTER_BGR if mine else PERSON_BGR
            cv2.rectangle(scene, (int(x1), int(y1)), (int(x2), int(y2)), colour,
                          3 if mine else 1, cv2.LINE_AA)
            label = f"#{pid} shooter" if mine else f"#{pid}"
            cv2.putText(scene, label, (int(x1), int(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, BLACK, 3, cv2.LINE_AA)
            cv2.putText(scene, label, (int(x1), int(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, colour if mine else WHITE, 1, cv2.LINE_AA)

    def _draw_rim(self, scene: np.ndarray, rim: np.ndarray | None,
                  colour: tuple[int, int, int] = RIM_BGR) -> None:
        if rim is None:
            return
        a, b = (tuple(int(round(v)) for v in point) for point in rim)
        thickness = max(2, round(3 * self.px))
        cv2.line(scene, a, b, BLACK, thickness + 2, cv2.LINE_AA)
        cv2.line(scene, a, b, colour, thickness, cv2.LINE_AA)

    def _draw_first_pass(self, frame: np.ndarray, index: int, boxes: np.ndarray,
                         ids: list[int], candidates: list[Candidate],
                         rim: np.ndarray | None) -> np.ndarray:
        """While the video is read: players, the rim and every ball candidate."""
        scene = frame.copy()
        self._draw_people(scene, boxes, ids)
        self._draw_rim(scene, rim)
        radius = max(8, round(14 * self.px))
        for c in candidates:
            cv2.circle(scene, (round(c.x), round(c.y)), radius, BALL_BGR, 2, cv2.LINE_AA)
        draw_panel(scene, [["ball candidates", len(candidates)],
                           ["rim", "yes" if rim is not None else "none"]],
                   title=f"Shots  t = {index / self.info.fps:.1f} s (judged after the run)")
        return scene

    def render_video(self, path: Path) -> None:
        """Second pass: the kept frames with the ball, the shots and the running score."""
        previous = -1
        with VideoWriter(path, fps=self.info.fps) as writer:
            for record, data in zip(self.records, self.jpegs, strict=True):
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                scene = self.render_frame(frame, record)
                for _ in range(record.frame - previous):  # repeat over skipped frames (live)
                    writer.write(scene)
                previous = record.frame
        self.jpegs = []

    def render_frame(self, frame: np.ndarray, record: FrameRecord) -> np.ndarray:
        analysis = self.analysis()
        fps = self.info.fps
        now = record.frame
        hold = self.config.render.result_s * fps
        scene = frame.copy()
        current = None
        for shot in analysis.shots:
            if shot.scene != record.scene or not shot.points:
                continue
            if shot.points[0].frame <= now <= shot.decided + hold:
                current = shot
        decided = current is not None and now >= current.decided
        rim_colour = RESULT_BGR[current.result] if decided else RIM_BGR
        self._draw_people(scene, record.people, record.ids,
                          current.shooter if current is not None else None)
        self._draw_rim(scene, record.rim, rim_colour)
        if current is not None:
            colour = RESULT_BGR[current.result] if decided else WHITE

            def place(p: Observation) -> tuple[float, float]:
                """Where an earlier point is now: its rim units on this frame's rim (the
                camera may have moved since)."""
                return (p.x, p.y) if record.rim is None else from_rim_units(p.u, p.v,
                                                                            record.rim)

            line = np.rint([place(p) for p in current.points if p.frame <= now]
                           ).astype(np.int32).reshape(-1, 2)
            if len(line) >= 2:
                thickness = max(2, round(2 * self.px))
                cv2.polylines(scene, [line], False, BLACK, thickness + 2, cv2.LINE_AA)
                cv2.polylines(scene, [line], False, colour, thickness, cv2.LINE_AA)
            if current.release is not None and current.release.frame <= now:
                rx, ry = place(current.release)
                cv2.circle(scene, (round(rx), round(ry)), max(6, round(8 * self.px)),
                           SHOOTER_BGR, -1, cv2.LINE_AA)
            if decided:
                if current.cross_u is not None:
                    cx, cy = (current.cross_xy if record.rim is None else
                              from_rim_units(current.cross_u, 0.0, record.rim))
                    cv2.drawMarker(scene, (round(cx), round(cy)), colour,
                                   cv2.MARKER_TILTED_CROSS, max(14, round(20 * self.px)), 3,
                                   cv2.LINE_AA)
                anchor = record.rim.mean(axis=0) if record.rim is not None else \
                    np.array([scene.shape[1] / 2, scene.shape[0] / 4])
                draw_tag(scene, f"{current.result.upper()}  #{current.number}",
                         (round(anchor[0]), round(anchor[1] - 70 * self.px)), color=colour,
                         scale=text_scale(scene) * 1.4)
        point = analysis.observations.get(now)
        ball = analysis.ball.get(now)
        if ball is not None or point is not None:
            x, y = (ball.x, ball.y) if ball is not None else (point.x, point.y)
            radius = max(10, round(16 * self.px))
            cv2.circle(scene, (round(x), round(y)), radius, BLACK, 4, cv2.LINE_AA)
            cv2.circle(scene, (round(x), round(y)), radius, BALL_BGR, 2, cv2.LINE_AA)
        score = score_at(analysis.shots, now)
        pct = whole_percentage(score[MADE], score[MISSED])
        rows = [["made", score[MADE]], ["missed", score[MISSED]]]
        if score[UNCLEAR]:
            rows.append(["unclear", score[UNCLEAR]])
        rows.append(["made %", "-" if pct is None else pct])
        if record.rim is None:
            rows.append(["rim", "none in this scene"])
        draw_panel(scene, rows, title=f"Shots {score['shots']}   t = {now / fps:.1f} s")
        return scene

    def render_chart(self) -> np.ndarray:
        """The shot chart: one panel per scene, over the scene's first frame: each shot's
        flight, its release point (filled; hollow where the release was not seen: the first
        point seen instead), coloured by result. The flights are drawn relative to the rim
        (their rim units placed on the scene's first rim), as the shots are judged, so a
        moving camera does not bend them; points are joined by straight lines across gaps."""
        analysis = self.analysis()
        fps = self.info.fps
        panels = []
        for scene_number, background in sorted(self.scene_frames.items()):
            records = {r.frame: r for r in self.records if r.scene == scene_number}
            shots = [s for s in analysis.shots if s.scene == scene_number]
            first_rim = next((r for r in records.values() if r.rim is not None), None)
            flights = [(s, np.array([from_rim_units(p.u, p.v, first_rim.rim) for p in s.points],
                                    dtype=float).reshape(-1, 2)) for s in shots]
            pts = np.vstack([p for _, p in flights if len(p)]) if any(
                len(p) for _, p in flights) else np.empty((0, 2))
            h, w = background.shape[:2]
            margin = 24
            left = int(max(0, -(pts[:, 0].min() - margin))) if len(pts) else 0
            top = int(max(0, -(pts[:, 1].min() - margin))) if len(pts) else 0
            right = int(max(0, pts[:, 0].max() + margin - w)) if len(pts) else 0
            bottom = int(max(0, pts[:, 1].max() + margin - h)) if len(pts) else 0
            canvas = cv2.copyMakeBorder(background, top, bottom, left, right,
                                        cv2.BORDER_CONSTANT, value=(60, 60, 60))
            canvas = cv2.addWeighted(canvas, 0.6, np.full_like(canvas, 255), 0.4, 0)
            if first_rim is not None:
                ends = first_rim.rim + [left, top]
                a, b = (tuple(int(round(v)) for v in p) for p in ends)
                cv2.line(canvas, a, b, BLACK, 6, cv2.LINE_AA)
                cv2.line(canvas, a, b, RIM_BGR, 4, cv2.LINE_AA)
            for shot, points in flights:
                if not len(points):
                    continue
                colour = RESULT_BGR[shot.result]
                line = np.rint(points + [left, top]).astype(np.int32)
                if len(line) >= 2:
                    cv2.polylines(canvas, [line], False, BLACK, 4, cv2.LINE_AA)
                    cv2.polylines(canvas, [line], False, colour, 2, cv2.LINE_AA)
                sx, sy = (int(v) for v in line[0])
                if shot.release is not None:
                    cv2.circle(canvas, (sx, sy), 12, BLACK, -1, cv2.LINE_AA)
                    cv2.circle(canvas, (sx, sy), 10, colour, -1, cv2.LINE_AA)
                else:
                    cv2.circle(canvas, (sx, sy), 11, BLACK, 4, cv2.LINE_AA)
                    cv2.circle(canvas, (sx, sy), 11, colour, 2, cv2.LINE_AA)
                draw_tag(canvas, str(shot.number), (sx + 22, sy - 18), color=colour, scale=0.6)
            rows = []
            for shot in shots:
                row = self._shot_row(shot)
                rows.append([str(shot.number), f"{row['time_s']:.1f}", shot.result,
                             "-" if shot.shooter is None else f"#{shot.shooter}",
                             "seen" if shot.release is not None else "not seen"])
            frames = sorted(records)
            legend = table_strip(
                rows, canvas.shape[1],
                title=f"Scene {scene_number + 1}: {frames[0] / fps:.1f}-{frames[-1] / fps:.1f} s,"
                      f" {len(shots)} shot{'' if len(shots) == 1 else 's'}"
                      + ("" if first_rim is not None else " (no rim)"),
                header=["shot", "at rim s", "result", "shooter", "release"])
            panels.append(np.vstack([canvas, legend]))
        if not panels:
            return np.zeros((self.info.height, self.info.width, 3), np.uint8)
        return grid(panels, columns=2, max_width=2560)


def inside_box(x: float, y: float, boxes: np.ndarray) -> bool:
    """True if ``(x, y)`` lies inside any of the ``(N, 4)`` boxes."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return bool(np.any((boxes[:, 0] <= x) & (x <= boxes[:, 2])
                       & (boxes[:, 1] <= y) & (y <= boxes[:, 3])))


# Copied from projects/ball-trajectory/pipeline.py (table_strip, grid).
def table_strip(rows: list[list[str]], width: int, *, title: str, header: list[str],
                ) -> np.ndarray:
    """A strip ``width`` pixels wide holding a ``core.annotate.draw_panel`` table, to put
    under a picture instead of over it."""
    background = (60, 60, 60)
    page = np.full((720, max(width, 400), 3), background, np.uint8)
    draw_panel(page, rows, title=title, header=header, opacity=1.0)
    used = np.argwhere(np.any(page != background, axis=2))
    height = int(used[:, 0].max()) + 12 if len(used) else 12
    strip = page[:height, :width]
    if strip.shape[1] < width:
        strip = cv2.copyMakeBorder(strip, 0, 0, 0, width - strip.shape[1],
                                   cv2.BORDER_CONSTANT, value=background)
    return strip


def grid(images: list[np.ndarray], *, columns: int, max_width: int) -> np.ndarray:
    """Images side by side, ``columns`` per row, scaled to one width; white padding."""
    width = min(image.shape[1] for image in images)
    scaled = [image if image.shape[1] == width else
              cv2.resize(image, (width, round(image.shape[0] * width / image.shape[1])),
                         interpolation=cv2.INTER_AREA) for image in images]
    rows = []
    for k in range(0, len(scaled), columns):
        row = scaled[k:k + columns]
        height = max(image.shape[0] for image in row)
        cells = [cv2.copyMakeBorder(image, 0, height - image.shape[0], 0, 0,
                                    cv2.BORDER_CONSTANT, value=(255, 255, 255)) for image in row]
        line = np.hstack(cells)
        if rows and line.shape[1] < rows[0].shape[1]:
            line = cv2.copyMakeBorder(line, 0, 0, 0, rows[0].shape[1] - line.shape[1],
                                      cv2.BORDER_CONSTANT, value=(255, 255, 255))
        rows.append(line)
    image = np.vstack(rows)
    if image.shape[1] > max_width:
        factor = max_width / image.shape[1]
        image = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    return image
