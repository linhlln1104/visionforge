"""Soccer with a camera that stands still and sees the whole pitch: who was where, in metres.

The general pipeline (``pipeline.py``) works in the picture, because its camera turns and zooms.
Here the pitch is measured once from its painted lines (``pitch.py``), so people are followed on the
ground, the kits are told instead of learned, and at the end the pieces of every player are put
together (``squad.py``). A config with a ``pitch:`` section selects this pipeline.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import supervision as sv
import yaml
from logic import (
    OTHER,
    TEAM_A,
    TEAM_B,
    TEAM_NAMES,
    KitSheet,
    PositionMap,
    TeamAssigner,
    bgr_to_hex,
    colour_feature,
    colour_name,
    feature_to_lab,
    kit_pixels,
    lab_to_bgr,
    tint,
)
from pipeline import DEFAULT_A_BGR, DEFAULT_B_BGR, TeamTrackingConfig, TeamTrackingPipeline
from pitch import Pitch, PitchConfig, lines
from pitch_page import PitchPage, PitchRecorder
from pydantic import Field, field_validator
from squad import Feet, PitchTracker, Stretch, crossings, doubles, kind_of, players, stretches

from core.annotate import BLACK, WHITE, draw_panel, draw_tag
from core.config import StrictModel, load_config
from core.models import Segmenter
from core.video import VideoInfo

KINDS = ("A", "B", "keeper A", "keeper B", "official")
PLAN = 10
"""Pixels per metre of the plans in the positions picture."""


class KitsConfig(StrictModel):
    """The shirts of this match. One kit can need several colours, for sun and shade."""

    colours: dict[str, list[str]]
    """``A``, ``B``, ``keeper A``, ``keeper B``, ``official``: lists of ``"#rrggbb"``. The page
    shows the measured colour of every person, to be copied from."""
    names: dict[Literal["A", "B"], str] = {}
    """What the page calls the teams; without, the name of the first colour."""
    limit: float = Field(30.0, gt=0)
    """A shirt further than this (Lab units) from every colour belongs to nobody on the list."""

    @field_validator("colours")
    @classmethod
    def _complete(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        if unknown := sorted(set(value) - set(KINDS)):
            raise ValueError(f"kits.colours: unknown {unknown}; the kinds are {list(KINDS)}")
        if not value.get("A") or not value.get("B"):
            raise ValueError("kits.colours: teams A and B need a colour each")
        for colour in (c for colours in value.values() for c in colours):
            if len(colour) != 7 or colour[0] != "#" \
                    or set(colour[1:].lower()) - set("0123456789abcdef"):
                raise ValueError(f'kits.colours: expected "#rrggbb", got {colour!r}')
        return value


class FollowConfig(StrictModel):
    """How detections become players (see ``squad.py``)."""

    people: dict[str, int] = Field(default_factory=lambda: {
        "A": 10, "B": 10, "keeper A": 1, "keeper B": 1, "official": 3})
    """How many people of a kind there are at most; what is left over is put aside."""
    start: float = Field(0.4, gt=0, le=1)
    """A new person needs at least this confidence; one already followed does not."""
    keep_seconds: float = Field(1.0, gt=0)
    """Somebody who is not found is carried on for this long before their number ends."""
    least_seconds: float = Field(0.4, ge=0)
    """Shorter stretches are dropped."""
    sure: float = Field(8.0, gt=0)
    """Stretches are joined within this price without a question; a dearer join is asked about."""
    limit: float = Field(40.0, gt=0)
    """The dearest join that is made at all."""


class SoccerConfig(TeamTrackingConfig):
    """``config-soccer.yaml``: the general settings, the pitch, the kits and the people."""

    pitch: PitchConfig
    kits: KitsConfig
    follow: FollowConfig = Field(default_factory=FollowConfig)
    page: PitchPage | None = None  # type: ignore[assignment]
    """Also write the match page, ``<stem>_pitch.html`` (``pitch_page.py``)."""


def read_config(path: Path, overrides: Mapping[str, Any] | None = None) -> TeamTrackingConfig:
    """The config of either pipeline: a ``pitch:`` section means :class:`SoccerConfig`."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    schema = SoccerConfig if isinstance(raw, dict) and "pitch" in raw else TeamTrackingConfig
    return load_config(path, schema, overrides)


def build_pipeline(config: TeamTrackingConfig, segmenter: Segmenter | None = None
                   ) -> TeamTrackingPipeline:
    kind = SoccerPipeline if isinstance(config, SoccerConfig) else TeamTrackingPipeline
    return kind(config, segmenter)  # type: ignore[arg-type]


class SoccerPipeline(TeamTrackingPipeline):
    """Implements ``core.runner.FramePipeline``. Players exist only at the end, in ``finish``; the
    video shows the numbers of the tracker."""

    config: SoccerConfig

    def start(self, info: VideoInfo) -> None:
        config = self.config
        self.info = info
        self.pitch = Pitch(config.pitch, info.width, info.height)
        self.sheet = KitSheet([(kind, colour) for kind in KINDS
                               for colour in config.kits.colours.get(kind, [])],
                              config.teams.lightness_weight, config.kits.limit)
        self.feet = Feet(info.width, info.height)
        self.tracker = PitchTracker(info.fps, start=config.follow.start,
                                    keep=config.follow.keep_seconds)
        self.assigner = TeamAssigner(1, sheet=self.sheet,
                                     switch_window=round(config.teams.switch_seconds * info.fps))
        self.colours = (DEFAULT_A_BGR, DEFAULT_B_BGR)
        self.colours = self._team_colours()
        self.annotator = self._make_annotator()
        self.frames = 0
        self.in_view: list[tuple[int, int, int]] = []
        self.rows: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray | None]] = []
        """``(frame, track, box, place in metres, shirt colour)``."""
        self.recorder = PitchRecorder(config.page, info) if config.page else None
        self._found: tuple[list[Stretch], list[list[int]], list[tuple[int, int, float]]] | None \
            = None

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        people, colours, floor, spread = self._on_pitch(frame)
        ids = self.tracker.update(index, floor, spread, people.confidence, colours)
        known = [k for k, number in enumerate(ids) if number >= 0]
        people = people[known]
        people.tracker_id = np.array([ids[k] for k in known], dtype=int)
        colours = [colours[k] for k in known]
        teams = self.assigner.observe(index, people.tracker_id.tolist(), colours)
        self.rows += [(index, int(track), box, floor[k], colour) for track, box, k, colour
                      in zip(people.tracker_id, people.xyxy.astype(float), known, colours,
                             strict=True)]
        self._found = None
        self.frames = index + 1
        if self.recorder:
            self.recorder.add(frame, index, people)
        self.in_view.append(tuple(teams.count(code)  # type: ignore[arg-type]
                                  for code in (TEAM_A, TEAM_B, OTHER)))
        labels = [f"#{track}" for track in people.tracker_id]
        scene = self.annotator.draw(frame, people, labels, color_index=teams)
        self._draw_panel(scene, self.in_view[-1], index)
        return scene

    def _on_pitch(self, frame: np.ndarray
                  ) -> tuple[sv.Detections, list[np.ndarray | None], np.ndarray, np.ndarray]:
        """The people on the pitch, once each, with shirt colour, place and how exact it is."""
        teams = self.config.teams
        people = self.segmenter.predict(frame)
        colours = [colour_feature(
            kit_pixels(frame, None if people.mask is None else people.mask[k], people.xyxy[k],
                       teams.band),
            drop_green=teams.drop_green, lightness_weight=teams.lightness_weight,
            min_pixels=teams.min_pixels) for k in range(len(people))]
        if not self.config.annotation.show_masks:
            people.mask = None  # a mask per person of a picture this wide is slow to copy
        once = np.flatnonzero(doubles(people.xyxy, people.confidence, colours)) if len(people) \
            else np.empty(0, dtype=int)
        points, sigma = self.feet(people.xyxy[once])
        floor = self.pitch.place(points)
        on = self.pitch.on(floor)
        keep = once[on]
        return (people[keep], [colours[k] for k in keep], floor[on],
                self.pitch.spread(points[on], sigma[on]))

    # -- results ---------------------------------------------------------------------------

    def _players(self) -> tuple[list[Stretch], list[list[int]], list[tuple[int, int, float]]]:
        """``(stretches, chains, joins)`` of the frames so far."""
        if self._found is None:
            follow, fps = self.config.follow, self.info.fps

            def kind(team: int, colours: list[np.ndarray]) -> str:
                if team in (TEAM_A, TEAM_B):
                    return TEAM_NAMES[team]
                said = self.sheet.kind(colours) if colours else ""
                return "" if said in ("A", "B") else said

            rows = [(frame, track, self.assigner.team_at(track, frame), box, floor, colour)
                    for frame, track, box, floor, colour in self.rows]
            pieces = stretches(rows, fps, self.pitch.grain, follow.least_seconds, kind)
            chains, joins = players(pieces, fps, follow.people, follow.sure, follow.limit)
            self._found = pieces, chains, joins
        return self._found

    def _people(self) -> list[tuple[str, list[int]]]:  # type: ignore[override]
        """``(kind, chain)`` of everybody, the kinds in order and the longest followed first.
        Those over the number in ``follow.people`` get the kind ``""``: somebody found twice, or
        a stranger at the edge."""
        pieces, chains, _ = self._players()
        seen = {id(chain): sum(len(pieces[k].frames) for k in chain) for chain in chains}
        found: list[tuple[str, list[int]]] = []
        spare: list[tuple[str, list[int]]] = []
        for kind in KINDS:
            own = sorted((c for c in chains if kind_of([pieces[k] for k in c]) == kind),
                         key=lambda c: -seen[id(c)])
            most = self.config.follow.people.get(kind, len(own))
            found += [(kind, chain) for chain in own[:most]]
            spare += [("", chain) for chain in own[most:]]
        nobody = [("", c) for c in chains if kind_of([pieces[k] for k in c]) == ""]
        return found + spare + nobody

    def table(self) -> list[dict]:
        """One row per person."""
        pieces = self._players()[0]
        rows, count = [], dict.fromkeys(KINDS, 0)
        for kind, chain in self._people():
            if not kind:
                continue
            count[kind] += 1
            floor = np.concatenate([pieces[k].floor for k in chain])
            rows.append({"person": f"{kind} {count[kind]}", "kind": kind,
                         "seconds": round(len(floor) / self.info.fps, 2),
                         "stretches": len(chain),
                         "mean_x_m": round(float(floor[:, 0].mean()), 1),
                         "mean_y_m": round(float(floor[:, 1].mean()), 1)})
        return rows

    def summary(self) -> dict:
        pieces, chains, joins = self._players()
        people, fps = self._people(), self.info.fps
        errors = self.pitch.errors
        doubts = crossings(self.tracker.doubts, pieces, chains, fps)
        frames = max(1, len(self.in_view))
        return {
            "model": {"backend": self.config.model.backend, "weights": self.config.model.weights,
                      "confidence": self.config.model.confidence,
                      "imgsz": self.config.model.imgsz, "device": self.segmenter.device},
            "pitch": {"length_m": self.config.pitch.length, "width_m": self.config.pitch.width,
                      "marks": len(errors),
                      "median_error_m": round(float(np.median(list(errors.values()))), 2),
                      "worst_mark": max(errors, key=errors.get),  # type: ignore[arg-type]
                      "worst_error_m": max(errors.values()), "errors_m": errors},
            "people": {kind: {
                "players": len(own := [c for k, c in people if k == kind]),
                "mean_seen_at_once": round(sum(len(pieces[k].frames) for c in own for k in c)
                                           / frames, 2)} for kind in KINDS},
            "stretches": len(pieces), "joins": len(joins),
            "joins_to_check": sum(cost > self.config.follow.sure for *_, cost in joins),
            "left_over": sum(not kind for kind, _ in people),
            "close_meetings": [{"at_s": round(frame / fps, 2), "margin": margin}
                               for frame, _, _, margin in doubts],
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        files = {}
        if self.config.positions.enabled:
            files["positions"] = path = Path(output_dir) / f"{stem}_positions.png"
            if not cv2.imwrite(str(path), self.render_positions()):
                raise OSError(f"Could not write {path}")
        if self.recorder:
            pieces, chains, joins = self._players()
            kits = {}
            for name, code in (("A", TEAM_A), ("B", TEAM_B)):
                lab = feature_to_lab(self.sheet.centres[code], self.config.teams.lightness_weight)
                kits[name] = {"colour": self.config.kits.names.get(name) or colour_name(lab),
                              "hex": bgr_to_hex(lab_to_bgr(lab))}
            data = self.recorder.page_data(
                pieces, self._people(), [j for j in joins if j[2] > self.config.follow.sure],
                crossings(self.tracker.doubts, pieces, chains, self.info.fps), kits,
                self.config.pitch, self.config.teams.lightness_weight)
            written = self.recorder.finish(Path(output_dir) / f"{stem}_pitch.html", data)
            names = {"page": "match review", "video": "match review video"}
            files |= {names[key]: path for key, path in written.items()}
        return files

    def render_positions(self) -> np.ndarray:
        """Two plans of the pitch, one per team: where it was (heat) and everybody's average."""
        field, pieces = self.config.pitch, self._players()[0]
        width, height = round(field.length * PLAN), round(field.width * PLAN)
        plan = np.full((height + 40, width + 40, 3), 40, dtype=np.uint8)

        def pixel(floor: np.ndarray) -> np.ndarray:  # the far side is on top, as in the picture
            return np.c_[floor[:, 0] * PLAN + 20, height + 20 - floor[:, 1] * PLAN]

        for line in lines(field.length, field.width):
            cv2.polylines(plan, [np.round(pixel(np.array(line, dtype=float))).astype(np.int32)],
                          False, (130, 130, 130), 2, cv2.LINE_AA)
        panels = []
        for code in (TEAM_A, TEAM_B):
            own = [(kind, chain) for kind, chain in self._people()
                   if kind.endswith(TEAM_NAMES[code])]
            heat = PositionMap(plan.shape[1], plan.shape[0],
                               downscale=self.config.positions.downscale)
            for _, chain in own:
                for k in chain:
                    points = pixel(pieces[k].floor)
                    heat.add(points, [code] * len(points), weight=1 / self.info.fps)
            image = tint(plan.copy(), heat.density(code, self.config.positions.sigma * height),
                         self.colours[code])
            for kind, chain in own:
                x, y = pixel(np.concatenate([pieces[k].floor for k in chain])).mean(axis=0)
                centre = (round(float(x)), round(float(y)))
                cv2.circle(image, centre, 11, BLACK, -1, cv2.LINE_AA)
                cv2.circle(image, centre, 9, WHITE, -1, cv2.LINE_AA)
                if not kind.startswith("keeper"):
                    cv2.circle(image, centre, 6, self.colours[code], -1, cv2.LINE_AA)
            draw_panel(image, [["players", len(own)]], title=f"Team {TEAM_NAMES[code]}")
            draw_tag(image, "heat = time spent, dot = average place, white = goalkeeper",
                     (plan.shape[1] // 2, plan.shape[0] - 24), color=self.colours[code])
            panels.append(image)
        return np.hstack(panels)
