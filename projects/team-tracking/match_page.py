"""The match review: every player followed, with names, joins and marked moments.

Turned on by the ``page:`` section of the config. While the video runs, :class:`MatchRecorder`
keeps the box of everybody the tracker follows, a few pictures of them and a copy of the video. At
the end it writes ``<stem>_match.html`` (``match.html``): the video with every player, one record
per followed person, the pieces that are probably one player, the moments a person marks, and two
stretches of the clip side by side. It opens with a double click and needs no server.

A *piece* is what the summary counts as a player: one tracker number while it followed somebody of
one team. The tracker loses players in a ruck and gives them a new number, so one player is often
several pieces. :func:`suggest_joins` says which ones belong together, from where and when they end
and begin; a person decides on the page.
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from logic import OTHER, TEAM_A, TEAM_B, TEAM_NAMES, TeamModel
from pydantic import Field

from core.config import StrictModel
from core.recording import PageClip, write_page
from core.video import VideoInfo

TEMPLATE = Path(__file__).with_name("match.html")
PHOTO_WH = (99, 132)
AROUND_S = 1.0
"""The pictures of a piece are the best ones of its first and of its last second."""


class MatchPage(StrictModel):
    """The match review page (``match.html``)."""

    title: str = ""
    note: str = ""
    """Shown under the title: what the recording is, its licence. Web addresses become links."""
    tags: list[str] = Field(default_factory=lambda: ["Tackle", "Ruck", "Scrum", "Line-out",
                                                     "Pass", "Kick"])
    """Buttons for marking a moment; more can be typed on the page."""
    join_seconds: float = Field(1.5, gt=0)
    """Two pieces may be one player when the second begins within this long after the first."""
    join_heights: float = Field(0.7, gt=0)
    """... and this near to where the first ended, in body heights, camera movement removed."""
    unsure_share: float = Field(0.7, ge=0, le=1)
    """A piece whose team was seen on a smaller share of its pictures is put before the person."""
    width: int = Field(1280, ge=160)
    fps: float = Field(30.0, gt=0)
    crf: int = Field(27, ge=0, le=51)
    embed_mb: float = Field(40.0, ge=0)
    """A larger video is written next to the page instead of into it."""


@dataclass(frozen=True)
class Piece:
    """One tracker number while it followed somebody of one team."""

    track: int
    team: int
    frames: np.ndarray
    """Frame numbers on which the person was found, rising."""
    boxes: np.ndarray
    """``(N, 4)`` pixels."""

    @property
    def feet(self) -> np.ndarray:
        return np.stack([(self.boxes[:, 0] + self.boxes[:, 2]) / 2, self.boxes[:, 3]], axis=1)

    def height(self, last: bool, count: int) -> float:
        """Median box height of the first or last ``count`` pictures."""
        boxes = self.boxes[-count:] if last else self.boxes[:count]
        return float(np.median(boxes[:, 3] - boxes[:, 1]))


def camera_shift(pieces: Sequence[Piece], before: int, after: int) -> np.ndarray:
    """How far the picture moved between two frames: the median movement of the people seen on
    both. With fewer than three of them it is taken as still."""
    moves = []
    for piece in pieces:
        a, b = np.searchsorted(piece.frames, (before, after))
        if b < len(piece.frames) and piece.frames[a] == before and piece.frames[b] == after:
            moves.append(piece.feet[b] - piece.feet[a])
    return np.median(moves, axis=0) if len(moves) >= 3 else np.zeros(2)


def suggest_joins(pieces: Sequence[Piece], fps: float, seconds: float, heights: float
                  ) -> list[tuple[int, int, float, float]]:
    """Pieces that are probably one player: ``(first, second, gap in seconds, distance in body
    heights)``, in order of time.

    The second begins after the first has ended, in the same team, at most ``seconds`` later and
    ``heights`` away, at about the same size. Each end is matched with one beginning, the nearest
    first.
    """
    found = []
    count = max(1, round(fps / 2))
    for i, one in enumerate(pieces):
        for j, two in enumerate(pieces):
            gap = (two.frames[0] - one.frames[-1]) / fps
            if i == j or one.team != two.team or not 0 < gap <= seconds:
                continue
            tall, tall_after = one.height(True, count), two.height(False, count)
            if not 0.6 <= tall_after / tall <= 1.65:
                continue
            moved = (two.feet[0] - one.feet[-1]
                     - camera_shift(pieces, int(one.frames[-1]), int(two.frames[0])))
            away = float(np.linalg.norm(moved)) / ((tall + tall_after) / 2)
            if away <= heights:
                found.append((away + 0.3 * gap, i, j, float(gap), away))
    ended, begun, joins = set(), set(), []
    for _, i, j, gap, away in sorted(found):
        if i not in ended and j not in begun:
            ended.add(i)
            begun.add(j)
            joins.append((i, j, round(gap, 2), round(away, 2)))
    return sorted(joins, key=lambda join: int(pieces[join[1]].frames[0]))


class MatchRecorder:
    """Collects what the page needs while the pipeline runs."""

    def __init__(self, page: MatchPage, info: VideoInfo) -> None:
        self.page = page
        self.info = info
        self.clip = PageClip(info, page.width, page.fps, page.crf)
        self.frames = 0
        self.rows: list[tuple[int, int, np.ndarray, np.ndarray | None]] = []
        """``(frame, track, box, colour feature)``."""
        self.pictures: dict[tuple[int, int], tuple[float, int, bytes]] = {}
        """The best picture of a track in every half second: ``(score, frame, JPEG)``."""

    def add(self, frame: np.ndarray, index: int, tracked: sv.Detections,
            features: Sequence[np.ndarray | None]) -> None:
        """One frame, the people the tracker follows on it and their shirt colours."""
        self.frames = index + 1
        self.clip.add(frame, index)
        half = max(1, round(self.info.fps / 2))
        for k, feature in enumerate(features):
            track, box = int(tracked.tracker_id[k]), np.asarray(tracked.xyxy[k], dtype=float)
            self.rows.append((index, track, box, feature))
            key, score = (track, index // half), self.score(tracked, k, self.info)
            if key not in self.pictures or score > self.pictures[key][0] + 0.02:
                self.pictures[key] = score, index, self.picture(frame, box)

    @staticmethod
    def score(people: sv.Detections, k: int, info: VideoInfo) -> float:
        """Better: sure, whole, and not covered by somebody nearer to the camera."""
        x0, y0, x1, y1 = (float(v) for v in people.xyxy[k])
        others = np.delete(people.xyxy, k, axis=0)
        across = np.minimum(others[:, 2], x1) - np.maximum(others[:, 0], x0)
        down = np.minimum(others[:, 3], y1) - np.maximum(others[:, 1], y0)
        shared = (np.clip(across, 0, None) * np.clip(down, 0, None)).max(initial=0.0)
        sure = 1.0 if people.confidence is None else float(people.confidence[k])
        cut = x0 <= 2 or x1 >= info.width - 2 or y1 >= info.height - 2
        return sure - shared / max((x1 - x0) * (y1 - y0), 1.0) - 0.4 * cut

    @staticmethod
    def picture(frame: np.ndarray, box: np.ndarray) -> bytes:
        """An upright crop with some of the surroundings."""
        x0, y0, x1, y1 = box
        height, width = frame.shape[:2]
        tall = min(height, max((y1 - y0) * 1.15, (x1 - x0) * 1.15 * PHOTO_WH[1] / PHOTO_WH[0]))
        wide = min(width, tall * PHOTO_WH[0] / PHOTO_WH[1])
        top = int(np.clip((y0 + y1 - tall) / 2, 0, height - tall))
        left = int(np.clip((x0 + x1 - wide) / 2, 0, width - wide))
        crop = frame[top:top + max(1, round(tall)), left:left + max(1, round(wide))]
        size = cv2.INTER_AREA if tall > PHOTO_WH[1] else cv2.INTER_CUBIC
        return cv2.imencode(".jpg", cv2.resize(crop, PHOTO_WH, interpolation=size),
                            [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()

    # -- results ---------------------------------------------------------------------------

    def pieces(self, team_at: Callable[[int, int], int]) -> list[Piece]:
        """Who was followed, in the order they appeared. ``team_at(track, frame)`` is the team
        the pipeline settled on; a number without a usable shirt colour counts as other."""
        found: dict[tuple[int, int], list[tuple[int, np.ndarray]]] = {}
        for index, track, box, _ in self.rows:
            team = team_at(track, index)
            team = team if team in (TEAM_A, TEAM_B) else OTHER
            found.setdefault((track, team), []).append((index, box))
        pieces = [Piece(track, team, np.array([k for k, _ in rows]),
                        np.array([box for _, box in rows]))
                  for (track, team), rows in found.items()]
        return sorted(pieces, key=lambda piece: (int(piece.frames[0]), piece.track))

    def shares(self, pieces: Sequence[Piece], model: TeamModel | None) -> list[float | None]:
        """For every piece, the share of its pictures whose shirt colour says its team."""
        if model is None:
            return [None] * len(pieces)
        seen = [(index, track, feature) for index, track, _, feature in self.rows
                if feature is not None]
        labels = model.assign(np.array([f for _, _, f in seen])) if seen else []
        vote = {(index, track): int(label)
                for (index, track, _), label in zip(seen, labels, strict=True)}
        shares = []
        for piece in pieces:
            votes = [vote[key] for k in piece.frames if (key := (int(k), piece.track)) in vote]
            shares.append(votes.count(piece.team) / len(votes) if votes else None)
        return shares

    def page_data(self, team_at: Callable[[int, int], int], model: TeamModel | None,
                  kits: dict[str, dict], min_seconds: float) -> dict:
        """Everything the page shows, in pixels and frames of its video."""
        page, fps = self.page, self.info.fps
        pieces = self.pieces(team_at)
        shares = self.shares(pieces, model)
        used: dict[int, list[str]] = {}  # the ids a tracker number has had so far
        records = []
        for piece, share in zip(pieces, shares, strict=True):
            ids = used.setdefault(piece.track, [])
            ids.append(f"{piece.track}{chr(97 + len(ids)) if ids else ''}")
            records.append({
                "id": ids[-1], "after": ids[-2] if len(ids) > 1 else "",
                "team": TEAM_NAMES[piece.team], "share": None if share is None else round(share, 3),
                "from": int(piece.frames[0]) // self.clip.every, "box": self._boxes(piece),
                "photos": [base64.b64encode(jpeg).decode() for jpeg in self._photos(piece)],
            })
        length = self.frames / fps
        busiest = np.bincount(np.concatenate([piece.frames for piece in pieces])) if pieces else [0]
        return {
            "title": page.title, "note": page.note, "tags": page.tags,
            "fps": round(self.clip.fps, 4), "pace": 1, "width": self.clip.width,
            "height": self.clip.height, "parts": [[0, round(length, 3), 0]],
            "start": round(int(np.argmax(busiest)) / fps, 2),
            "min_seconds": min_seconds, "unsure": page.unsure_share,
            "kits": {name: {"colour": kits[name].get("kit_colour", ""),
                            "hex": kits[name].get("kit_hex", "")} for name in ("A", "B")},
            "pieces": records,
            "joins": [{"a": records[i]["id"], "b": records[j]["id"], "gap": gap, "away": away}
                      for i, j, gap, away in suggest_joins(pieces, fps, page.join_seconds,
                                                           page.join_heights)],
        }

    def _boxes(self, piece: Piece) -> list:
        """A box for every picture of the page's video from the first to the last, 0 where the
        person was not found."""
        every, scale = self.clip.every, self.clip.scale
        slots = piece.frames // every
        rows: list = [0] * int(slots[-1] - slots[0] + 1)
        for slot, box in zip(slots, piece.boxes, strict=True):
            if rows[slot - slots[0]] == 0:
                rows[slot - slots[0]] = np.round(box * scale).astype(int).tolist()
        return rows

    def _photos(self, piece: Piece) -> list[bytes]:
        """The best picture near the beginning and near the end: whether two pieces are one player,
        or one piece two players, can be seen by comparing them."""
        half = max(1, round(self.info.fps / 2))
        on = set(piece.frames.tolist())
        found = [picture for k in sorted({int(f) // half for f in piece.frames})
                 if (picture := self.pictures[piece.track, k])[1] in on]
        if not found:
            return []
        reach = AROUND_S * self.info.fps
        early = [p for p in found if p[1] <= piece.frames[0] + reach] or found[:1]
        late = [p for p in found if p[1] >= piece.frames[-1] - reach] or found[-1:]
        first, last = max(early), max(late)
        return [first[2]] if first[1] == last[1] else [first[2], last[2]]

    def finish(self, out: Path, data: dict) -> dict[str, Path]:
        return write_page(TEMPLATE, out, data, self.clip.take(), self.page.embed_mb)
