"""The match page of a camera that sees the whole pitch: ``<stem>_pitch.html`` (``pitch.html``).

The wide picture on top, below it a plan of the pitch with everybody in metres. The page holds the
stretches the tracker followed and how the machine put them together (``squad.py``); a person can
take that apart and put it together differently: join two, cut one, or let two players change
places from a moment on. Beside it: a table of the players with shirt numbers and names, the
length and width of both teams over time with a search in them, two stretches of the match
compared, and marked moments. It opens with a double click and needs no server.
"""

from __future__ import annotations

import base64
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import supervision as sv
from logic import bgr_to_hex, feature_to_lab, lab_to_bgr
from match_page import MatchRecorder
from pitch import PitchConfig, lines
from pydantic import Field
from squad import Stretch, smooth

from core.config import StrictModel
from core.recording import PageClip, write_page
from core.video import VideoInfo

TEMPLATE = Path(__file__).with_name("pitch.html")
AROUND_S = 4.0
"""The pictures of somebody before and after a close meeting are at most this far from it."""


class PitchPage(StrictModel):
    """The match page (``pitch.html``)."""

    title: str = ""
    note: str = ""
    """Shown under the title: what the recording is, its licence. Web addresses become links."""
    tags: list[str] = Field(default_factory=lambda: ["Shot", "Corner", "Throw-in", "Free kick",
                                                     "Press", "Counter"])
    """Buttons for marking a moment; more can be typed on the page."""
    enough: int = Field(8, ge=2, le=10)
    """Length and width of a team are shown while at least this many outfield players of it have a
    place: with one missing at the edge they would be too small."""
    width: int = Field(3072, ge=160)
    fps: float = Field(15.0, gt=0)
    crf: int = Field(29, ge=0, le=51)
    embed_mb: float = Field(40.0, ge=0)
    """A larger video is written next to the page instead of into it."""


class PitchRecorder:
    """Collects what the page needs while the pipeline runs."""

    def __init__(self, page: PitchPage, info: VideoInfo) -> None:
        self.page = page
        self.info = info
        self.clip = PageClip(info, page.width, page.fps, page.crf)
        self.frames = 0
        self.pictures: dict[int, dict[int, tuple[float, int, bytes]]] = {}
        """Per track the best picture of every half second: ``(score, frame, JPEG)``."""

    @property
    def _half(self) -> int:
        return max(1, round(self.info.fps / 2))

    def add(self, frame: np.ndarray, index: int, people: sv.Detections) -> None:
        """One frame and the people followed on it."""
        self.frames = index + 1
        self.clip.add(frame, index)
        for k in range(len(people)):
            own = self.pictures.setdefault(int(people.tracker_id[k]), {})
            score, key = MatchRecorder.score(people, k, self.info), index // self._half
            if key not in own or score > own[key][0] + 0.02:
                own[key] = score, index, MatchRecorder.picture(frame, people.xyxy[k])

    # -- results ---------------------------------------------------------------------------

    def page_data(self, pieces: Sequence[Stretch], people: Sequence[tuple[str, Sequence[int]]],
                  joins: Sequence[tuple[int, int, float]],
                  meetings: Sequence[tuple[int, int, int, float]], kits: dict[str, dict],
                  field: PitchConfig, lightness_weight: float = 0.5) -> dict:
        """Everything the page shows, in frames and pixels of its video and in decimetres.

        ``people`` are chains of positions in ``pieces``; ``joins`` the ones to ask about,
        ``meetings`` what :func:`squad.crossings` found.
        """
        page, fps, every = self.page, self.info.fps, self.clip.every
        ids: list[str] = []
        used: dict[int, int] = {}
        for piece in pieces:
            used[piece.track] = used.get(piece.track, 0) + 1
            ids.append(f"{piece.track}.{used[piece.track]}")
        owner = {k: chain for _, chain in people for k in chain}
        length = self.frames / fps
        return {
            "title": page.title, "note": page.note, "tags": page.tags, "enough": page.enough,
            "fps": round(self.clip.fps, 4), "pace": 1, "width": self.clip.width,
            "height": self.clip.height, "parts": [[0, round(length, 3), 0]], "start": 0,
            "pitch": {"length": field.length, "width": field.width,
                      "lines": [[[round(v, 1) for v in point] for point in line]
                                for line in lines(field.length, field.width)]},
            "kits": kits,
            "pieces": [{"id": name, "from": int(piece.frames[0]) // every,
                        "at": self._rows(piece),
                        "shirt": "" if piece.colour is None else bgr_to_hex(lab_to_bgr(
                            feature_to_lab(piece.colour, lightness_weight))),
                        "photos": self._code(self._ends(piece))}
                       for name, piece in zip(ids, pieces, strict=True)],
            "people": [{"kind": kind, "pieces": [ids[k] for k in chain]}
                       for kind, chain in people],
            "joins": [{"a": ids[a], "b": ids[b],
                       "gap": round((pieces[b].frames[0] - pieces[a].frames[-1]) / fps, 2),
                       "away": round(float(np.hypot(*(pieces[b].floor[0]
                                                      - pieces[a].floor[-1]))), 1)}
                      for a, b, _ in joins],
            "meetings": [{"at": frame // every, "a": ids[a], "b": ids[b],
                          "photos": [self._code(self._around(pieces, owner[k], frame))
                                     for k in (a, b)]}
                         for frame, a, b, _ in meetings],
        }

    def _rows(self, piece: Stretch) -> list:
        """``[x0, y0, x1, y1, x, y]`` for every picture of the page's video, box in pixels and
        place in decimetres; 0 where the person was not found."""
        every, scale = self.clip.every, self.clip.scale
        slots, place = piece.frames // every, smooth(piece, self.info.fps)
        rows: list = [0] * int(slots[-1] - slots[0] + 1)
        for slot, box, spot in zip(slots, piece.boxes, place, strict=True):
            if rows[slot - slots[0]] == 0:
                rows[slot - slots[0]] = [*np.round(box * scale).astype(int).tolist(),
                                         *np.round(spot * 10).astype(int).tolist()]
        return rows

    def _found(self, piece: Stretch) -> list[tuple[float, int, bytes]]:
        """The pictures taken during a stretch, in order."""
        own = self.pictures.get(piece.track, {})
        on = set(piece.frames.tolist())
        return [own[key] for key in sorted({int(f) // self._half for f in piece.frames})
                if key in own and own[key][1] in on]

    def _ends(self, piece: Stretch) -> list[bytes]:
        """The best picture of the first and of the last second or so."""
        found = self._found(piece)
        if not found:
            return []
        first, last = max(found[:3]), max(found[-3:])
        return [first[2]] if first[1] == last[1] else [first[2], last[2]]

    def _around(self, pieces: Sequence[Stretch], chain: Sequence[int], frame: int
                ) -> list[bytes]:
        """Two pictures of a player before a moment and two after it, each the best of its two
        seconds: with some luck the shirt number is on one of either side."""
        found = [picture for k in chain for picture in self._found(pieces[k])]
        fps, chosen = self.info.fps, []
        for start in (-AROUND_S, -AROUND_S / 2, 0.0, AROUND_S / 2):
            near = [p for p in found if start <= (p[1] - frame) / fps < start + AROUND_S / 2
                    and abs(p[1] - frame) > 0.3 * fps]
            chosen.append(max(near)[2] if near else b"")
        return chosen

    @staticmethod
    def _code(pictures: Sequence[bytes]) -> list[str]:
        return [base64.b64encode(jpeg).decode() for jpeg in pictures]

    def finish(self, out: Path, data: dict) -> dict[str, Path]:
        return write_page(TEMPLATE, out, data, self.clip.take(), self.page.embed_mb)
