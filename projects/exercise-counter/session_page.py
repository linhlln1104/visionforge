"""The training: a whole session on one page, for the person who trained or their coach.

Turned on by the ``page:`` section of ``config-workout.yaml``. ``session.py`` finds the sets first
and feeds :class:`PageMaker` while the video runs a second time; ``<stem>_training.html``
(``session.html``) replays the session with the counter on it, asks about the repetitions that
were not clear, compares the sets of an exercise, and keeps weights and corrections. It opens with
a double click and needs no server.

The training log (``logbook_page.py``) is one question per repetition of a short clip. This page is
about the session.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np
from pydantic import Field
from workout import ANGLES, ExerciseSet, Repetition, Rule, one_side

from core.config import StrictModel
from core.recording import PageClip, write_page
from core.video import VideoInfo

TEMPLATE = Path(__file__).with_name("session.html")
MARGIN_S = 1.5
"""The curve of a set starts this long before it and ends this long after it."""
DOUBTS = {
    "position": "The body did not look right for this exercise in this one",
    "shallow": "This one went much less far than the others",
    "stayed": "After this one the person did not go back. The last repetition, or getting up?",
    "held": "The person stayed at this point for long before the set. The first repetition?",
}


class SessionPage(StrictModel):
    """The page's texts, the plan, and its small copy of the video."""

    title: str = "Training"
    note: str = ""
    """Shown under the title: what the recording is, its licence. Web addresses become links."""
    plan_repetitions: int = Field(10, ge=0)
    """Repetitions planned for a set; 0 for none. It can be changed on the page."""
    width: int = Field(854, ge=160)
    fps: float = Field(15.0, gt=0)
    crf: int = Field(30, ge=0, le=51)
    embed_mb: float = Field(40.0, ge=0)
    """A larger video is written next to the page instead of into it."""


def for_own_video(page: SessionPage | None) -> SessionPage | None:
    """The page for another video than the sample, which the note is about."""
    return None if page is None else page.model_copy(update={"note": ""})


def around(joints: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    """The part of the picture that holds a person during a whole set."""
    x, y = joints[..., 0], joints[..., 1]
    x0, x1 = np.nanquantile(x, (0.01, 0.99))
    y0, y1 = np.nanquantile(y, (0.01, 0.99))
    pad = 0.12 * max(x1 - x0, y1 - y0)       # the joints end at the eyes, wrists and ankles
    return (max(0, int(x0 - pad)), max(0, int(y0 - pad)),
            min(width, int(x1 + pad) + 1), min(height, int(y1 + pad) + 1))


def photo(frame: np.ndarray, box: tuple[int, int, int, int], size: int = 220) -> str:
    x0, y0, x1, y1 = box
    part = frame[y0:y1, x0:x1]
    scale = size / max(part.shape[:2])
    small = cv2.resize(part, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    ok, data = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(data.tobytes()).decode() if ok else ""


def packed(joints: np.ndarray, scale: float, confidence: float) -> str:
    """The skeletons as 16-bit numbers, tenths of a pixel of the page's video; 0 = not seen."""
    seen = np.nan_to_num(joints[..., 2]) >= confidence
    places = np.where(seen[..., None], np.nan_to_num(joints[..., :2]) * scale * 10, 0)
    return base64.b64encode(np.clip(np.rint(places), 0, 65535).astype("<u2").tobytes()).decode()


class PageMaker:
    """Collects the page's pictures while the video runs a second time.

    ``joints`` and ``seen`` hold one entry for every ``every`` pictures of the video, and so do
    the indices in ``sets``.
    """

    def __init__(self, page: SessionPage, info: VideoInfo, every: int, joints: np.ndarray,
                 seen: Mapping[str, np.ndarray], rules: Mapping[str, Rule],
                 sets: Sequence[ExerciseSet], confidence: float) -> None:
        self.page, self.info, self.every = page, info, every
        self.joints, self.seen, self.rules, self.sets = joints, seen, rules, sets
        self.confidence = confidence
        self.clip = PageClip(info, page.width, page.fps, page.crf)
        self.photos: dict[tuple[int, int], str] = {}
        self.wanted: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = {}
        sure = np.where(joints[..., 2:] >= confidence, joints, np.nan)
        for n, found in enumerate(sets):
            box = around(sure[found.start:found.end + 1], info.width, info.height)
            for k in {found.start, *(rep.peak for rep in [*found.reps, *found.maybe])}:
                self.wanted.setdefault(k * every, []).append((n, box))

    def add(self, frame: np.ndarray, index: int) -> None:
        self.clip.add(frame, index)
        for n, box in self.wanted.get(index, ()):
            self.photos[n, index // self.every] = photo(frame, box)

    def data(self) -> dict:
        """Everything the page shows. Times are in seconds of the recording."""
        fps, page, clip = self.info.fps / self.every, self.page, self.clip
        length = len(self.joints)

        def rep_row(n: int, rep: Repetition, name: str, scale: float) -> dict:
            return {"id": name, "a": round(rep.start / fps, 2), "p": round(rep.peak / fps, 2),
                    "b": round(rep.end / fps, 2), "way": round(rep.swing * scale, 1),
                    "side": rep.side, "ask": DOUBTS.get(rep.odd, ""),
                    "photo": self.photos.get((n, rep.peak), "")}

        rows = []
        for n, found in enumerate(self.sets):
            rule = self.rules[found.exercise]
            scale = 1.0 if rule.signal in (*ANGLES, "lean") else 100.0
            first = max(0, found.start - round(MARGIN_S * fps))
            last = min(length, found.end + round(MARGIN_S * fps) + 1)
            curves = [one_side(self.seen[rule.signal], side)[first:last] * scale
                      for side in (("left", "right") if rule.sides == "alternate"
                                   else (found.side,))]
            rows.append({
                "id": f"s{n + 1}", "exercise": found.exercise, "side": found.side,
                "signal": rule.signal, "low": rule.towards == "low", "from": round(first / fps, 2),
                "step": round(1 / fps, 5),
                "curves": [[None if np.isnan(v) else round(float(v), 1) for v in c]
                           for c in curves],
                "rest": self.photos.get((n, found.start), ""),
                "reps": [{**rep_row(n, rep, f"s{n + 1}r{i + 1}", scale), "in": True}
                         for i, rep in enumerate(found.reps)]
                + [{**rep_row(n, rep, f"s{n + 1}m{i + 1}", scale), "in": False}
                   for i, rep in enumerate(found.maybe)],
            })
        return {
            "title": page.title, "note": page.note, "plan": page.plan_repetitions,
            "exercises": list(self.rules), "fps": round(clip.fps, 5), "pace": 1,
            "width": clip.width, "height": clip.height, "start": 0,
            "parts": [[0, round(max(length, 1) / fps, 4), 0]],
            "pose": {"fps": round(fps, 5), "points": packed(self.joints, clip.scale,
                                                            self.confidence)},
            "sets": rows,
        }

    def finish(self, out: Path) -> dict[str, Path]:
        return write_page(TEMPLATE, out, self.data(), self.clip.take(), self.page.embed_mb)
