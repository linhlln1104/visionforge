"""The shot log: one record per shot with its clip, a close-up of the rim at the moment the ball
meets its height, the result (to correct), why the program decided so and what is doubtful, in the
shared logbook page (``core/logbook.py``).

Shots are grouped by scene (a stretch between two cuts of the video), not by shooter: the shooter
is only the tracked box nearest the ball at the release, its number changes after a cut or a long
occlusion, and there is none when the release is not seen.

No model here: the records are made from the shots of ``logic.py``, the pictures from any frame
and the rim on it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from logic import (
    MADE,
    MISSED,
    UNCLEAR,
    Observation,
    Shot,
    ShotRules,
    crossing_u,
    from_rim_units,
    judge,
)

from core.finder import Clip
from core.logbook import (
    Curve,
    Entry,
    LogbookPage,
    People,
    Result,
    Sessions,
    Span,
    Total,
    write_logbook,
)

RESULTS = [Result(MADE, True), Result(MISSED, False), Result(UNCLEAR)]
TOTALS = [Total("Went in", "share"), Total("Shots"), Total("Made", result=MADE),
          Total("Missed", result=MISSED), Total("Unclear", result=UNCLEAR),
          Total("Makes in a row", "streak")]
CLOSE_UP_WH = (720, 405)
RELEASE_BGR = (255, 160, 0)
BLACK, WHITE = (0, 0, 0), (255, 255, 255)


def for_own_video(page: LogbookPage | None) -> LogbookPage | None:
    """The page for another video than the sample, which the note is about."""
    return None if page is None else page.model_copy(update={"note": ""})


# -- what the page says about a shot ---------------------------------------------------------

def bounced(shot: Shot) -> bool:
    return "bounce" in shot.reason


def last_step(shot: Shot) -> tuple[Observation, Observation] | None:
    """The last look at the ball above rim height and the first one below it: the two points
    the crossing was worked out from. None when no crossing was seen."""
    if shot.cross_u is None or len(shot.points) < 2:
        return None
    return shot.points[-2], shot.points[-1]


def hidden_frames(shot: Shot, rules: ShotRules) -> int:
    """How long the ball was not seen on its way through rim height, when that is too long to
    take the crossing from the straight line between the two looks; else 0."""
    step = last_step(shot)
    gap = 0 if step is None else step[1].frame - step[0].frame
    return gap if gap > rules.interpolate_gap else 0


def why(shot: Shot) -> str:
    """The reason of the shots table, as a sentence."""
    if shot.net is not None:
        if shot.result == MADE:
            return "It went through the net, which moved"
        if shot.cross_u is not None and 0.0 <= shot.cross_u <= 1.0:
            return "It fell in front of or behind the net, which did not move"
    first = "It bounced, then " if bounced(shot) else "It "
    if shot.cross_u is not None:
        return first + {MADE: "came down inside the rim", MISSED: "came down beside the rim",
                        UNCLEAR: "came down on the edge of the rim"}[shot.result]
    if shot.net is not None and not shot.reason.startswith("bounced"):
        return first + "was lost at the rim, and the net did not move"
    if shot.result == MISSED:
        return "It bounced off and was not seen coming down"
    return first + "was lost above the rim"


def doubt(shot: Shot, rules: ShotRules, fps: float, moved: float = 0.2) -> str:
    """Why a person should look at this shot, from what the program itself knows about it; empty
    when the ball was followed clearly to one side of the rim's edge, or the net told clearly."""
    if shot.net is not None:
        return "" if not 0.6 * moved < shot.net < 1.4 * moved else "The net moved only a little"
    if shot.result == UNCLEAR or shot.cross_u is None:
        return why(shot)
    step, hidden = last_step(shot), hidden_frames(shot, rules)
    if step is not None and hidden:
        # Hidden at the rim: the straight line and the first look below must agree.
        straight = crossing_u(*step, replace(rules, interpolate_gap=hidden))
        if judge(straight, 0.0) != judge(step[1].u, 0.0):
            other = "passed beside it" if shot.result == MADE else "gone in"
            return f"Not seen for {hidden / fps:.1f} s at the rim, it may have {other}"
    if shot.result == MADE and bounced(shot):
        return "It bounced before it went in"
    if step is not None and not (step[0].on_path and step[1].on_path):
        return "Decided on a single sighting of the ball near the rim"
    if min(abs(shot.cross_u), abs(shot.cross_u - 1.0)) < 2 * rules.band:
        return "It came down close to the edge of the rim"
    return ""


def place(shot: Shot) -> str:
    """Where the ball crossed rim height, from the nearer edge of the rim."""
    u = shot.cross_u
    if u is None:
        return "not seen"
    if 0.0 <= u <= 1.0:
        return f"{min(u, 1.0 - u):.2f} rim widths inside"
    outside, side = (-u, "left") if u < 0 else (u - 1.0, "right")
    return f"{outside:.{2 if outside < 1 else 1}f} rim widths {side} of it"


def moment(shot: Shot) -> int:
    """The frame of the close-up: the ball at rim height or, without a crossing, the look from
    the arrival on that was nearest to the middle of the rim."""
    if shot.cross_frame is not None:
        return shot.cross_frame
    looks = [p for p in shot.points if p.frame >= shot.arrival]
    return min(looks, key=lambda p: np.hypot(p.u - 0.5, p.v)).frame if looks else shot.arrival


def entries(shots: Sequence[Shot], rules: ShotRules, fps: float, *, scenes: bool,
            pictures: Mapping[int, Sequence[tuple[str, bytes]]]) -> list[Entry]:
    """One record per shot, from its release (or the first look at it) to the decision.
    ``scenes``: the video has cuts, so say which scene; ``pictures`` by shot number."""
    records = []
    before: Shot | None = None
    for shot in shots:
        facts = {"Why": why(shot), "At rim height": place(shot)}
        if last_step(shot) is not None:
            hidden = hidden_frames(shot, rules)
            facts["Hidden at the rim"] = f"{hidden / fps:.1f} s" if hidden else "no"
        if shot.release is None:
            facts["Release"] = "not seen"
        else:
            facts["Release"] = "seen, nobody near" if shot.shooter is None else \
                f"seen, track #{shot.shooter}"
        if before is not None and before.scene == shot.scene:
            facts["Since the shot before"] = f"{(shot.arrival - before.arrival) / fps:.1f} s"
        before = shot
        first = shot.points[0].frame if shot.points else shot.arrival
        records.append(Entry(
            str(shot.number), f"Shot {shot.number}", start=first / fps, end=shot.decided / fps,
            at=moment(shot) / fps, result=shot.result, doubt=doubt(shot, rules, fps),
            group=f"Scene {shot.scene + 1}" if scenes else "", facts=facts, clip=0,
            pictures=pictures.get(shot.number, ())))
    return records


def height_curve(looks: Sequence[Observation], fps: float, gap: int) -> Curve:
    """How high the ball was above (or below) the rim, wherever it was seen in a scene with a
    rim; the line breaks where it was not seen for more than ``gap`` frames."""
    points: list[tuple[float, float | None]] = []
    previous: Observation | None = None
    for look in sorted(looks, key=lambda p: p.frame):
        if previous is not None and look.frame - previous.frame > gap:
            points.append(((previous.frame + 1) / fps, None))
        points.append((look.frame / fps, -look.v))
        previous = look
    return Curve("Height of the ball above the rim", "rim widths", points,
                 marks=[(0.0, "Rim")] if points else [])


def write_page(out: Path, page: LogbookPage, video: Path, seconds: float,
               records: Sequence[Entry], curve: Curve, no_rim: Sequence[tuple[float, float]],
               ) -> Path:
    """``no_rim``: the stretches (seconds) for which no rim was drawn, so no shot can be found."""
    return write_logbook(
        out, page, seconds, records, clips=[Clip(video.stem, video, seconds)],
        curves=[curve] if curve.points else [], results=RESULTS, totals=TOTALS,
        group="Scene" if any(record.group for record in records) else "",
        noun=("shot", "shots"), addable=True, people=People("Player", each=True),
        sessions=Sessions("session", "sessions"),
        spans=[Span(start, end, "No rim drawn") for start, end in no_rim])


# -- pictures ----------------------------------------------------------------------------------

def draw_flight(image: np.ndarray, rim: np.ndarray, shot: Shot, colour: tuple[int, int, int],
                rules: ShotRules, until: int | None = None) -> None:
    """The rim line and the shot's flight, placed on the rim of this picture as the shot is
    judged: a line where the ball was seen, dots where it was hidden, a blue dot at the release,
    a cross where it met rim height."""
    size = max(2, round(image.shape[0] / 240))
    a, b = (tuple(int(round(v)) for v in point) for point in np.asarray(rim))
    cv2.line(image, a, b, BLACK, size + 2, cv2.LINE_AA)
    cv2.line(image, a, b, colour, size, cv2.LINE_AA)
    looks = [p for p in shot.points if until is None or p.frame <= until]
    spots = [np.array(from_rim_units(p.u, p.v, rim)) for p in looks]
    for thick, ink in ((size + 2, BLACK), (size, colour)):
        for k in range(1, len(spots)):
            start, end = spots[k - 1], spots[k]
            if looks[k].frame - looks[k - 1].frame <= rules.interpolate_gap:
                cv2.line(image, _pixel(start), _pixel(end), ink, thick, cv2.LINE_AA)
                continue
            count = max(2, round(float(np.hypot(*(end - start))) / (6 * size)))
            for part in range(1, count):
                cv2.circle(image, _pixel(start + (end - start) * part / count),
                           max(1, thick // 2 + 1), ink, -1, cv2.LINE_AA)
    if shot.release is not None and looks:
        spot = _pixel(from_rim_units(shot.release.u, shot.release.v, rim))
        cv2.circle(image, spot, 3 * size + 2, BLACK, -1, cv2.LINE_AA)
        cv2.circle(image, spot, 3 * size, RELEASE_BGR, -1, cv2.LINE_AA)
    if shot.cross_u is not None and (until is None or until >= shot.decided):
        spot = _pixel(from_rim_units(shot.cross_u, 0.0, rim))
        for thick, ink in ((size + 4, BLACK), (size + 1, WHITE)):
            cv2.drawMarker(image, spot, ink, cv2.MARKER_TILTED_CROSS, 9 * size, thick, cv2.LINE_AA)


def _pixel(point: Sequence[float]) -> tuple[int, int]:
    return round(float(point[0])), round(float(point[1]))


def close_up_box(rim: np.ndarray, cross_u: float | None, width: int, height: int,
                 ) -> tuple[float, float, float, float]:
    """``(x0, y0, x1, y1)`` of the close-up: the rim in the middle or, for a ball that came down
    far beside it, both; inside the frame."""
    rim = np.asarray(rim, dtype=float)
    rim_width = float(np.hypot(*(rim[1] - rim[0])))
    low, high = min(0.0, cross_u or 0.0), max(1.0, cross_u or 0.0)
    ratio = CLOSE_UP_WH[0] / CLOSE_UP_WH[1]
    w = min((high - low + 3.5) * rim_width, width, height * ratio)
    h = w / ratio
    x, y = from_rim_units((low + high) / 2, 0.0, rim)
    x0 = float(np.clip(x - w / 2, 0, width - w))
    y0 = float(np.clip(y - h / 2, 0, height - h))
    return x0, y0, x0 + w, y0 + h


def close_up(frame: np.ndarray, rim: np.ndarray, shot: Shot, colour: tuple[int, int, int],
             rules: ShotRules) -> np.ndarray:
    """The rim, enlarged, with the flight drawn over it."""
    height, width = frame.shape[:2]
    x0, y0, x1, _ = close_up_box(rim, shot.cross_u, width, height)
    scale = CLOSE_UP_WH[0] / (x1 - x0)
    move = np.array([[scale, 0.0, -scale * x0], [0.0, scale, -scale * y0]])
    image = cv2.warpAffine(frame, move, CLOSE_UP_WH,
                           flags=cv2.INTER_LINEAR if scale < 1 else cv2.INTER_CUBIC)
    draw_flight(image, (np.asarray(rim, dtype=float) - [x0, y0]) * scale, shot, colour, rules)
    return image
