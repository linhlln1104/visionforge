"""The climb log: one record per hand on a hold with the replay from that second, a still, and how
high both hands are, in the shared logbook page (``core/logbook.py``).
"""

from pathlib import Path

import cv2
import numpy as np
from climb_view import BG, HANDS, WHITE

from core.finder import Clip
from core.logbook import (
    Curve,
    Entry,
    LogbookPage,
    Result,
    Sessions,
    Span,
    Total,
    photo,
    write_logbook,
)

VISIBLE = 0.2
"""Wrist confidence from which the replay draws a wrist."""
LONG_GAP_S = 1.0
"""An unassigned hand of this length also qualifies for the elbow rule in ``logic.py``."""
NAMES = dict(L="left hand", R="right hand")


def side(cue) -> int:
    return int(cue.hand == "R")


def key_frame(cue, arms, center) -> int:
    """The frame of a contact in which the visible wrist is nearest to the hold, or the middle."""
    wrist = arms[cue.first : cue.last + 1, 2 + side(cue)]
    far = np.linalg.norm(wrist[:, :2] - center, axis=1)
    if not (wrist[:, 2] >= VISIBLE).any():
        return (cue.first + cue.last) // 2
    return cue.first + int(np.where(wrist[:, 2] >= VISIBLE, far, np.inf).argmin())


def wanted(cues, arms, route) -> dict[int, list]:
    """The contacts to photograph in every frame, each with the centre of its hold."""
    centers = dict(zip(route.ids.tolist(), route.centers, strict=True))
    out = {}
    for cue in cues:
        center = centers[cue.hold]
        out.setdefault(key_frame(cue, arms, center), []).append((cue, center))
    return out


def still(frame, cue, arms, center) -> bytes:
    """The hold with a ring in the colour of the hand, and the wrist as a dot if it was visible.
    ``arms``: the joints of this frame."""
    h, w = frame.shape[:2]
    wrist = arms[2 + side(cue)]
    cw = max(8, min(w, round(h * 0.32)))
    ch = max(5, min(h, round(cw * 0.625)))
    x = int(np.clip(center[0] - cw / 2, 0, w - cw))
    y = int(np.clip(center[1] - ch * 0.42, 0, h - ch))
    zoom = 720 / cw
    out = cv2.resize(frame[y : y + ch, x : x + cw], (720, round(ch * zoom)),
                     interpolation=cv2.INTER_CUBIC)

    def place(point):
        return tuple(int(round(v)) for v in ((point[0] - x) * zoom, (point[1] - y) * zoom))

    ink = HANDS[side(cue)]
    for color, thickness in ((BG, 9), (ink, 5)):
        cv2.circle(out, place(center), 40, color, thickness, cv2.LINE_AA)
    if wrist[2] >= VISIBLE:
        cv2.circle(out, place(wrist), 10, BG, -1, cv2.LINE_AA)
        cv2.circle(out, place(wrist), 7, ink, -1, cv2.LINE_AA)
    text = f"Hold {cue.hold}"
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.rectangle(out, (0, 0), (tw + 24, 40), BG, -1)
    cv2.putText(out, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2, cv2.LINE_AA)
    return photo(out)


def heights(arms, route, fps) -> list[Curve]:
    """How high every visible wrist is, from the lowest (0) to the highest mapped hold (100)."""
    low, high = route.centers[:, 1].max(), route.centers[:, 1].min()
    if low == high:
        return []
    curves = []
    for k, name in enumerate(NAMES.values()):
        wrist = arms[:, 2 + k]
        curves.append(Curve(
            name.capitalize(), "% of the route",
            [(i / fps, 100 * (low - y) / (low - high) if c >= VISIBLE else None)
             for i, (_, y, c) in enumerate(wrist)],
            marks=[(0, "Lowest hold"), (100, "Highest hold")] if k == 0 else (),
            chart="Height of the hands", digits=0))
    return curves


def longest_pause(states) -> tuple[int, int] | None:
    """First and last frame of the longest time in which both hands stay on their holds."""
    best = None
    first = 0
    for i in range(1, len(states) + 1):
        if i < len(states) and np.array_equal(states[i], states[first]):
            continue
        if (states[first] >= 0).all() and (best is None or i - first > best[1] - best[0] + 1):
            best = (first, i - 1)
        first = i
    return best


def why(cue, arms, review, before, fps) -> str:
    """What makes a contact worth a look, from the signals of the pipeline."""
    span = slice(cue.first, cue.last + 1)
    length = cue.last - cue.first + 1
    filled = int(review[span, side(cue)].sum())
    seen = float((arms[span, 2 + side(cue), 2] >= VISIBLE).mean())
    gap = (cue.first - before.last - 1) / fps if before else 0
    reasons = []
    if filled:
        share = "all" if filled == length else f"{filled / fps:.1f} of"
        reasons.append(f"{share} {length / fps:.1f} s come from the elbow, not from the wrist")
    if seen < 0.5:
        reasons.append(f"the wrist was visible in only {100 * seen:.0f} % of the frames")
    if gap >= LONG_GAP_S:
        reasons.append(f"no hold found for this hand in the {gap:.1f} s before, "
                       "it may start earlier")
    return "; ".join(reasons)


def entries(cues, arms, review, route, stills, fps) -> list[Entry]:
    centers = dict(zip(route.ids.tolist(), route.centers, strict=True))
    hands = {hand: [cue for cue in cues if cue.hand == hand] for hand in NAMES}
    out = []
    for cue in cues:
        same = hands[cue.hand]
        place = same.index(cue)
        before = same[place - 1] if place else None
        after = same[place + 1] if place + 1 < len(same) else None
        span = slice(cue.first, cue.last + 1)
        seen = (arms[span, 2 + side(cue), 2] >= VISIBLE).mean()
        facts = {"Wrist visible": f"{100 * seen:.0f} % of the time",
                 "This hand before": f"hold {before.hold}" if before else "nothing found",
                 "This hand next": f"hold {after.hold}" if after else "nothing found"
                 if cue.last < len(arms) - 1 else "the recording ends",
                 "In the CSV": f"frames {cue.first} to {cue.last}"}
        picture = stills.get(cue)
        out.append(Entry(
            f"{cue.hand}{cue.hold}-{cue.first}", f"Hold {cue.hold}",
            start=cue.first / fps, end=(cue.last + 1) / fps,
            at=key_frame(cue, arms, centers[cue.hold]) / fps, result=NAMES[cue.hand],
            doubt=why(cue, arms, review, before, fps),
            pictures=[("Still", picture)] if picture else (), facts=facts, clip=0))
    return out


def seconds(value: float) -> str:
    return f"{value:.1f} s" if value < 10 else f"{value:.0f} s"


def write_page(out: Path, page: LogbookPage, video: Path, cues, states, review, arms, route,
               stills, fps: float) -> Path:
    """``stills``: a JPEG per contact. ``video``: the annotated replay beside the page."""
    arms = np.asarray(arms)
    length = len(arms) / fps
    reached = len({cue.hold for cue in cues})
    totals = [Total("Hand contacts", "count"),
              Total("Holds reached", fixed=f"{reached} of {len(route.ids)}"),
              Total("Left hand on holds", "time", NAMES["L"]),
              Total("Right hand on holds", "time", NAMES["R"])]
    spans = []
    if cues:
        totals.append(Total("From first to last contact", "between"))
    pause = longest_pause(states)
    if pause:
        start, end = pause[0] / fps, (pause[1] + 1) / fps
        totals.append(Total("Longest pause, both hands on holds", fixed=seconds(end - start)))
        spans.append(Span(start, end, "Pause"))
    return write_logbook(
        out, page, length, entries(cues, arms, review, route, stills, fps),
        curves=heights(arms, route, fps), totals=totals, spans=spans,
        results=[Result(name) for name in NAMES.values()], result_label="Hand", lanes="result",
        noun=("contact", "contacts"), addable=True,
        sessions=Sessions("climb", "climbs", steps=True),
        clips=[Clip("Replay", video, length)])
