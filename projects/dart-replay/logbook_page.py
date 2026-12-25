"""The dart log: one record per dart with its bed, its points, a close-up from every camera and the
measured tips on a drawn board, in the shared logbook page (``core/logbook.py``).

A held dart has no points until a person types them. The page adds up what is there.
"""

from pathlib import Path

import cv2
import numpy as np
from logic import RINGS, SECTORS

from core.logbook import (
    Entry,
    LogbookPage,
    People,
    Sessions,
    Total,
    Value,
    photo,
    write_logbook,
)

SIZE = (720, 405)
ZOOM = 2.6
"""Pixels of a close-up per pixel of a 1280 wide view."""
CAMERA_INKS = ((249, 142, 165), (224, 165, 69), (141, 96, 248))
GROUND, INK, SOFT = (26, 10, 14), (251, 238, 241), (180, 144, 152)
EDGES = (7.0, 17.0, *sorted(RINGS))
"""Radii in mm between bull, outer bull, single, treble, single, double and outside."""
KINDS = dict(S="Single", D="Double", T="Treble")


def points(bed: str) -> int:
    if bed == "OUT":
        return 0
    return int(bed[1:]) * dict(S=1, D=2, T=3, B=1)[bed[0]]


def words(bed: str) -> str:
    """``T5`` in words."""
    special = dict(OUT="Miss", B25="Outer bull", B50="Bull")
    return special.get(bed) or f"{KINDS[bed[0]]} {bed[1:]}"


def label(frame, text, xy, scale=0.5, ink=INK):
    cv2.putText(frame, text, xy, cv2.FONT_HERSHEY_DUPLEX, scale, ink, 1, cv2.LINE_AA)


def close_up(before, after, center, ink=None):
    """The surroundings of the tip, ringed with ``ink``. The same place before the throw is in the
    corner. Without a centre it shows the whole view."""
    w, h = SIZE

    def part(frame):
        if center is None:
            return cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)
        zoom = ZOOM * 1280 / frame.shape[1]
        move = np.array([w / 2, h / 2]) - np.array(center) * zoom
        return cv2.warpAffine(frame, np.column_stack((zoom * np.eye(2), move)), SIZE,
                              flags=cv2.INTER_CUBIC, borderValue=GROUND)

    out = part(after)
    if ink is not None and center is not None:
        for color, thickness in ((GROUND, 8), (ink, 4)):
            cv2.circle(out, (w // 2, h // 2), 34, color, thickness, cv2.LINE_AA)
    iw, ih = round(w * 0.32), round(h * 0.32)
    x, y = w - iw - 10, h - ih - 10
    cv2.rectangle(out, (x - 3, y - 25), (x + iw + 2, y + ih + 2), GROUND, -1)
    label(out, "Before", (x + 4, y - 7))
    out[y:y + ih, x:x + iw] = cv2.resize(part(before), (iw, ih), interpolation=cv2.INTER_AREA)
    return out


def board(center, half, size):
    """The nominal board around ``center`` (mm), ``half`` mm up and down, and the bed of every
    pixel as ``band * 20 + sector``."""
    w, h = size
    step = 2 * half / h
    x = center[0] + (np.arange(w) - w / 2 + 0.5) * step
    y = center[1] + (np.arange(h) - h / 2 + 0.5) * step
    x, y = np.meshgrid(x, y)
    band = np.digitize(np.hypot(x, y), EDGES)
    sector = np.floor((np.degrees(np.arctan2(x, -y)) + 9) / 18).astype(int) % 20
    ringed = (band >= 2) & (band <= 5)
    beds = band * 20 + np.where(ringed, sector, 0)
    odd = sector % 2 == 1
    out = np.full((h, w, 3), GROUND, np.uint8)
    out[ringed] = (44, 30, 36)
    out[ringed & odd] = (124, 98, 106)
    narrow = (band == 3) | (band == 5)
    out[(narrow & ~odd) | (band == 0)] = (72, 48, 150)
    out[(narrow & odd) | (band == 1)] = (92, 122, 52)
    wire = np.zeros((h, w), bool)
    wire[:, 1:] |= beds[:, 1:] != beds[:, :-1]
    wire[1:] |= beds[1:] != beds[:-1]
    out[cv2.dilate(wire.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (214, 190, 200)
    return out, beds


def bed_name(code):
    band, sector = divmod(int(code), 20)
    if band in (0, 1, 6):
        return ("B50", "B25", "", "", "", "", "OUT")[band]
    return f"{'SSSTSD'[band]}{SECTORS[sector]}"


def board_map(tips):
    """Every camera's tip on the nominal board: the whole board, and close to the tips."""
    known = [np.array(p) for p in tips if p is not None]
    middle = np.median(known, axis=0)
    reach = max(float(np.linalg.norm(p - middle)) for p in known)
    half = min(max(20.0, 1.5 * reach), 190.0)
    w, h = SIZE
    left, big = 292, 2
    zoom, beds = board(middle, half, ((w - left) * big, h * big))
    scale = h * big / (2 * half)
    place = [None if p is None else
             tuple(int(v) for v in (np.array(p) - middle) * scale
                   + ((w - left) * big / 2, h * big / 2)) for p in tips]
    free = np.ones(beds.shape, np.uint8)
    free[:, :3] = free[:, -3:] = free[:3] = free[-60:] = 0  # the scale and the names go there
    for spot in place:
        if spot is not None:
            cv2.circle(free, spot, 26, 0, -1)
    for code in np.unique(beds):
        far = cv2.distanceTransform(((beds == code) & (free > 0)).astype(np.uint8),
                                    cv2.DIST_L2, 3)
        _, room, _, spot = cv2.minMaxLoc(far)
        if room > 34 and bed_name(code):
            name = bed_name(code)
            (tw, th), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_DUPLEX, 1.1, 2)
            cv2.putText(zoom, name, (spot[0] - tw // 2, spot[1] + th // 2),
                        cv2.FONT_HERSHEY_DUPLEX, 1.1, INK, 2, cv2.LINE_AA)
    for spot, ink in zip(place, CAMERA_INKS, strict=True):
        if spot is not None:
            cv2.circle(zoom, spot, 15, INK, -1, cv2.LINE_AA)
            cv2.circle(zoom, spot, 11, ink, -1, cv2.LINE_AA)
    out = np.full((h, w, 3), GROUND, np.uint8)
    out[:, left:] = cv2.resize(zoom, (w - left, h), interpolation=cv2.INTER_AREA)
    side = left - 12
    whole, _ = board((0, 0), 172, (side * big, side * big))
    at = tuple(int(v) for v in (middle / 344 + 0.5) * side * big)
    cv2.circle(whole, at, 26, INK, 5, cv2.LINE_AA)
    out[8:8 + side, 6:6 + side] = cv2.resize(whole, (side, side), interpolation=cv2.INTER_AREA)
    for i, (spot, ink) in enumerate(zip(place, CAMERA_INKS, strict=True)):
        y = 318 + 28 * i
        if spot is not None:
            cv2.circle(out, (24, y), 7, ink, -1, cv2.LINE_AA)
        label(out, f"Camera {i}" + ("" if spot else ": no tip"), (42, y + 5), 0.52,
              INK if spot else SOFT)
    length = 10 if half < 60 else 50
    x1, y1 = w - 14, h - 14
    x0 = round(x1 - length * scale / big)
    cv2.rectangle(out, (x0 - 8, y1 - 26), (w, h), GROUND, -1)
    cv2.line(out, (x0, y1), (x1, y1), INK, 2)
    label(out, f"{length} mm", (x0, y1 - 8), 0.45)
    return out


def pictures(before, after, row, centers, tips):
    """Up to four stills of a throw: one per camera, and the board if a tip was found."""
    shots = []
    for i, center in enumerate(centers):
        bed = row[f"cam{i}"]
        said = {"": "no single new tip", "offline": "not aligned"}.get(bed, bed)
        ink = CAMERA_INKS[i] if tips[i] is not None else None
        shots.append((f"Camera {i}: {said}", photo(close_up(before[i], after[i], center, ink))))
    if any(p is not None for p in tips):
        shots.append(("On the board", photo(board_map(tips))))
    return shots


def spread(tips) -> float:
    known = [np.array(p) for p in tips if p is not None]
    return max((float(np.linalg.norm(p - q)) for p in known for q in known), default=0.0)


def why(row, tips) -> str:
    """The reason to check a dart, in plain words. Empty for a suggested bed."""
    beds = [row[f"cam{i}"] for i in range(3)]
    offline = [str(i) for i, bed in enumerate(beds) if bed == "offline"]
    if row["reason"] == "views":
        seen = [i for i, p in enumerate(tips) if p is not None]
        text = (f"only camera {seen[0]} found a single new tip" if seen
                else "no camera found a single new tip")
        return text + (f", not aligned: camera {', '.join(offline)}" if offline else "")
    return {
        "spread": f"the cameras place the tip {spread(tips):.1f} mm apart (limit 6 mm)",
        "disagree": "the cameras disagree: " + ", ".join(bed for bed in beds if bed),
        "wire": f"the tip is {row['wire_mm'] or 0:.2f} mm from a wire (limit 2 mm)",
    }.get(row["reason"], "")


def entry(row, tips, shots) -> Entry:
    bed = row["suggestion"]
    facts = {f"Camera {i}": {"": "no single new tip", "offline": "not aligned"}.get(
        row[f"cam{i}"], row[f"cam{i}"]) for i in range(3)}
    if row["wire_mm"] is not None:
        facts["Nearest wire"] = f"{row['wire_mm']:.2f} mm"
    if sum(p is not None for p in tips) > 1:
        facts["Tips apart"] = f"{spread(tips):.1f} mm"
    facts["In the CSV"] = f"group {row['group']}, frame {row['frame']}"
    return Entry(f"{row['group']}-{row['step']}",
                 f"Dart {row['step']}" + (f", {words(bed).lower()}" if bed else ""),
                 start=row["video_s"], value=points(bed) if bed else None, doubt=why(row, tips),
                 group=f"Turn {row['group'] + 1}", pictures=shots, facts=facts)


def write_page(out: Path, page: LogbookPage, rows, tips, shots, length: float) -> Path:
    """``rows``, ``tips``: of every frame. ``shots``: the :func:`pictures` by frame number."""
    throws = [row for row in rows if row["step"] in (1, 2, 3)]
    read = sum(bool(row["suggestion"]) for row in throws)
    totals = [Total("Points of the decided darts", "sum"), Total("Darts", "count")]
    if throws:
        totals += [Total("Decided by the cameras", fixed=f"{read} of {len(throws)}"),
                   Total("Highest dart", "max"),
                   Total("Best turn with all its points", "best_group"),
                   Total("Average of those turns", "mean_group")]
    return write_logbook(
        out, page, length,
        [entry(row, tips[row["frame"]], shots.get(row["frame"], ())) for row in throws],
        totals=totals, value=Value("Points", digits=0, fixable=True), group="Turn",
        noun=("dart", "darts"), addable=True, people=People("Player"),
        sessions=Sessions("session", "sessions"))
