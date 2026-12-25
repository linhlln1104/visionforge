"""The lesson: tasks with a guess first, the cut played as the answer, a page for the teacher with
the votes of the class, and a worksheet with a net to fold.

Written as ``<stem>_lesson.html`` (``lesson.html``) when the config has a ``page:`` section. The
page knows no geometry of its own: every section on it, every length, area and right answer is
worked out here with ``logic.cut``. The recording goes in as a close-up of the marker with the
camera of each frame, so that the cube stands on the paper with any cut a person chooses.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from drawing import on_marker
from logic import EDGES, POINTS, area, cut
from pydantic import Field

from core.config import StrictModel
from core.recording import PageClip, write_page

TEMPLATE = Path(__file__).with_name("lesson.html")
STEP = 0.01
DIRECTIONS = {
    "corner": ("Corner to corner", (1, 1, 1)),
    "level": ("Level with a face", (0, 0, 1)),
    "upright": ("Upright", (1, 1, 0)),
    "tilted": ("Tilted", (2, 1, 1)),
}
"""The ways to cut on the page: ``n`` of the plane ``n . p = d``."""


class LessonPage(StrictModel):
    """The lesson."""

    title: str = ""
    note: str = ""
    """Shown under the title: where the recording is from, its licence. Web addresses become
    links."""
    width: int = Field(520, ge=160)
    """Side of the close-up of the marker."""
    crf: int = Field(29, ge=0, le=51)
    embed_mb: float = Field(20.0, ge=0)


# ---------------------------------------------------------------------------- the cuts

def side_lengths(planar: np.ndarray) -> np.ndarray:
    return np.linalg.norm(planar - np.roll(planar, -1, axis=0), axis=1)


def shape(planar: np.ndarray) -> str:
    """What a section is called, from its corners in order."""
    n = len(planar)
    if n < 3:
        return ("nothing", "point", "line")[n]
    sides = side_lengths(planar)
    even = np.ptp(sides) < 1e-6
    if n == 3:
        close = min(abs(sides - np.roll(sides, 1))) < 1e-6
        return "equilateral triangle" if even else "isosceles triangle" if close else "triangle"
    if n == 4:
        ahead = np.roll(planar, -1, axis=0) - planar
        straight = np.abs(np.sum(ahead * np.roll(ahead, 1, axis=0), axis=1)).max() < 1e-6
        if straight:
            return "square" if even else "rectangle"
        opposite = np.abs(ahead + np.roll(ahead, 2, axis=0)).max() < 1e-6
        return "rhombus" if even else "parallelogram" if opposite else "quadrilateral"
    reach = np.linalg.norm(planar - planar.mean(axis=0), axis=1)
    name = {5: "pentagon", 6: "hexagon"}[n]
    return f"regular {name}" if even and np.ptp(reach) < 1e-6 else name


def turns(normal: Sequence[float]) -> list[float]:
    """Positions where the plane passes a corner of the cube: only there can the number of sides
    change."""
    return np.unique(np.round(POINTS @ np.array(normal, float), 9)).tolist()


def all_cuts() -> dict:
    """Every section the page can show, in steps of ``STEP``."""
    result = {}
    for key, (name, normal) in DIRECTIONS.items():
        top = turns(normal)[-1]
        steps = []
        for k in range(round(top / STEP) + 1):
            xyz, uv = cut(round(k * STEP, 10), normal)
            steps.append([shape(uv), round(area(uv), 8) if len(uv) > 2 else 0.0,
                          np.round(xyz, 4).tolist(), np.round(uv, 4).tolist()])
        result[key] = {"name": name, "normal": list(normal), "top": top, "turns": turns(normal),
                       "steps": steps}
    return result


# ---------------------------------------------------------------------------- the net

def net_faces() -> list[dict]:
    """The six faces of the cube laid flat, one unit each, seen from outside. ``at``: the lower
    left corner on the paper; ``origin``, ``right``, ``up``: the same corner and directions on
    the cube."""
    def face(at, origin, right, up):
        return {"at": at, "origin": np.array(origin, float), "right": np.array(right, float),
                "up": np.array(up, float)}

    return [face((1, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0)),   # z = 0
            face((1, 0), (1, 0, 1), (-1, 0, 0), (0, 0, -1)),  # y = 0
            face((1, 2), (1, 1, 0), (-1, 0, 0), (0, 0, 1)),   # y = 1
            face((0, 1), (1, 0, 1), (0, 0, -1), (0, 1, 0)),   # x = 1
            face((2, 1), (0, 0, 0), (0, 0, 1), (0, 1, 0)),    # x = 0
            face((1, 3), (1, 1, 1), (-1, 0, 0), (0, -1, 0))]  # z = 1


def on_net(face: dict, point: np.ndarray) -> list[float]:
    offset = np.asarray(point, float) - face["origin"]
    return [round(float(face["at"][0] + offset @ face["right"]), 4),
            round(float(face["at"][1] + offset @ face["up"]), 4)]


def on_face(face: dict, point: np.ndarray) -> bool:
    return abs((np.asarray(point, float) - face["origin"])
               @ np.cross(face["right"], face["up"])) < 1e-9


def net() -> dict:
    """Outline, folds and glue tabs of the net, and where the corner (0, 0, 0) lies."""
    found: dict[tuple, list] = {}
    for face in net_faces():
        corners = [face["origin"], face["origin"] + face["right"],
                   face["origin"] + face["right"] + face["up"], face["origin"] + face["up"]]
        for a, b in zip(corners, corners[1:] + corners[:1], strict=True):
            edge = tuple(sorted((tuple(a), tuple(b))))
            found.setdefault(edge, []).append([on_net(face, a), on_net(face, b)])
    folds, outline, tabs = [], [], []
    for one, other in found.values():
        if sorted(one) == sorted(other):
            folds.append(one)
        else:
            outline += [one, other]
            tabs.append(one)
    start = [on_net(face, np.zeros(3)) for face in net_faces() if on_face(face, np.zeros(3))]
    return {"folds": folds, "outline": outline, "tabs": tabs,
            "start": [list(p) for p in sorted({tuple(p) for p in start})]}


def cut_on_net(level: float, normal: Sequence[float]) -> list:
    """The lines a cut leaves on the faces of the net."""
    xyz, _ = cut(level, normal)
    lines = []
    for a, b in zip(xyz, np.roll(xyz, -1, axis=0), strict=True):
        lines += [[on_net(face, a), on_net(face, b)] for face in net_faces()
                  if on_face(face, a) and on_face(face, b)]
    return lines


# ---------------------------------------------------------------------------- the tasks

def choice(values: Sequence[float], answer: float, text: str = "{:.2f}") -> tuple[list[str], int]:
    """The options as text and the place of the right one. Exactly one may be right."""
    right = [i for i, value in enumerate(values) if abs(value - answer) < 1e-6]
    if len(right) != 1:
        raise ValueError(f"{answer} is in {values} {len(right)} times")
    return [text.format(value) for value in values], right[0]


def names(values: Sequence[str], answer: str) -> tuple[list[str], int]:
    right = [i for i, value in enumerate(values) if value.lower() in answer.split()]
    if len(right) != 1:
        raise ValueError(f"{answer} fits {len(right)} of {values}")
    return list(values), right[0]


def tasks() -> list[dict]:
    """The questions. What is right, and every number in the reasons, comes from ``cut``."""
    corner = DIRECTIONS["corner"][1]
    near, three, middle = (cut(d, corner) for d in (0.5, 1.0, 1.5))
    first = turns(corner)[1]
    levels = [round(k * STEP, 10) for k in range(round(turns(corner)[-1] / STEP) + 1)]
    areas = {d: area(uv) if len(uv := cut(d, corner)[1]) > 2 else 0.0 for d in levels}
    best = max(areas, key=areas.get)
    seen = sorted({len(cut(d, corner)[1]) for d in levels if areas[d]})
    upright = cut(1.0, DIRECTIONS["upright"][1])
    wide = sorted(set(np.round(side_lengths(upright[1]), 6)))
    shapes = ("Triangle", "Square", "Pentagon", "Hexagon")

    def side(section):
        return side_lengths(section[1])[0]

    def task(key, question, options, reason, direction, path, **more):
        return {"id": key, "question": question, "options": options[0], "right": options[1],
                "reason": reason, "direction": direction, "path": path, **more}

    line = [[0, 0, 0], [1, 1, 1]]
    return [
        task("near", "The cut is close to a corner and square to the line that runs to the "
             "opposite corner. Which shape do you get?", names(shapes, shape(near[1])),
             f"It meets only the three edges that start at the corner, each {near[0].max():.2f} "
             f"away from it. All sides are {side(near):.2f} long: an {shape(near[1])}.",
             "corner", [0, 0.5], line=line, dot=[0.5 / 3] * 3),
        task("middle", "Now the cut goes through the middle of the cube, square to the same line. "
             "Which shape do you get?", names(shapes, shape(middle[1])),
             f"It meets {len(middle[1])} edges, each in its middle. All sides are "
             f"{side(middle):.2f} long: a {shape(middle[1])}.",
             "corner", [0.5, 1.5], line=line, dot=[0.5] * 3),
        task("turn", "The cut slides from the corner (0) to the middle (1.5). At which position "
             "does the triangle end?", choice([0.5, 0.75, 1.0, 1.25], first),
             f"Up to {first:.2f} the cut meets three edges. At {first:.2f} it goes through three "
             f"corners of the cube, and right after that it meets six edges.",
             "corner", [0.2, 1.3, first], line=line),
        task("side", "At position 1 the cut goes through three corners. How long is a side of this "
             "triangle, when an edge of the cube is 1?",
             choice([1, 2 ** 0.5, 1.5, 3 ** 0.5], side(three)),
             f"Each side is the diagonal of a face: the square root of 2, {side(three):.2f}.",
             "corner", [0.5, 1.0], dots=[[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        task("area", "From position 0.5 to position 1 every side of the triangle doubles. How many "
             "times larger is its area?", choice([2, 3, 4, 8], areas[1.0] / areas[0.5], "{} times"),
             f"The area grows from {areas[0.5]:.3f} to {areas[1.0]:.3f}. Twice as long and twice "
             f"as high makes {areas[1.0] / areas[0.5]:.0f} times the area.",
             "corner", [0.5, 1.0], line=line),
        task("largest", "At which position is the cut largest?",
             choice([1.0, 1.25, 1.5, 2.0], best),
             f"At {best:.2f} the area is {areas[best]:.3f}. At 1.00 and at 2.00 it is only "
             f"{areas[1.0]:.3f}.", "corner", [0.5, 2.0, best], line=line),
        task("five", "Can this sliding cut ever have five sides?",
             (["Yes", "No"], 0 if 5 in seen else 1),
             f"From one corner to the other it has {' or '.join(map(str, seen))} sides. The cut "
             "leans the same way towards all three directions, so new sides come three at a time.",
             "corner", [0, 3], line=line,
             then={"text": "Show a cut with five sides", "direction": "tilted", "level": 1.5}),
        task("upright", "The cut stands upright and goes through two opposite edges of the cube. "
             "Which shape do you get?",
             names(("Square", "Rectangle", "Rhombus", "Triangle"), shape(upright[1])),
             f"Two sides are edges, {wide[0]:.2f} long, and two are diagonals of a face, "
             f"{wide[1]:.2f} long. So it is a {shape(upright[1])}, not a square.",
             "upright", [0.4, 1.0], edges=[[[1, 0, 0], [1, 0, 1]], [[0, 1, 0], [0, 1, 1]]]),
    ]


# ---------------------------------------------------------------------------- the recording

def cube_camera(view, camera: np.ndarray, window: tuple, size: int) -> np.ndarray:
    """A 3 x 4 matrix from the unit cube to the pixels of the close-up."""
    middle, reach = window
    scale = size / 2 / reach
    crop = np.array([[scale, 0, size / 2 - scale * middle[0]],
                     [0, scale, size / 2 - scale * middle[1]], [0, 0, 1]])
    corner = on_marker(np.zeros((1, 3)))[0]
    placed = np.eye(4)
    placed[:3, :3] = (on_marker(np.eye(3)) - corner).T
    placed[:3, 3] = corner
    rotation, move = view
    return crop @ camera @ np.column_stack([cv2.Rodrigues(rotation)[0], move.ravel()]) @ placed


def close_up(frame: np.ndarray, window: tuple, size: int) -> np.ndarray:
    middle, reach = window
    scale = size / 2 / reach
    matrix = np.float64([[scale, 0, size / 2 - scale * middle[0]],
                         [0, scale, size / 2 - scale * middle[1]]])
    return cv2.warpAffine(frame, matrix, (size, size), flags=cv2.INTER_AREA)


class PaperRecorder:
    """The marker close up, and where the cube stands on every frame."""

    def __init__(self, page: LessonPage, info, camera: np.ndarray) -> None:
        self.page = page
        self.size = page.width // 2 * 2
        self.rate = info.fps
        self.camera = camera
        self.clip = PageClip(replace(info, width=self.size, height=self.size), self.size,
                             info.fps, page.crf)
        width, height = info.width, info.height
        self.window = (np.array([width / 2, height / 2]), min(width, height) / 2)
        self.places: list[list[float] | None] = []

    def add(self, frame: np.ndarray, sample) -> None:
        place = None
        if sample.view is not None:
            middle = sample.points.mean(axis=0)
            corners = cv2.projectPoints(on_marker(POINTS), *sample.view, self.camera, None)[0]
            reach = max(3.1 * np.linalg.norm(sample.points - middle, axis=1).mean(),
                        1.09 * np.abs(corners.reshape(-1, 2) - middle).max())
            self.window = (middle, float(reach))
            place = [float(f"{value:.7g}") for value in cube_camera(
                sample.view, self.camera, self.window, self.size).ravel()]
        self.clip.add(close_up(frame, self.window, self.size), len(self.places))
        self.places.append(place)

    def data(self) -> dict:
        cuts = all_cuts()
        nets = [{"direction": key, "level": level, "lines": cut_on_net(level, cuts[key]["normal"])}
                for key, level in (("corner", 1.5), ("corner", 1.0), ("corner", 0.5),
                                   ("tilted", 1.5), ("upright", 1.0))]
        return {
            "title": self.page.title, "note": self.page.note,
            "size": self.size, "fps": self.rate, "places": self.places,
            "corners": POINTS.astype(int).tolist(), "edges": [list(edge) for edge in EDGES],
            "cuts": cuts, "step": STEP, "tasks": tasks(), "net": {**net(), "cuts": nets},
        }

    def write(self, out: Path) -> dict[str, Path]:
        return write_page(TEMPLATE, out, self.data(), self.clip.take(), self.page.embed_mb)
