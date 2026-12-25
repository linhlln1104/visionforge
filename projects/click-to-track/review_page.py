"""The check of the masks: one record per object with its area over time, the stretches in which it
was lost or its mask looks wrong, and corrections pulled as a box on the frame
(``core/review_table.py``).

The stretches are the project's own flags (:class:`logic.ObjectLog`): lost intervals, jumps, sudden
changes of size, returns far from where the object was. A box pulled on the page becomes the lines
the config and the command line already take for a correction.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from logic import LostInterval, ObjectLog, PixelPrompt, Suspect, command_flags

from core.logbook import Curve
from core.review_table import (
    Answer,
    BoxTool,
    DrawnBox,
    Group,
    LayerClip,
    Mask,
    Masks,
    Recipe,
    ReviewPage,
    Stretch,
    View,
    run_command,
    write_review,
)

CORRECTION = "correction"
JOIN_S = 0.5
"""Flags of one object this close in time are one place to look at."""
PICTURES = 6

Box = Sequence[float]


@dataclass
class Trouble:
    """A stretch of one object with everything that was flagged in it."""

    first: int
    last: int
    lost: list[LostInterval] = field(default_factory=list)
    flags: list[Suspect] = field(default_factory=list)

    def reason(self, fps: float) -> str:
        parts = [f"lost for {gap.frames / fps:.1f} s" + (", until the end" * gap.until_end)
                 for gap in self.lost]
        for flag in self.flags:
            text = flag.detail.split(" (frame")[0]
            parts.append(text.replace("centroid moved", "the mask moved")
                         .replace("mask grew", "the mask grew")
                         .replace("mask shrank", "the mask shrank"))
        return "; ".join(parts[:4]) + (f"; {len(parts) - 4} more flags" if len(parts) > 4 else "")

    def moments(self) -> list[tuple[int, str]]:
        found = [(gap.start, "lost") for gap in self.lost]
        found += [(flag.frame, {"reappear": "back", "area": "size"}.get(flag.reason, flag.reason))
                  for flag in self.flags]
        return sorted(found)


def troubles(log: ObjectLog, fps: float) -> list[Trouble]:
    """The flags of one object, those close together as one. Call it after ``log.close()``."""
    pieces = [Trouble(gap.start, gap.end, lost=[gap]) for gap in log.lost]
    pieces += [Trouble(max(0, flag.frame - 1), flag.frame, flags=[flag]) for flag in log.suspects]
    found: list[Trouble] = []
    for piece in sorted(pieces, key=lambda piece: (piece.first, piece.last)):
        if found and piece.first - found[-1].last <= JOIN_S * fps:
            old = found[-1]
            old.last = max(old.last, piece.last)
            old.lost += piece.lost
            old.flags += piece.flags
        else:
            found.append(piece)
    return found


def seen(rows: Sequence[Mapping]) -> dict[int, tuple[float, float, float, float]]:
    return {row["frame"]: (row["x1"], row["y1"], row["x2"], row["y2"])
            for row in rows if row["visible"]}


def beside(boxes: Mapping[int, Box], areas: Mapping[int, int], trouble: Trouble, fps: float
           ) -> list[tuple[int, Box]]:
    """Where to look: the object's last box before (or at the start of) the stretch and its next
    one, as far as there are any. An object that is being hidden shrinks to a corner of itself
    first, so a box of at least half its usual size is taken if there is one within a second."""
    usual = statistics.median(areas.values()) if areas else 0

    def pick(frames: list[int]) -> set[int]:
        near = [frame for frame in frames if abs(frame - frames[0]) <= fps]
        return set([frame for frame in near if areas[frame] >= usual / 2][:1] or near[:1])

    before = pick(sorted((frame for frame in boxes if frame <= trouble.first), reverse=True))
    after = pick(sorted(frame for frame in boxes if frame >= trouble.last))
    return [(frame, boxes[frame]) for frame in sorted(before | after)]


def telling(boxes: Mapping[int, Box], areas: Mapping[int, int], count: int = PICTURES) -> list[int]:
    """Frames that show an object: the first and the last one, its largest, and some evenly
    between."""
    frames = sorted(boxes)
    if not frames:
        return []
    chosen = {frames[0], frames[-1], max(frames, key=areas.get)}
    steps = [frames[round(k * (len(frames) - 1) / (count - 1))] for k in range(count)]
    for frame in steps:
        if len(chosen) < count + 1:
            chosen.add(frame)
    return sorted(chosen)


def recipes(config, prompts: Sequence[PixelPrompt], size_wh: tuple[int, int], from_app: bool
            ) -> list[Recipe]:
    """The corrections as text the project takes. Corrections by points stay as they are: they are
    repeated in the config text, and the command line has no flag for them."""
    points = [item for item in config.corrections if item.include or item.exclude]
    found = []
    if not from_app:
        units = config.objects.units
        kept = "".join("  - " + yaml.safe_dump(item.model_dump(exclude_defaults=True, mode="json"),
                                               default_flow_style=True, width=1000)
                       for item in points)
        found.append(Recipe(
            "For the config", "corrections:\n" + kept,
            "  - {frame: {frame}, object: {target}, box: [{x0}, {y0}, {x1}, {y1}]}\n", units))
    if from_app or not points:
        default = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text("utf-8"))
        same = not from_app and default["objects"]["boxes"] == [list(b) for b in
                                                                config.objects.boxes] \
            and not config.objects.clicks
        flags = "" if same else command_flags(prompts, [], *size_wh)
        if config.model.imgsz != default["model"]["imgsz"]:
            flags = f"{flags} --imgsz {config.model.imgsz}".strip()
        found.append(Recipe("For the command line",
                            run_command("click-to-track", config.source, flags).rstrip(),
                            " --correct {frame}:{target}:{x0},{y0},{x1},{y1}"))
    return found


def write(out: Path, page: ReviewPage, clip: LayerClip, config, *, logs: Sequence[ObjectLog],
          names: Sequence[str], colours: Sequence[str], rows: Sequence[Mapping],
          prompts: Sequence[PixelPrompt], applied: Sequence[Mapping], fps: float,
          size_wh: tuple[int, int], from_app: bool) -> dict[str, Path]:
    """``clip``: the original and the packed masks. ``applied``: the corrections this run used."""
    groups, stretches, curves = [], [], []
    for log, name in zip(logs, names, strict=True):
        own = [row for row in rows if row["object"] == log.number]
        boxes, areas = seen(own), {row["frame"]: row["area_px"] for row in own if row["visible"]}
        pictures = [(frame, clip.small(frame, boxes[frame], width=200))
                    for frame in telling(boxes, areas)]
        lost = sum(gap.frames for gap in log.lost)
        times = f"{len(log.lost)} time{'s' if len(log.lost) != 1 else ''}"
        median = int(statistics.median(areas.values())) if areas else 0
        groups.append(Group(
            str(log.number), name, curve=len(curves), mask=log.number - 1, pictures=pictures,
            facts={"Seen on": f"{log.visible_frames} of {log.frames} frames",
                   "Lost": f"{times}, {lost / fps:.2f} s" if lost else "never",
                   "Usual size": f"{median:,} px", "Path": f"{round(log.path_px):,} px"}))
        curves.append(Curve(f"Size of {name}", "px", [
            (row["frame"] / fps, float(row["area_px"]) if row["visible"] else None)
            for row in own], digits=0))
        for trouble in troubles(log, fps):
            where = beside(boxes, areas, trouble, fps)
            stretches.append(Stretch(
                id=f"o{log.number}-{trouble.first}", title="", group=str(log.number),
                first=trouble.first, last=trouble.last,
                at=trouble.lost[0].start if trouble.lost else trouble.flags[0].frame,
                doubt=trouble.reason(fps), moments=trouble.moments(),
                where=[(frame, *box) for frame, box in where],
                picture=clip.small(where[0][0] if where else trouble.first,
                                   where[0][1] if where else None)))
    stretches.sort(key=lambda stretch: (stretch.first, stretch.last))
    for number, stretch in enumerate(stretches, start=1):
        stretch.title = f"Place {number}"
    used = [DrawnBox(kind=CORRECTION, first=item["frame"], last=item["frame"],
                     boxes=[(item["frame"], *item["box_px"])], target=str(item["object"]))
            for item in applied if item["box_px"] is not None and item["frame"] < clip.frames]
    return write_review(
        out, page, clip, source=config.source.name, stretches=stretches, groups=groups,
        curves=curves, noun=("place", "places"),
        views=[View("Original"), View("Masks", show="marked"),
               View("Only the objects", show="cutout")],
        masks=Masks(1, [Mask(name, colour) for name, colour in zip(names, colours, strict=True)]),
        answers=[Answer("Fine"), Answer("Wrong", settles=False, asks_box=True)],
        tools=[BoxTool(CORRECTION, "Correct", "Correction", spans=False, target=True, from_frame=1,
                       help="Go to a frame that shows the object and pull a box around it.")],
        recipes=recipes(config, prompts, size_wh, from_app), boxes=used,
        facts=[(len(logs), "objects followed"), (len(applied), "corrections used")],
        blind="These are the places the program flagged itself. A mask that slides slowly onto "
              "something else is not flagged.")
