"""Label a composite in the empty space around the actual silhouettes."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from logic import Patch

INK, LIGHT = (33, 26, 18), (238, 245, 246)
TEAL, AMBER = (200, 225, 82), (89, 186, 255)
COLOURS = [TEAL, (75, 190, 255), (255, 181, 151), (147, 238, 151),
           (237, 166, 255), (158, 245, 255), (137, 150, 255)]
FONT = cv2.FONT_HERSHEY_SIMPLEX
Rect = tuple[int, int, int, int]


@dataclass
class LayoutStats:
    mask_pixels: int = 0
    placed: int = 0
    omitted: int = 0
    on_vehicle: int = 0
    on_tag: int = 0
    conflict_frames: int = 0

    def record(self, masks: np.ndarray, plates: np.ndarray, omitted: int) -> None:
        hit = cv2.countNonZero(cv2.bitwise_and(masks, (plates != 0).astype(np.uint8)))
        stacked = int(np.count_nonzero(plates > 1))
        self.omitted += omitted
        self.on_vehicle += hit
        self.on_tag += stacked
        self.conflict_frames += int(hit > 0 or stacked > 0)

    def result(self) -> dict:
        return {"placed": self.placed, "omitted": self.omitted,
                "plate_on_mask_pixels": self.on_vehicle, "plate_on_plate_pixels": self.on_tag,
                "conflict_frames": self.conflict_frames}


def _slot(p: Patch, width: int, height: int, s: float, blocked: list[Rect],
          canvas: tuple[int, int]) -> Rect | None:
    """Prefer above, search on both sides, then below. Never cover a vehicle or another tag."""
    h, w = canvas
    margin = max(2, round(5*s))
    if width + 2*margin > w:
        return None
    gap = round(22*s)
    cx = (p.left + p.right) // 2
    for tier in range(8):
        for above in (True, False):
            y = (p.top - gap - height - tier*(height + margin) if above
                 else p.bottom + gap + tier*(height + margin))
            if y < 60*s or y + height > h - 60*s:
                continue
            for offset in (0, -.5, .5, -1, 1):
                x = max(margin, min(w - width - margin, round(cx + (offset-.5)*width)))
                if not any(x < r+margin and x+width+margin > lft and
                           y < b+margin and y+height+margin > t for lft, t, r, b in blocked):
                    return x, y, x+width, y+height
    return None


def compose(bg: np.ndarray, items: list[tuple[int, Patch]], index: int, frames: int,
            source_frames: int, fps: float, times: list[float], stats: LayoutStats) -> np.ndarray:
    """Paint leader lines and the top/bottom bars underneath the measured crops."""
    scene = bg.copy()
    h, w = scene.shape[:2]
    s = min(w / 1280, h / 720)
    occupied = np.zeros((h, w), np.uint8)
    plates = np.zeros_like(occupied)
    blocked = [(p.left, p.top, p.right, p.bottom) for _, p in items]
    tags = []
    # Colour is stable by vehicle. The amber flag means the silhouette may be incomplete.
    for key, p in sorted(items, key=lambda item: item[1].left):
        colour = COLOURS[key % len(COLOURS)]
        label = f"#{key}   {times[p.source]:05.2f}s"
        (tw, th), base = cv2.getTextSize(label, FONT, .59*s, 1)
        pad = max(2, round(12*s))
        flag = max(6, round(24*s)) if p.partial else 0
        box = _slot(p, tw+2*pad+flag, max(round(33*s), th+base+4), s, blocked, (h, w))
        if box is None:
            continue
        blocked.append(box)
        x, y, x2, y2 = box
        plates[y:y2, x:x2] += 1
        tags.append((box, label, th, base, colour, pad, flag))
        cx = (p.left+p.right)//2
        end = (cx, p.top-1 if y < p.top else p.bottom)
        cv2.line(scene, ((x+x2)//2, (y+y2)//2), end, colour, max(1, round(2*s)), cv2.LINE_AA)

    def text(label, x, y, colour=LIGHT, size=.64, bold=False):
        cv2.putText(scene, label, (round(x), round(y)), FONT, s*size, colour,
                    max(1, round(s*(2 if bold else 1))), cv2.LINE_AA)

    def bar(x, y, x2, y2, colour=INK):
        cv2.rectangle(scene, (round(x), round(y)), (round(x2), round(y2)), colour, -1)

    bar(0, 0, w, 56*s)
    text("COMPOSITE", 24*s, 38*s, TEAL, .78, True)
    text("Different times shown together", 221*s, 37*s)
    text(f"{source_frames/fps:.1f}s  >  {frames/fps:.1f}s", w-242*s, 38*s, LIGHT, .68, True)
    bar(0, h-54*s, w, h)
    text("Vehicle #   /   Original time", 24*s, h-18*s)
    text("!   Possible occlusion", 534*s, h-18*s, AMBER, .62, True)
    text(f"Replay   {index/fps:05.2f}s", w-228*s, h-18*s)
    bar(0, h-54*s, w*(index+1)/frames, h-51*s, TEAL)

    for key, p in items:
        roi = np.s_[p.top:p.bottom, p.left:p.right]
        stats.mask_pixels += cv2.countNonZero(cv2.bitwise_and(occupied[roi], p.mask))
        cv2.bitwise_or(occupied[roi], p.mask, dst=occupied[roi])
        cv2.copyTo(p.image, p.mask, scene[roi])
        contours = cv2.findContours(p.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(scene, contours, -1, COLOURS[key % len(COLOURS)], 1,
                         cv2.LINE_AA, offset=(p.left, p.top))

    for (x, y, x2, y2), label, th, base, colour, pad, flag in tags:
        # Clip glyphs to the reserved plate even for tiny inputs.
        tile = scene[y:y2, x:x2]
        tile[:] = INK
        tile[:, :max(1, round(4*s))] = colour
        baseline = (y2-y+th-base)//2
        cv2.putText(tile, label, (pad, baseline), FONT, .59*s, colour, 1, cv2.LINE_AA)
        if flag:
            tile[:, -flag:] = AMBER
            cv2.putText(tile, "!", (x2-x-flag+flag//3, baseline), FONT, .62*s, INK,
                        max(1, round(2*s)), cv2.LINE_AA)
    stats.placed += len(tags)
    stats.record(occupied, plates, len(items)-len(tags))
    return scene
