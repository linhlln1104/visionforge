"""Model-free logic of the defect inspection: finding parts on the belt, cropping them the same
way every time, turning a patch-distance map into a score, a heat map and a verdict, and the
book of inspected parts (yield, re-labelling at another threshold).

Everything here works on numpy arrays and plain numbers, so it is unit-tested without the
network, the weights or a video (``tests/test_defect_inspection.py``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

Box = tuple[int, int, int, int]
"""``x0, y0, x1, y1`` in pixels (``x1``, ``y1`` exclusive)."""


# --------------------------------------------------------------------------- one part's score


@dataclass
class PartScore:
    """What the anomaly model says about one cropped part."""

    score: float
    """Largest patch distance to the good parts, inside the product mask."""
    heat: np.ndarray
    """``(H, W)`` float32 heat map at the crop's size (patch distances, smoothed)."""
    peak: tuple[int, int]
    """``x, y`` of the hottest point inside the product mask, in crop pixels."""


def product_pixels(image: np.ndarray, min_gray: int = 120, grow_px: int = 0,
                   min_blob: float = 0.005) -> np.ndarray:
    """``(H, W)`` uint8 mask of the product in pixels: the bright objects, filled.

    Pixels brighter than ``min_gray`` (the candles of the sample, on a dark cloth), opened
    with a 5 x 5 kernel; every blob of at least ``min_blob`` of the image is filled inside
    its outline (the dark wick in the middle of a candle belongs to it) and the rest - lint,
    a bright speck on the cloth - is dropped. ``grow_px`` widens the objects by that many
    pixels on every side. All zero when nothing qualifies.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    bright = (gray > min_gray).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    out = np.zeros_like(bright)
    for k in range(1, count):
        if stats[k, cv2.CC_STAT_AREA] < min_blob * bright.size:
            continue
        outline, _ = cv2.findContours((labels == k).astype(np.uint8), cv2.RETR_EXTERNAL,
                                      cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, outline, -1, 1, -1)
    if grow_px > 0 and out.any():
        size = 2 * int(grow_px) + 1
        out = cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    return out


def product_mask(image: np.ndarray, grid_hw: tuple[int, int], min_gray: int = 120,
                 grow_px: int = 0, min_blob: float = 0.005) -> np.ndarray:
    """Which patches of the ``grid_hw`` grid belong to the product (``(h, w)`` bools).

    A patch counts when any pixel of it is product (:func:`product_pixels`), so the patches
    on a candle's rim count, and the cloth around it - where lint and threads made good
    trays score like defects - does not. ``min_gray <= 0`` turns the mask off (every patch
    counts). If no product is found, every patch counts too, so a part that is all dark is
    still inspected.
    """
    grid_h, grid_w = int(grid_hw[0]), int(grid_hw[1])
    if min_gray <= 0:
        return np.ones((grid_h, grid_w), bool)
    pixels = product_pixels(image, min_gray, grow_px, min_blob)
    mask = cv2.resize(pixels.astype(np.float32), (grid_w, grid_h),
                      interpolation=cv2.INTER_AREA) > 0
    return mask if mask.any() else np.ones((grid_h, grid_w), bool)


def heat_map(patch_map: np.ndarray, size_wh: tuple[int, int], sigma: float = 4.0) -> np.ndarray:
    """The patch-distance grid brought to ``size_wh`` pixels and smoothed (Gaussian ``sigma``)."""
    width, height = int(size_wh[0]), int(size_wh[1])
    heat = cv2.resize(patch_map.astype(np.float32), (width, height),
                      interpolation=cv2.INTER_LINEAR)
    if sigma > 0:
        kernel = int(round(sigma * 4)) | 1
        heat = cv2.GaussianBlur(heat, (kernel, kernel), sigma)
    return heat


def masked_peak(patch_map: np.ndarray, mask: np.ndarray,
                heat: np.ndarray) -> tuple[float, tuple[int, int]]:
    """``(score, (x, y))``: the largest patch distance inside ``mask``, and where the smoothed
    ``heat`` is highest inside the mask (in heat-map pixels)."""
    if mask.shape != patch_map.shape:
        raise ValueError(f"mask {mask.shape} and patch map {patch_map.shape} differ")
    score = float(patch_map[mask].max()) if mask.any() else float(patch_map.max())
    height, width = heat.shape
    big = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
    inside = np.where(big > 0, heat, -np.inf)
    y, x = np.unravel_index(int(np.argmax(inside)), inside.shape)
    return score, (int(x), int(y))


def calibrated_threshold(calibration_scores: Sequence[float], margin: float = 1.0,
                         fixed: float | None = None) -> float:
    """The reject threshold: ``fixed`` if given, otherwise the highest score among held-out
    good parts times ``margin`` (each scored by a bank that never saw it, see
    :func:`calibration_folds`). No defective example is needed to set it."""
    if fixed is not None:
        return float(fixed)
    if len(calibration_scores) == 0:
        raise ValueError("no calibration scores: hold out at least one good image")
    return float(max(calibration_scores)) * float(margin)


def calibration_outlier(scores: Sequence[float], ratio: float = 1.15) -> int | None:
    """Index of the held-out good image that alone sets the threshold, if it is more than
    ``ratio`` times the next highest score (worth a look: a blemish on a "good" part, or a
    part unlike the others). ``None`` when the top scores are close or there are fewer than 3.
    """
    if len(scores) < 3:
        return None
    order = np.argsort(np.asarray(scores, float))
    top, second = float(scores[order[-1]]), float(scores[order[-2]])
    return int(order[-1]) if second > 0 and top > ratio * second else None


def calibration_folds(names: Sequence[str], folds: int) -> list[list[str]]:
    """Sorted ``names`` dealt into ``folds`` groups (image ``j`` goes to group ``j % folds``).

    Each group is held out once: a bank taught on the other groups scores it, so every good
    image gets a score from a bank that never saw it, and the threshold rests on all of them
    instead of a few set aside. Dealing (rather than cutting into blocks) spreads images
    taken one after another over all groups. At most one group per image; at least two
    images are needed.
    """
    ordered = sorted(names)
    if len(ordered) < 2:
        raise ValueError("need at least two good images: one to teach, one to set the threshold")
    if folds < 2:
        raise ValueError("calibration needs at least 2 folds")
    folds = min(int(folds), len(ordered))
    return [ordered[k::folds] for k in range(folds)]


def auroc(good: Sequence[float], bad: Sequence[float]) -> float:
    """Area under the ROC curve: the chance a defective part scores above a good one
    (ties count half)."""
    good, bad = np.asarray(good, float), np.asarray(bad, float)
    if len(good) == 0 or len(bad) == 0:
        raise ValueError("auroc needs good and defective scores")
    greater = (bad[:, None] > good[None, :]).sum()
    ties = (bad[:, None] == good[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(good) * len(bad)))


# --------------------------------------------------------------------------- finding parts


def estimate_belt_bgr(frame: np.ndarray, zone_mask: np.ndarray | None = None,
                      bins: int = 16) -> tuple[int, int, int]:
    """The belt's colour: the median of the most common colour bin inside the zone.

    Run on a frame where the belt is mostly empty (the first frame of the sample).
    """
    pixels = frame.reshape(-1, 3) if zone_mask is None else frame[zone_mask > 0]
    if len(pixels) == 0:
        raise ValueError("the belt zone holds no pixels")
    step = 256 // bins
    codes = (pixels[:, 0] // step).astype(np.int32) * bins * bins \
        + (pixels[:, 1] // step).astype(np.int32) * bins + (pixels[:, 2] // step)
    common = np.bincount(codes).argmax()
    chosen = pixels[codes == common]
    return tuple(int(v) for v in np.median(chosen, axis=0))  # type: ignore[return-value]


def find_parts(frame: np.ndarray, belt_bgr: Sequence[int], tolerance: float,
               zone_mask: np.ndarray | None = None, min_area: int = 1,
               open_px: int = 9) -> list[Box]:
    """Boxes of the blobs of at least ``min_area`` pixels, see :func:`find_blobs`."""
    return [box for box, _ in find_blobs(frame, belt_bgr, tolerance, zone_mask, min_area,
                                         open_px)]


def find_blobs(frame: np.ndarray, belt_bgr: Sequence[int], tolerance: float,
               zone_mask: np.ndarray | None = None, min_area: int = 1,
               open_px: int = 9) -> list[tuple[Box, int]]:
    """Box and area (pixels) of the blobs that differ from the belt colour inside the zone.

    A pixel belongs to a part when its colour is more than ``tolerance`` away from the belt
    (sum of the three channel differences). Thin noise is removed with an opening of
    ``open_px``; blobs smaller than ``min_area`` pixels are dropped. Sorted left to right.
    """
    belt = np.empty_like(frame)
    belt[:] = np.asarray(belt_bgr, np.uint8)
    difference = cv2.transform(cv2.absdiff(frame, belt), np.ones((1, 3), np.float32))
    mask = cv2.threshold(difference, float(tolerance), 1, cv2.THRESH_BINARY)[1].astype(np.uint8)
    if zone_mask is not None:
        mask = cv2.bitwise_and(mask, (zone_mask > 0).astype(np.uint8))
    if open_px > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((open_px, open_px), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    blobs = []
    for k in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[k])
        if area >= min_area:
            blobs.append(((x, y, x + w, y + h), area))
    return sorted(blobs)


EDGE_SLACK_PX = 2       # a box this close to the edge of the view counts as touching it


def cut_sides(box: Box, view: Box) -> tuple[bool, bool, bool, bool]:
    """Which sides (left, top, right, bottom) of ``box`` touch the edge of ``view``: there the
    part may go on out of sight, so that side of the box is not the side of the part."""
    return (box[0] <= view[0] + EDGE_SLACK_PX, box[1] <= view[1] + EDGE_SLACK_PX,
            box[2] >= view[2] - EDGE_SLACK_PX, box[3] >= view[3] - EDGE_SLACK_PX)


def whole_box(box: Box, inspected: Box, view: Box) -> Box:
    """``box`` with the side cut off by the edge of ``view`` put back where the part really
    ends, even outside the picture.

    The part has the size it had when it was ``inspected``, so the hidden side is that far
    from the side still in sight. A direction with both sides in sight, or both cut off, is
    left as it is.
    """
    left, top, right, bottom = cut_sides(box, view)
    width, height = inspected[2] - inspected[0], inspected[3] - inspected[1]
    x0, y0, x1, y1 = box
    if left != right:
        x0, x1 = (x1 - width, x1) if left else (x0, x0 + width)
    if top != bottom:
        y0, y1 = (y1 - height, y1) if top else (y0, y0 + height)
    return x0, y0, x1, y1


def leaving_box(last: Box, blobs: Sequence[Box], view: Box) -> Box | None:
    """The blob that is what remains of a part leaving the picture, or ``None``.

    ``last`` is the part's box one frame earlier. Both must touch the same edge of ``view``;
    of several such blobs the one overlapping ``last`` most is taken.
    """
    best, best_overlap = None, 0
    for blob in blobs:
        if not any(a and b for a, b in zip(cut_sides(last, view), cut_sides(blob, view),
                                           strict=True)):
            continue
        overlap = max(0, min(last[2], blob[2]) - max(last[0], blob[0])) \
            * max(0, min(last[3], blob[3]) - max(last[1], blob[1]))
        if overlap > best_overlap:
            best, best_overlap = blob, overlap
    return best


def size_ok(box: Box, part_wh: tuple[int, int], tolerance: float) -> bool:
    """True when the box is within ``tolerance`` (a fraction) of the taught part size."""
    width, height = box[2] - box[0], box[3] - box[1]
    return abs(width / part_wh[0] - 1) <= tolerance and abs(height / part_wh[1] - 1) <= tolerance


def crop_corner(box: Box | Sequence[float], size_wh: tuple[int, int],
                trim: int = 0) -> tuple[int, int]:
    """Top-left corner, in frame pixels, of the crop :func:`centred_crop` cuts for ``box``."""
    centre_x = (float(box[0]) + float(box[2])) / 2
    centre_y = (float(box[1]) + float(box[3])) / 2
    return (int(round(centre_x - int(size_wh[0]) / 2)) + trim,
            int(round(centre_y - int(size_wh[1]) / 2)) + trim)


def centred_crop(frame: np.ndarray, box: Box | Sequence[float], size_wh: tuple[int, int],
                 trim: int = 0) -> tuple[np.ndarray, tuple[int, int]]:
    """A ``size_wh`` crop centred on ``box``, then ``trim`` pixels shaved off every side.

    Every part is cut to the same size, whatever its box, so a part and the taught images
    line up; the trim keeps a sliver of belt out of the crop (one or two pixels of belt at
    the edge were enough to push good parts over the threshold). Where the crop leaves the
    frame it is filled by repeating the edge. Returns the crop and its top-left corner in
    frame pixels.
    """
    width, height = int(size_wh[0]), int(size_wh[1])
    x0, y0 = crop_corner(box, size_wh, trim)
    inner_w, inner_h = width - 2 * trim, height - 2 * trim
    if inner_w <= 0 or inner_h <= 0:
        raise ValueError(f"trim {trim} leaves nothing of a {width} x {height} crop")
    frame_h, frame_w = frame.shape[:2]
    pad_left, pad_top = max(0, -x0), max(0, -y0)
    pad_right, pad_bottom = max(0, x0 + inner_w - frame_w), max(0, y0 + inner_h - frame_h)
    crop = frame[max(0, y0):min(frame_h, y0 + inner_h), max(0, x0):min(frame_w, x0 + inner_w)]
    if pad_left or pad_top or pad_right or pad_bottom:
        crop = cv2.copyMakeBorder(crop, pad_top, pad_bottom, pad_left, pad_right,
                                  cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(crop), (x0, y0)


def trimmed(image: np.ndarray, trim: int) -> np.ndarray:
    """``image`` without ``trim`` pixels on every side (the teaching images get the same cut
    as the crops from the video)."""
    if trim <= 0:
        return image
    return image[trim:image.shape[0] - trim, trim:image.shape[1] - trim]


# --------------------------------------------------------------------------- drawing


def heat_overlay(image: np.ndarray, heat: np.ndarray, threshold: float, floor: float = 0.6,
                 opacity: float = 0.6) -> np.ndarray:
    """``image`` with the heat map blended in where it matters.

    Values from ``floor * threshold`` up to ``threshold`` fade in from transparent blue to
    opaque red; at and above the threshold the overlay is red at full ``opacity``. A good
    part therefore stays almost untouched, and a defect shows as a red blob.
    """
    low = floor * threshold
    level = np.clip((heat - low) / max(1e-6, threshold - low), 0.0, 1.0)
    colours = cv2.applyColorMap((level * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = (level * opacity)[..., None]
    blended = image.astype(np.float32) * (1 - alpha) + colours.astype(np.float32) * alpha
    return blended.astype(np.uint8)


# --------------------------------------------------------------------------- the book


@dataclass
class Inspection:
    """One inspected part."""

    part: int
    frame: int
    time_s: float
    track_id: int
    score: float
    threshold: float
    peak_x: int
    peak_y: int
    box: Box
    size_ok: bool = True
    reasons: list[str] = field(default_factory=list)

    @property
    def rejected(self) -> bool:
        return bool(self.reasons)

    def row(self) -> dict:
        x0, y0, x1, y1 = self.box
        return {"part": self.part, "time_s": round(self.time_s, 2), "frame": self.frame,
                "track_id": self.track_id, "score": round(self.score, 3),
                "threshold": round(self.threshold, 3),
                "ratio": round(self.score / self.threshold, 3) if self.threshold else None,
                "verdict": "reject" if self.rejected else "pass",
                "reasons": "+".join(self.reasons), "peak_x": self.peak_x, "peak_y": self.peak_y,
                "box_w": x1 - x0, "box_h": y1 - y0}


def reasons_for(score: float, threshold: float, size_fits: bool) -> list[str]:
    """Why a part is rejected (empty: it passes). ``score``: the anomaly score is above the
    threshold; ``size``: its outline is not the size of a good part (broken, two parts
    touching, something else on the belt)."""
    reasons = []
    if score > threshold:
        reasons.append("score")
    if not size_fits:
        reasons.append("size")
    return reasons


class InspectionBook:
    """Every part inspected in a run, and the yield."""

    def __init__(self) -> None:
        self.parts: list[Inspection] = []

    def add(self, frame: int, time_s: float, track_id: int, score: float, threshold: float,
            peak: tuple[int, int], box: Box, size_fits: bool = True) -> Inspection:
        record = Inspection(len(self.parts) + 1, frame, time_s, track_id, float(score),
                            float(threshold), int(peak[0]), int(peak[1]),
                            tuple(int(v) for v in box),  # type: ignore[arg-type]
                            size_fits, reasons_for(score, threshold, size_fits))
        self.parts.append(record)
        return record

    def counts(self, threshold: float | None = None) -> dict:
        """Inspected, passed, rejected and the yield; at ``threshold`` if given (re-labels
        the stored scores without running anything again)."""
        rejected = sum(bool(self._reasons(p, threshold)) for p in self.parts)
        inspected = len(self.parts)
        return {"inspected": inspected, "passed": inspected - rejected, "rejected": rejected,
                "yield_pct": round(100 * (inspected - rejected) / inspected, 1)
                if inspected else None}

    def rows(self, threshold: float | None = None) -> list[dict]:
        out = []
        for part in self.parts:
            row = part.row()
            if threshold is not None:
                reasons = self._reasons(part, threshold)
                row.update(threshold=round(threshold, 3),
                           ratio=round(part.score / threshold, 3) if threshold else None,
                           verdict="reject" if reasons else "pass", reasons="+".join(reasons))
            out.append(row)
        return out

    @staticmethod
    def _reasons(part: Inspection, threshold: float | None) -> list[str]:
        if threshold is None:
            return part.reasons
        return reasons_for(part.score, threshold, part.size_ok)

    def as_dicts(self) -> list[dict]:
        return [asdict(part) for part in self.parts]
