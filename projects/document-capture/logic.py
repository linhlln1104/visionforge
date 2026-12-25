"""Measure an upright page and select one stable frame. No labels or video I/O."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SIZE = (420, 594)
MIN_SHARPNESS = 3.9
MIN_LOCAL_PAGE = 3.4
MIN_EDGE_SUPPORT = 0.80
MAX_JUMP_PX = 55
MIN_DETAIL = 90
"""Variance of the Laplacian: below it a page, or a part of one, holds hardly any print."""
TRIM = 15
"""The print is measured without this rim of the straightened page."""


@dataclass(frozen=True, eq=False)
class Observation:
    quad: np.ndarray | None
    sharpness: float | None = None
    score: float = 0.0
    quality: str = "no_outline"
    edge_support: float = 1.0
    local_sharpness: float | None = None

    @property
    def rank(self) -> tuple[bool, float]:
        """Only fall back to local detail when no whole-page candidate survived."""
        return self.quality == "clear", self.score


@dataclass(frozen=True)
class Decision:
    chosen: int | None
    states: tuple[str, ...]

    @property
    def status(self):
        return "captured" if self.chosen is not None else "retake"


def decide(observations: list[Observation], *, baseline: bool = False) -> Decision:
    """Require two adjacent outlines. Keep the earlier of two equally strong candidates."""
    states = [item.quality for item in observations]
    chosen = None
    for i, item in enumerate(observations):
        if item.quad is None:
            continue
        if not baseline and item.edge_support < MIN_EDGE_SUPPORT:
            states[i] = "weak_edge"
            continue
        alternate = (
            not baseline
            and item.quality == "soft"
            and (item.sharpness or 0) >= MIN_LOCAL_PAGE
            and (item.local_sharpness or 0) >= MIN_SHARPNESS
        )
        if item.quality != "clear" and not alternate:
            continue
        states[i] = "unconfirmed"
        if i == 0 or i == len(observations) - 1:
            continue
        prev, nxt = observations[i - 1].quad, observations[i + 1].quad
        if prev is None or nxt is None:
            continue
        jump = max(np.linalg.norm(other - item.quad, axis=1).max() for other in (prev, nxt))
        if jump >= MAX_JUMP_PX:
            states[i] = "unstable"
            continue
        states[i] = "alternate" if alternate else "candidate"
        if chosen is None or item.rank > observations[chosen].rank:
            chosen = i
    return Decision(chosen, tuple(states))


def rectify(bgr: np.ndarray, quad: np.ndarray) -> np.ndarray:
    w, h = SIZE
    destination = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    matrix = cv2.getPerspectiveTransform(quad, destination)
    return cv2.warpPerspective(bgr, matrix, SIZE)


def order_corners(quad: np.ndarray) -> np.ndarray:
    # Upright sheets: preserve the two upper and two lower corners separately.
    y_sorted = quad[np.argsort(quad[:, 1])]
    tl, tr = sorted(y_sorted[:2], key=lambda p: p[0])
    bl, br = sorted(y_sorted[2:], key=lambda p: p[0])
    return np.float32([tl, tr, br, bl])


def find_page(frame: np.ndarray) -> np.ndarray | None:
    h, w = frame.shape[:2]
    if min(h, w) < 64:
        return None
    small = cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (5, 5), 1.25)
    edges = cv2.Canny(smooth, 20, 55)
    kernel = np.ones((5, 5), np.uint8)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    h, w = gray.shape

    def contours(image):
        found, _ = cv2.findContours(image, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for poly in found:
            area = cv2.contourArea(poly) / (h * w)
            if not 0.065 < area < 0.70:
                continue
            approx = cv2.approxPolyDP(poly, 0.025 * cv2.arcLength(poly, True), True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            quad = order_corners(approx[:, 0, :])
            if np.min(quad) < 4 or np.max(quad[:, 0]) >= w - 4 or np.max(quad[:, 1]) >= h - 4:
                continue
            sides = np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1)
            ratio = (sides[1] + sides[3]) / (sides[0] + sides[2])
            if not 0.44 < ratio < 1.15 or sides.min() / sides.max() < 0.36:
                continue
            fit = cv2.contourArea(quad) / (area * h * w)
            if not 0.86 < fit < 1.16:
                continue
            # Look for paper brighter than the surrounding band.
            mask = cv2.fillConvexPoly(np.zeros_like(gray), quad.astype(np.int32), 255)
            ring = np.ones((15, 15), np.uint8)
            inside = mask - cv2.erode(mask, ring)
            outside = cv2.dilate(mask, ring) - mask
            contrast = cv2.mean(gray, inside)[0] - cv2.mean(gray, outside)[0]
            if contrast > 10:
                yield area * (1 - abs(ratio - 0.71)), quad

    candidates = list(contours(edges))
    if not candidates:
        _, binary = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        candidates = list(contours(cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)))
    if not candidates:
        return None
    _, quad = max(candidates, key=lambda x: x[0])
    corners = quad * 2 + 0.5
    refined = cv2.cornerSubPix(
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), corners.copy(), (11, 11), (-1, -1), (3, 20, 0.01)
    )
    if np.linalg.norm(refined - corners, axis=1).max() <= 12:
        return refined
    return corners


def side_support(frame: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Fraction with colour contrast on the top, right, bottom and left side, without the tips."""
    vectors = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    normals = np.column_stack((-vectors[:, 1], vectors[:, 0])) / np.maximum(lengths, 1)
    offsets = normals * np.clip(lengths * 0.015, 4, 10)
    anchors = quad[:, None] + vectors[:, None] * np.linspace(0.08, 0.92, 20)[None, :, None]

    def sample(points):
        x, y = np.rint(points).astype(int).transpose(2, 0, 1)
        return frame[y.clip(0, frame.shape[0] - 1), x.clip(0, frame.shape[1] - 1)].astype(
            np.float32
        )

    inside = sample(anchors + offsets[:, None])
    outside = sample(anchors - offsets[:, None])
    desk = sample(anchors - 2.5 * offsets[:, None])
    contrast = np.linalg.norm(inside - outside, axis=2)
    # A smooth reflection can have large contrast but no distinct change at the boundary.
    gradient = np.linalg.norm(outside - desk, axis=2)
    supported = (contrast > 20) & (contrast > 1.5 * gradient)
    return supported.mean(axis=1)


def edge_support(frame: np.ndarray, quad: np.ndarray) -> float:
    """The share on the weakest side."""
    return float(side_support(frame, quad).min())


def tile_variance(image: np.ndarray) -> np.ndarray:
    """Variance in each tile of a 6 x 6 grid."""
    h, w = image.shape
    return image.reshape(6, h // 6, 6, w // 6).var(axis=(1, 3))


def local_detail(lap: np.ndarray, blurred_lap: np.ndarray) -> float | None:
    """80th percentile across detailed tiles, ignoring blank margins and isolated marks."""
    detail = tile_variance(lap)
    mask = detail > MIN_DETAIL
    if mask.sum() < 4:
        return None
    ratios = detail / np.maximum(1, tile_variance(blurred_lap))
    return float(np.percentile(ratios[mask], 80))


def observe(frame: np.ndarray) -> Observation:
    quad = find_page(frame)
    if quad is None:
        return Observation(None)
    page = cv2.cvtColor(rectify(frame, quad), cv2.COLOR_BGR2GRAY)[TRIM:-TRIM, TRIM:-TRIM]
    # Reblur ratio compensates for varying printed area and exposure.
    lap = cv2.Laplacian(page, cv2.CV_32F)
    detail = lap.var().item()
    softened = cv2.GaussianBlur(page, (3, 3), 1)
    blurred_lap = cv2.Laplacian(softened, cv2.CV_32F)
    sharpness = detail / max(1, blurred_lap.var().item())
    clipped = (page >= 252).mean()
    area = cv2.contourArea(quad) / (frame.shape[0] * frame.shape[1])
    if detail < MIN_DETAIL:
        state = "low_detail"
    elif clipped > 0.03 and page.mean() < 226:
        state = "clipped"
    elif sharpness < MIN_SHARPNESS:
        state = "soft"
    else:
        state = "clear"
    local = (
        local_detail(lap, blurred_lap) if state == "soft" and sharpness >= MIN_LOCAL_PAGE else None
    )
    return Observation(
        quad, sharpness, sharpness * area**0.5, state, edge_support(frame, quad), local
    )
