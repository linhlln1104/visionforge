"""Forward/backward optical flow checked against patches from the initial image."""

import cv2 as cv
import numpy as np
from logic import COLS, ROWS, initial_grid, measure, patch_scales

SIDE, RADIUS = 25, 9
OFFSET_Y, OFFSET_X = np.indices((SIDE, SIDE), dtype=np.float32) - SIDE // 2


def vertical(frame):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    return cv.rotate(gray, cv.ROTATE_90_CLOCKWISE) if gray.shape[1] > gray.shape[0] else gray


def flow(a, b, pts):
    params = dict(winSize=(31, 31), maxLevel=2)
    p, s, _ = cv.calcOpticalFlowPyrLK(a, b, pts, None, **params)
    rev, t, _ = cv.calcOpticalFlowPyrLK(b, a, p, None, **params)
    ok = (s.ravel() & t.ravel()).astype(bool) & (np.linalg.norm(rev - pts, axis=1) <= 0.75)
    return p, ok


def cuda_correlations(search, templates):
    """One convolution group per template. Pooling supplies each window's variance."""
    import torch
    import torch.nn.functional as f

    x = torch.as_tensor(search, dtype=torch.float32, device="cuda:0")[None]
    # Reduce loss of precision in E[x^2] - E[x]^2 for bright backgrounds.
    x = x - x.mean(dim=(-2, -1), keepdim=True)
    t = torch.as_tensor(templates, dtype=x.dtype, device=x.device)[:, None]
    t = t - t.mean(dim=(-2, -1), keepdim=True)
    t = t / t.square().sum(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-6)
    numerator = f.conv2d(x, t, groups=len(t))
    means = f.avg_pool2d(x, kernel_size=SIDE, stride=1)
    variance = f.avg_pool2d(x.square(), kernel_size=SIDE, stride=1) - means.square()
    den = (variance.clamp_min(0).sqrt() * SIDE).clamp_min(1.0e-6)
    return (numerator / den)[0].cpu().numpy()


def relocate(frame, points, templates, device):
    side = SIDE + 2 * RADIUS
    search = np.stack([cv.getRectSubPix(frame, (side, side), tuple(pt)) for pt in points])
    if device == "cuda:0":
        corr = cuda_correlations(search, templates)
    else:
        corr = np.stack(
            [
                cv.matchTemplate(s, t, cv.TM_CCOEFF_NORMED)
                for s, t in zip(search, templates, strict=True)
            ]
        )
    y, x = np.unravel_index(corr.reshape(len(points), -1).argmax(1), corr.shape[1:])
    interior = (x > 0) & (x < RADIUS * 2) & (y > 0) & (y < RADIUS * 2)
    i = np.arange(len(points))
    peak = corr[i, y, x]
    x = x.clip(1, 2 * RADIUS - 1)
    y = y.clip(1, 2 * RADIUS - 1)

    def offset(a, b):
        return 0.5 * (b - a) / np.maximum(1e-7, 2 * peak - a - b)

    dx = x - RADIUS + offset(corr[i, y, x - 1], corr[i, y, x + 1])
    dy = y - RADIUS + offset(corr[i, y - 1, x], corr[i, y + 1, x])
    out = points.copy()
    out[interior] += np.stack((dx, dy), axis=1)[interior]
    return out, interior & (peak >= 0.55)


def has_gap(frame, centre, threshold):
    """Check for a wide connected dark region near the middle of the specimen."""
    x, y = np.rint(centre).astype(int)
    patch = frame[max(0, y - 320) : y + 320, max(0, x - 105) : x + 105]
    if not patch.size:
        return True
    _, _, regions, _ = cv.connectedComponentsWithStats((patch < threshold).astype(np.uint8))
    return bool(len(regions) > 1 and regions[1:, cv.CC_STAT_WIDTH].max() > 140)


def scaled_patches(first, origin, sx, sy):
    """Inverse-map one stack of patches straight from the first frame."""
    x = origin[:, 0, None, None] + OFFSET_X / sx
    y = origin[:, 1, None, None] + OFFSET_Y / sy
    stack = cv.remap(
        first,
        x.reshape(-1, SIDE).astype(np.float32, copy=False),
        y.reshape(-1, SIDE).astype(np.float32, copy=False),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    return stack.reshape(-1, SIDE, SIDE)


class Tracker:
    def __init__(self, first, device, *, adapt_patches=True):
        self.device = device
        self.adapt_patches = adapt_patches
        self.first = self.previous = first
        self.origin = self.flow_points = self.points = initial_grid(first)
        self.templates = np.stack(
            [cv.getRectSubPix(first, (SIDE, SIDE), tuple(p)) for p in self.origin]
        )
        self.alive = np.ones(len(self.origin), bool)
        self.good = self.alive.copy()  # points that count in the current frame
        self.threshold = first.mean() * 0.55

    def update(self, frame):
        if frame.shape != self.previous.shape:
            raise ValueError("The video dimensions changed.")
        templates = self.templates
        if self.adapt_patches:
            sx, sy = patch_scales(self.origin, self.points, self.alive)
            if sx != 1 or sy != 1:
                templates = scaled_patches(self.first, self.origin, sx, sy)
        self.flow_points, ok = flow(self.previous, frame, self.flow_points)
        self.points, stable = relocate(frame, self.points, templates, self.device)
        self.previous = frame
        # A lost reference cannot be recovered by a later high score.
        self.alive &= ok & stable
        agree = self.alive & (np.linalg.norm(self.points - self.flow_points, axis=1) <= 2)
        self.good = agree
        gap = has_gap(frame, self.points[ROWS * COLS // 2], self.threshold)
        return measure(self.origin, self.points, agree, gap)
