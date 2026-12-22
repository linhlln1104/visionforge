"""Check an uncertain negative for a small pale tip outside the pink seed coat."""

import cv2
import numpy as np


def pale_tip(frame, seed):
    """Return True only for compact, bright, low-red patches beside a red maize seed."""
    if seed.label != 1 or seed.score > 0.98:
        return False
    height, width = frame.shape[:2]
    side = round(max((seed.right - seed.left) * width, (seed.bottom - seed.top) * height) * 1.45)
    if side < 16:
        return False
    center = (
        round((seed.left + seed.right) * width / 2),
        round((seed.top + seed.bottom) * height / 2),
    )
    crop = cv2.getRectSubPix(frame, (side, side), center)
    patch = cv2.resize(crop, (112, 112))
    b, g, r = cv2.split(patch.astype(np.float32))
    red = ((r - g > 19) & (r - b > 14)).astype(np.uint8)
    n, mask, stats, centres = cv2.connectedComponentsWithStats(red)
    ids = [
        i for i in range(1, n) if stats[i, 4] > 240 and np.linalg.norm(centres[i] - [56, 56]) < 30
    ]
    if not ids:
        return False
    component = max(ids, key=lambda i: stats[i, 4])
    coat = cv2.morphologyEx(
        (mask == component).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)
    )
    contour, _ = cv2.findContours(coat, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(coat, contour, -1, 1, cv2.FILLED)
    # Remove highlights inside the coat. Require contrast in all three channels
    # against this patch's background, with a lower blue requirement for pale yellow.
    blue, green, red = np.median(patch.reshape(-1, 3), axis=0)
    contrast = np.minimum.reduce([g - green, r - red, b - blue + 10, g - r + 60, g - b + 65])
    bright = (cv2.blur(contrast, (3, 3)) > 45).astype(np.uint8)
    n, blobs, bounds, _ = cv2.connectedComponentsWithStats(bright)
    outside = cv2.dilate(coat, np.ones((5, 5), np.uint8)) == 0
    edge = outside & (cv2.dilate(coat, np.ones((29, 29), np.uint8)) > 0)
    near = cv2.dilate(coat, np.ones((13, 13), np.uint8)) > 0
    for j in range(1, n):
        _, _, w, h, area = bounds[j]
        if area > 350 or w > 34 or h > 34:
            continue
        region = blobs == j
        if np.any(region & near) and np.count_nonzero(region & edge) >= 8:
            return True
    return False
