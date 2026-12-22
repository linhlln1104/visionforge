"""A fixed camera, one known staff gauge. No external weights."""

import cv2
import numpy as np


def read_crop(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return img[1000:1780, 1850:2180].copy()


def align(ref, frame):
    # Top is well above the waterline. Return image-pixel shift, confidence.
    ref_g = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    patch = ref_g[75:246, 145:210]
    scores = cv2.matchTemplate(gray[:320, 80:280], patch, cv2.TM_CCOEFF_NORMED)
    _, best, _, (x, y) = cv2.minMaxLoc(scores)
    return x + 80 - 145, y - 75, best


def profile(img, dx, dy):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    y = np.arange(250, 700)
    # Tilted strip around the painted markings.
    x = np.rint(184.0 - (y - 80) * 0.038).astype(int)
    stripe = gray[(y + dy)[:, None], (x + dx)[:, None] + np.arange(-22, 22)]
    stripe = cv2.GaussianBlur(stripe.astype(float), (5, 5), 1.4)
    energy = np.abs(cv2.Sobel(stripe, cv2.CV_64F, 0, 1)).mean(axis=1)
    smooth = cv2.blur(energy[:, None], (1, 17)).ravel()
    return smooth / np.median(smooth[:125])


def estimate(ref, frame):
    dx, dy, score = align(ref, frame)
    if score < 0.65:
        return None, dx, dy, score
    values = profile(frame, dx, dy)
    y = int(np.argmax(np.cumsum(np.clip(values, 0, 1) - 0.67))) + 250
    if not np.isfinite(values).all() or not 370 <= y <= 660:
        return None, dx, dy, score
    # The major tick spacing is about 91 px per 10 cm.
    return 153 + (598 - y) / 9.1, dx, dy, score
