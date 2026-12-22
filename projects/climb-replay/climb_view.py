"""Camera crop, overview, hand cues and two independent replay timelines."""

import cv2
import numpy as np

BG = (37, 25, 14)
CARD = (58, 44, 29)
WHITE = (241, 248, 242)
GREY = (197, 185, 156)
HANDS = ((206, 221, 64), (91, 173, 255))


def label(img, x, y, text, size=0.6, color=WHITE, bold=1):
    cv2.putText(img, str(text), (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, bold, cv2.LINE_AA)


def focus_path(arms, route):
    """Smooth the viewing window only, independently of proximity decisions."""
    wrist = arms[:, 2:]
    visible = wrist[:, :, 2] >= 0.2
    counts = visible.sum(axis=1)
    if not counts.any():
        return np.tile(route.centers.mean(axis=0), (len(arms), 1))
    center = (wrist[:, :, :2] * visible[:, :, None]).sum(axis=1) / np.maximum(1, counts[:, None])
    valid = np.flatnonzero(counts)
    for column in center.T:
        column[:] = np.interp(np.arange(len(column)), valid, column[valid])
        column[:] = np.convolve(np.pad(column, 12, mode="edge"), np.ones(25) / 25, "valid")
    return center


def closeup(frame, focus, route, current, arms):
    h, w = frame.shape[:2]
    # The 5:6 crop tracks the midpoint of visible wrists with space below for the body.
    size = min(w // 5, h // 6, max(1, round(h / 17)))
    if not size:
        raise ValueError("Climb replay needs at least 5 x 6 pixels")
    x = int(np.clip(round(focus[0] - 2.5 * size), 0, w - 5 * size))
    y = int(np.clip(round(focus[1] - 2 * size), 0, h - 6 * size))
    detail = cv2.resize(frame[y : y + 6 * size, x : x + 5 * size], (600, 720))

    def project(p):
        return tuple(np.rint((p - [x, y]) * 120 / size).astype(int))

    for k, p in zip(route.ids, route.centers, strict=True):
        a, b = project(p)
        if not (0 <= a < 600 and 0 <= b < 720):
            continue
        active = k in current
        if active:
            for side, start in enumerate([90, -90]):
                if k == current[side]:
                    extent = 180 if current[0] == current[1] else 360
                    for color, thickness in [(BG, 10), (HANDS[side], 6)]:
                        cv2.ellipse(
                            detail,
                            (a, b),
                            (33, 33),
                            0,
                            start,
                            start + extent,
                            color,
                            thickness,
                            cv2.LINE_AA,
                        )
        else:
            cv2.circle(detail, (a, b), 20, BG, 3, cv2.LINE_AA)
            cv2.circle(detail, (a, b), 20, GREY, 1, cv2.LINE_AA)
        tx = a - 84 if (90 < a < 300 or a > 510) else a + 43
        ty = int(np.clip(b, 15, 703))
        cv2.rectangle(detail, (tx, ty - 14), (tx + 38, ty + 14), BG, -1)
        label(detail, tx + 7, ty + 6, k, 0.55, WHITE if active else GREY)
    for wrist, color in zip(arms[2:], HANDS, strict=True):
        if wrist[2] >= 0.2:
            pt = project(wrist[:2])
            cv2.circle(detail, pt, 8, BG, -1, cv2.LINE_AA)
            cv2.circle(detail, pt, 5, color, -1, cv2.LINE_AA)
    return detail, np.array([[x, y], [x + 5 * size - 1, y + 6 * size - 1]])


def draw(frame, route, arms, states, cues, focus, i, seconds, review):
    out = np.full((720, 1160, 3), BG, np.uint8)
    out[:, :600], bounds = closeup(frame, focus, route, states[i], arms)
    label(out, 628, 49, "CLIMB REPLAY", 0.94, WHITE, 2)
    label(out, 628, 84, f"FRAME {i}     /     {seconds:.2f} s", 0.6, GREY)
    # A permanent uncropped overview lets the viewer catch misses in the moving crop.
    h, w = frame.shape[:2]
    scale = min(214 / w, 380 / h)
    overview = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))))
    start, end = np.rint(bounds * scale).astype(int)
    cv2.rectangle(overview, tuple(start), tuple(end), WHITE, 1)
    y, x = 290 - overview.shape[0] // 2, 1024 - overview.shape[1] // 2
    out[y : y + overview.shape[0], x : x + overview.shape[1]] = overview
    for side, color in enumerate(HANDS):
        hold = states[i, side]
        top = 102 + 154 * side
        cv2.rectangle(out, (628, top), (894, top + 133), CARD, -1)
        cv2.rectangle(out, (628, top), (633, top + 133), color, -1)
        label(out, 652, top + 34, ("LEFT HAND", "RIGHT HAND")[side], 0.61, color, 2)
        label(
            out,
            652,
            top + 88,
            f"Hold {hold}" if hold >= 0 else "No cue",
            1.22 if hold >= 0 else 0.87,
            WHITE if hold >= 0 else GREY,
            2,
        )
        if review[side]:
            label(out, 652, top + 119, "Inferred - check video", 0.55, color)
    shared = states[i, 0] >= 0 and states[i, 0] == states[i, 1]
    label(
        out,
        628,
        442,
        "Same hold" if shared else "Review the footage",
        0.68,
        WHITE if shared else GREY,
        2 if shared else 1,
    )
    label(out, 628, 474, "Proximity only", 0.56, GREY)
    label(out, 628, 534, "HAND CUES", 0.53, WHITE, 2)
    label(out, 816, 534, "Dots show visible wrists", 0.55, GREY)

    def pos(index):
        return 672 + round(454 * index / len(states))

    for side, color in enumerate(HANDS):
        y = 564 + 57 * side
        label(out, 633, y + 24, ("L", "R")[side], 0.64, color, 2)
        cv2.rectangle(out, (672, y), (1126, y + 32), CARD, -1)
        for cue in cues:
            if cue.hand != ("L", "R")[side]:
                continue
            left, right = pos(cue.first), pos(cue.last + 1)
            cv2.rectangle(out, (left, y), (max(left, right - 2), y + 32), color, -1)
            if right - left >= 28:
                label(out, left + 3, y + 22, cue.hold, 0.5, BG)
    cv2.line(out, (pos(i), 553), (pos(i), 666), WHITE, 2)
    label(out, 672, 694, "Start", 0.45, GREY)
    label(out, 1094, 694, "End", 0.45, GREY)
    return out
