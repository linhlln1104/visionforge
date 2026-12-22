"""A recorded view on the left and the final, unmarked page on the right."""

import cv2
import numpy as np
from logic import MIN_SHARPNESS, SIZE, Decision, Observation

INK = (33, 25, 15)
PANEL = (48, 36, 24)
RULE = (77, 62, 44)
WHITE = (250, 246, 237)
MUTED = (192, 174, 151)
MINT = (182, 226, 69)
GOLD = (83, 194, 255)
GRAY = (115, 99, 78)
X0, X1 = 28, 786
LABELS = {
    "no_outline": "No outline",
    "low_detail": "Low detail",
    "soft": "Below sharpness minimum",
    "clipped": "Bright pixels",
    "unconfirmed": "Unconfirmed outline",
    "unstable": "Corners moved",
    "weak_edge": "Weak page edge",
    "alternate": "Local detail",
    "candidate": "Candidate",
}


def text(canvas, msg, x, y, scale=0.58, color=WHITE, weight=1, right=False):
    if right:
        x -= cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, scale, weight)[0][0]
    cv2.putText(canvas, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, weight, cv2.LINE_AA)


def retake_card():
    w, h = SIZE
    card = np.full((h, w, 3), PANEL, np.uint8)
    for x, y, dx, dy in [(165, 97, 1, 1), (255, 97, -1, 1), (165, 221, 1, -1), (255, 221, -1, -1)]:
        cv2.line(card, (x + 20 * dx, y), (x, y), GOLD, 4, cv2.LINE_AA)
        cv2.line(card, (x, y), (x, y + 20 * dy), GOLD, 4, cv2.LINE_AA)
    for y in range(135, 187, 15):
        cv2.line(card, (184, y), (236, y), MUTED, 2, cv2.LINE_AA)
    text(card, "Try another recording", 40, 294, 0.85, WHITE, 2)
    text(card, "No frame passed every check.", 40, 334, 0.63, MUTED)
    for i, msg in enumerate(
        ["Keep the page upright.", "Show all four edges.", "Hold still in even light."]
    ):
        y = 397 + i * 40
        cv2.circle(card, (47, y - 6), 4, GOLD, -1, cv2.LINE_AA)
        text(card, msg, 67, y, 0.64)
    return card


def offset(index, n):
    return X0 + round((X1 - X0) * index / max(n - 1, 1))


def layout(
    observations: list[Observation], decision: Decision, times: list[float], image: np.ndarray
):
    canvas = np.full((720, 1280, 3), INK, np.uint8)
    cv2.line(canvas, (814, 24), (814, 696), RULE, 1)
    text(canvas, "Document capture", X0, 44, 0.88, WHITE, 2)
    canvas[67:493, X0:X1] = PANEL
    canvas[67:661, 842:1262] = image
    chosen = decision.chosen
    if chosen is None:
        text(canvas, "RETAKE", 842, 42, 0.7, GOLD, 2)
        text(canvas, "Record a clear view of one page.", 842, 696, 0.62, MUTED)
    else:
        title = "CHECK DETAIL" if decision.states[chosen] == "alternate" else "SELECTED PAGE"
        text(canvas, title, 842, 42, 0.7, MINT, 2)
        text(canvas, f"#{chosen}   {times[chosen]:.2f} s", 1262, 42, 0.63, right=True)
        text(canvas, "Review the edges and small print.", 842, 696, 0.62, MUTED)
    text(canvas, "Sharpness", X0, 598, 0.62, WHITE, 1)
    text(canvas, "Eligible", X1 - 176, 598, 0.55, MINT, right=True)
    text(canvas, "Skipped", X1 - 54, 598, 0.55, MUTED, right=True)
    cv2.circle(canvas, (X1 - 256, 592), 5, MINT, -1)
    cv2.circle(canvas, (X1 - 151, 592), 5, GRAY, -1)
    scores = [o.sharpness or 0 for o in observations]
    scale = 67 / max(max(scores), MIN_SHARPNESS * 1.3)
    values = np.zeros(X1 - X0 + 1)
    eligible = np.zeros(len(values), bool)
    for i, (score, state) in enumerate(zip(scores, decision.states, strict=True)):
        x = offset(i, len(scores)) - X0
        values[x] = max(values[x], score)
        eligible[x] |= state in ("candidate", "alternate")
    width = max(1, min(7, (X1 - X0) // len(scores) - 1))
    for x in np.flatnonzero(values):
        a = X0 + int(x)
        color = MINT if eligible[x] else GRAY
        cv2.line(canvas, (a, 682), (a, 682 - round(values[x] * scale)), color, width)
    y = 682 - round(MIN_SHARPNESS * scale)
    for x in range(X0, X1 - 4, 12):
        cv2.line(canvas, (x, y), (x + 5, y), MUTED, 1)
    cv2.line(canvas, (X0, 684), (X1, 684), RULE, 1)
    if chosen is not None:
        x = offset(chosen, len(scores))
        cv2.line(canvas, (x, 614), (x, 686), GOLD, 2)
        cv2.fillConvexPoly(canvas, np.int32([[x - 6, 609], [x + 6, 609], [x, 617]]), GOLD)
    return canvas


def render(base, frame, obs, decision, index, timestamp):
    canvas = base.copy()
    h, w = frame.shape[:2]
    scale = min((X1 - X0) / w, 426 / h)
    ww, hh = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = X0 + (X1 - X0 - ww) // 2, 67 + (426 - hh) // 2
    canvas[y : y + hh, x : x + ww] = cv2.resize(frame, (ww, hh), interpolation=cv2.INTER_AREA)
    state = decision.states[index]
    chosen = index == decision.chosen
    color = GOLD if chosen else MINT if state in ("candidate", "alternate") else MUTED
    if obs.quad is not None:
        quad = np.rint(obs.quad * [ww / w, hh / h] + [x, y]).astype(np.int32)
        cv2.polylines(canvas, [quad], True, INK, 4, cv2.LINE_AA)
        cv2.polylines(canvas, [quad], True, color, 2, cv2.LINE_AA)
        for pt in quad:
            cv2.circle(canvas, pt, 6, INK, -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, 4, color, -1, cv2.LINE_AA)
    text(canvas, f"INPUT    #{index}   {timestamp:.2f} s", X1, 42, 0.62, MUTED, right=True)
    cv2.circle(canvas, (X0 + 7, 530), 6, color, -1, cv2.LINE_AA)
    label = "Selected frame" if chosen else LABELS[state]
    if chosen and state == "alternate":
        label = "Selected on local detail"
    text(canvas, label, X0 + 26, 538, 0.70, color, 2)
    reading = "--" if obs.sharpness is None else f"{obs.sharpness:.2f}"
    support = "--" if obs.quad is None else f"{obs.edge_support:.0%}"
    text(canvas, f"Weakest edge  {support}    Sharpness  {reading}", X1, 537, 0.55, right=True)
    cv2.line(canvas, (X0, 559), (X1, 559), RULE, 1)
    now = offset(index, len(decision.states))
    cv2.line(canvas, (now, 612), (now, 688), WHITE, 1)
    cv2.circle(canvas, (now, 687), 5, WHITE, -1, cv2.LINE_AA)
    return canvas
