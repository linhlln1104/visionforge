"""A fixed-scale mathematical section beside a magnified perspective view."""

import cv2
import numpy as np
from logic import EDGES, POINTS, area, cut

MINT = (190, 233, 62)
GOLD = (71, 185, 255)
LIGHT = (239, 243, 243)
MUTED = (179, 181, 152)


INK = (37, 27, 15)
PANEL = (52, 40, 27)
RED = (125, 136, 255)
AA = cv2.LINE_AA


def on_marker(points):
    """From the unit cube to marker widths: the cube stands centred on the marker, with an edge
    of 1.8 marker widths."""
    return (points - (0.5, 0.5, 0)) * 1.8


def label(img, x, y, text, scale=0.53, color=LIGHT, weight=1):
    cv2.putText(img, text, (x, y), 0, scale, color, weight, AA)


def polygon(img, points, fill):
    v = np.rint(points).astype(np.int32)
    layer = img.copy()
    cv2.fillConvexPoly(layer, v, GOLD, AA)
    cv2.addWeighted(layer, fill, img, 1 - fill, 0, img)
    cv2.polylines(img, [v], True, GOLD, 2, AA)
    for point in v:
        cv2.circle(img, point, 4, LIGHT, -1, AA)


def preview(image, sample, camera, marker_id, level, *, live=False):
    xyz, uv = cut(level)
    board = np.full((528, 1176, 3), INK, np.uint8)
    board[62:486, 788:1154] = PANEL
    board[62:486, 338:762] = PANEL
    label(board, 22, 39, "PAPER GEOMETRY", 0.78, MINT, 2)
    label(board, 338, 37, f"01    MAGNIFIED   /   ID {marker_id}", 0.56, MINT)
    label(board, 788, 37, "02    CROSS SECTION", 0.56, MINT)
    h, w = image.shape[:2]
    fit = min(288 / w, 162 / h)
    width, height = max(1, round(w * fit)), max(1, round(h * fit))
    x, y = 22 + (288 - width) // 2, 62 + (162 - height) // 2
    board[y : y + height, x : x + width] = cv2.resize(
        image, (width, height), interpolation=cv2.INTER_AREA
    )
    clock = "LIVE" if live else f"{sample.time:.2f} s"
    label(board, 22, 263, f"FRAME {sample.frame:04d}     /     {clock}", 0.55)
    tracked = sample.status == "tracked"
    status = {"tracked": "Anchored", "lost": "Anchor lost", "unstable": "Pose jump"}
    label(board, 22, 319, status[sample.status], 0.87, MINT if tracked else RED, 2)
    if sample.delta is None:
        message = "Initial orientation" if tracked else "No reliable pose"
    else:
        message = f"Rotation change   {sample.delta:.1f} deg"
    label(board, 22, 352, message, 0.54, MUTED if tracked else RED)
    label(board, 22, 428, "Virtual cube   /   unit edge", 0.52)
    label(board, 22, 459, "Approximate orientation", 0.52, MUTED)
    name = "Triangle" if len(xyz) == 3 else "Hexagon"
    label(board, 812, 105, name, 0.85, GOLD, 2)
    label(board, 1051, 103, f"{len(xyz)} sides")
    polygon(board, uv * (152, -152) + (971, 247), 0.2)
    label(board, 812, 400, f"x + y + z = {level:.2f}", 0.6)
    label(board, 812, 434, f"Area    {area(uv):.3f} square units", 0.55, MUTED)
    cv2.line(board, (813, 462), (1129, 462), MUTED, 2)
    cv2.circle(board, (813 + round(316 * level / 3), 462), 6, GOLD, -1, AA)
    if sample.view is None:
        label(board, 410, 255, "CUBE HIDDEN", 0.91, RED, 2)
        label(board, 388, 298, "Waiting for one readable marker", 0.6)
        return board
    center = sample.points.mean(axis=0)
    radius = np.linalg.norm(sample.points - center, axis=1).mean() * 3.1
    p = np.rint(center * (width / w, height / h) + (x, y)).astype(int)
    cv2.circle(board, p, 11, MINT, 2, AA)

    world = on_marker(np.vstack([POINTS, xyz]))
    xy = cv2.projectPoints(world, *sample.view, camera, None)[0].reshape(-1, 2)
    # Keep all projected corners inside the magnifier, even when the cube tilts.
    scale = 212 / max(radius, np.abs(xy - center).max() * 1.09)
    matrix = np.column_stack((scale * np.eye(2), 212 - scale * center))
    detail = cv2.warpAffine(image, matrix, (424, 424))
    vertices = np.rint((xy - center) * scale + 212).astype(int)
    for i, j in EDGES:
        cv2.line(detail, vertices[i], vertices[j], INK, 5, AA)
        cv2.line(detail, vertices[i], vertices[j], MINT, 2, AA)
    polygon(detail, vertices[8:], 0.63)
    board[62:486, 338:762] = detail
    if not tracked:
        cv2.rectangle(board, (337, 61), (762, 486), RED, 3)
    return board
