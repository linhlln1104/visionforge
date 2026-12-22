"""Orthographic projection, depth buffering and the two-stage comparison video."""

import cv2
import numpy as np

INK = (53, 38, 16)
PAPER = (242, 246, 244)
GREEN = (86, 103, 9)
ORANGE = (27, 73, 176)


def cloud_frames(points, turns, device):
    """Project each point into a 5x5 footprint. The nearest sample owns each pixel."""
    xyz = np.array([p[:3] for p in points], dtype=float)
    rgb = np.array([p[3:6] for p in points])
    palette = np.vstack((INK, np.clip(rgb[:, ::-1] * 1.08 + 12, 0, 255))).astype(np.uint8)
    offsets = np.array([x + y * 640 for y in range(-2, 3) for x in range(-2, 3)])
    if device != "cpu":
        import torch

        xyz = torch.as_tensor(xyz, device=device)
        colours = torch.as_tensor(palette, device=device)
        offsets = torch.as_tensor(offsets, device=device)
    cp, sp = np.cos(0.18), np.sin(0.18)
    # Rasterise one frame at a time to bound device memory.
    for angle in turns:
        ct, st = np.cos(angle), np.sin(angle)
        matrix = np.array([[-st, ct * sp, ct * cp], [ct, st * sp, st * cp], [0, -cp, sp]])
        if device == "cpu":
            u, v, depth = (xyz @ matrix).T
            x, y = np.rint(u * 0.224 + 320).astype(int), np.rint(v * 0.224 + 270).astype(int)
            order = np.argsort(depth, kind="stable")
            pixels = ((y * 640 + x)[order, None] + offsets).clip(0, 640 * 540 - 1)
            buffer = np.zeros(640 * 540, dtype=np.int32)
            np.maximum.at(buffer, pixels, np.arange(1, len(points) + 1)[:, None])
            yield palette[np.r_[0, order + 1][buffer]].reshape(540, 640, 3)
            continue
        matrix = torch.as_tensor(matrix, device=device)
        u, v, depth = (xyz @ matrix).T
        x, y = (u * 0.224 + 320).round().long(), (v * 0.224 + 270).round().long()
        index = y * 640 + x
        ranks = depth.argsort(stable=True)
        pixels = (index[ranks, None] + offsets).clamp_(0, 640 * 540 - 1)
        buffer = torch.zeros(640 * 540, dtype=torch.long, device=device)
        score = torch.arange(1, len(points) + 1, device=device)[:, None].expand_as(pixels)
        buffer.scatter_reduce_(0, pixels.flatten(), score.flatten(), reduce="amax")
        lut = torch.cat((ranks.new_zeros(1), ranks + 1))
        yield colours[lut[buffer]].reshape(540, 640, 3).cpu().numpy()


def text(image, s, x, y, size=0.6, colour=INK, weight=1):
    cv2.putText(image, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, weight, cv2.LINE_AA)


def mask_preview(photo, mask):
    """Show which parts admitted feature centres, without replacing the source image."""
    out = photo.copy()
    out[~mask] //= 4
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(out, contours, -1, (183, 239, 75), 1, cv2.LINE_AA)
    return out


def card(row, view, photos, device, upright, masked=False):
    after = row["stage"] == "after"
    accent = GREEN if after else ORANGE
    canvas = np.full((648, 1152, 3), PAPER, np.uint8)
    text(canvas, "SCAN COVERAGE", 32, 47, 0.72, GREEN, 2)
    text(
        canvas,
        ("AFTER  /  " if after else "BEFORE  /  ") + f"{row['photos']} photos",
        286,
        47,
        0.72,
        INK,
        2,
    )
    method = "SAM 2.1 masks" if masked else "Sparse reconstruction"
    text(canvas, f"{method}   /   CPU SfM", 703, 46, 0.62)
    canvas[75:615, 32:672] = INK
    if view is None:
        text(canvas, "No reliable orbit", 109, 316, 1.25, PAPER, 2)
        text(canvas, row["status"], 109, 375, 0.62, PAPER)
        text(canvas, f"{row['registered']} of {row['photos']} cameras registered", 731, 266, 0.7)
        text(canvas, f"{row['central_tracks']} of {row['tracks']} tracks central", 731, 314, 0.7)
        text(canvas, "Check the subject and camera ring.", 731, 364, 0.54)
        if masked:
            text(canvas, "Inspect the masks in the HTML viewer.", 731, 403, 0.54)
        for _ in range(60):
            yield canvas
        return
    centre = (897, 238)
    cv2.circle(canvas, centre, 128, (205, 220, 212), 4, cv2.LINE_AA)
    start = view["start"] - 90
    cv2.ellipse(canvas, centre, (128, 128), 0, start, start + view["gap"], accent, 10, cv2.LINE_AA)
    for _, a in view["positions"]:
        a = np.deg2rad(a)
        xy = (897 + round(128 * np.cos(a - np.pi / 2)), 238 + round(128 * np.sin(a - np.pi / 2)))
        cv2.circle(canvas, xy, 6, PAPER, -1, cv2.LINE_AA)
        cv2.circle(canvas, xy, 4, GREEN, -1, cv2.LINE_AA)
    text(canvas, "LARGEST GAP", 829, 208, 0.55)
    label = f"{view['gap']:.1f} deg"
    w = cv2.getTextSize(label, 0, 1.03, 2)[0][0]
    text(canvas, label, 897 - w // 2, 254, 1.03, accent, 2)
    text(canvas, f"{row['ring_views']} ring views", 837, 291, 0.53)
    text(canvas, "Photos on either side of the gap", 713, 423, 0.69, INK, 2)
    for i, angle in enumerate([view["start"], view["start"] + view["gap"]]):
        photo_id = min(view["positions"], key=lambda p: abs((p[1] - angle + 180) % 360 - 180))[0]
        x = 713 + 206 * i
        photo = photos[photo_id]
        if photo_id in upright:
            photo = cv2.rotate(photo, cv2.ROTATE_90_CLOCKWISE)
        h, w = photo.shape[:2]
        scale = min(192 / w, 138 / h)
        w, h = round(w * scale), round(h * scale)
        left = x + (192 - w) // 2
        top = 436 + (138 - h) // 2
        canvas[top : top + h, left : left + w] = cv2.resize(
            photo, (w, h), interpolation=cv2.INTER_AREA
        )
        text(canvas, f"#{photo_id}    {angle % 360:.1f} deg", x + 9, 603, 0.58)
    # Each half makes a full rotation with the same origin and direction.
    for frame in cloud_frames(
        view["points"], np.linspace(3.55, 3.55 + 2 * np.pi, 60, endpoint=False), device
    ):
        canvas[75:615, 32:672] = frame
        text(canvas, f"{len(view['points']):,} points shown", 51, 110, 0.57, PAPER)
        yield canvas
