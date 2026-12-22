"""Fixed-camera synopsis probe. No labels, past outputs or reference counts enter inference."""

import csv
import hashlib
import json
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from core.config import load_config
from core.projects import load_project_module
from core.video import VideoInfo, VideoWriter, open_frames

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
TURN = HERE.parents[1] / "projects/turning-counts"
RAW = "https://upload.wikimedia.org/wikipedia/commons/5/58/Gau-Bischofsheim_-_Eine_Minute_an_der_L_415.webm"
SHA = "764b084a3f92c97f7bfc174da587132f80a23d7dbc677d84ca2edbd98ba34542"
W, H, FPS = 1280, 720, 30
INK, PALE = (35, 27, 17), (235, 245, 247)
PALETTE = [(217, 221, 76), (67, 182, 255), (255, 177, 152), (125, 234, 145),
           (233, 153, 253), (149, 248, 255), (125, 137, 255)]


def original():
    CACHE.mkdir(exist_ok=True)
    path = CACHE / "raw.webm"
    if not path.exists():
        urllib.request.urlretrieve(RAW, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected original WebM")
    return path


def extract(pipe, path, seconds, anchor):
    info, frames = open_frames(path, max_frames=seconds * FPS)
    assert info.fps == FPS
    pipe.start(VideoInfo(W, H, FPS, seconds * FPS))
    crops = defaultdict(dict)
    backgrounds = []
    for i, frame in enumerate(frames):
        if frame.shape[:2] != (H, W):
            frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        if i % seconds == 0:
            backgrounds.append(frame)
        objects = pipe.tracker.update(pipe.segmenter.predict(frame))
        pipe.last_index = i
        if not len(objects):
            pipe.counter.update(i, [], [], [])
            continue
        ids = pipe.counter.update(i, objects.tracker_id, objects.class_id,
                                  objects.get_anchors_coordinates(anchor))
        for v, mask in zip(ids, objects.mask, strict=True):
            if i in crops[v.vehicle_id]:
                continue
            x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
            if w and h:
                crop = frame[y:y+h, x:x+w].copy()
                alpha = mask[y:y+h, x:x+w].astype(np.uint8)
                crops[v.vehicle_id][i] = (x, y, crop, alpha)
    assert pipe.last_index == seconds * FPS - 1
    bg = np.median(np.stack(backgrounds), axis=0).astype(np.uint8)
    return bg, crops, pipe.vehicle_rows()


def schedule(rows, crops):
    """First fit with 6px clearance, at original speed. Preserve gaps in observations."""
    output = defaultdict(list)
    routes = []
    for row in rows:
        if row["status"] == "complete":
            key = row["vehicle"]
            route = crops[key]
            routes.append((max(route) - min(route) + 1, key, row))
    for span, key, row in sorted(routes, reverse=True):
        route = crops[key]
        start = min(route)
        boxes = []
        for frame, (x, y, crop, _) in route.items():
            h, w = crop.shape[:2]
            boxes.append((frame - start, x, y, x+w, y+h))
        delay = 0
        while any(x < right+6 and y < bottom+6 and x2+6 > left and y2+6 > top
                  for dt, x, y, x2, y2 in boxes
                  for _, _, (left, top, right, bottom) in output.get(delay+dt, ())):
            delay += 1
        row["replay_start"] = delay
        row["replay_end"] = delay + span - 1
        row["observed"] = len(boxes)
        row["holes"] = span - len(boxes)
        for dt, x, y, x2, y2 in boxes:
            output[delay+dt].append((key, start+dt, (x, y, x2, y2)))
    return output


def caption(frame, s, xy, scale=.55, color=PALE, thick=1):
    cv2.putText(frame, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def render(bg, crops, output, seconds, dest):
    peak = (-1, -1)
    n = max(output) + 1
    collisions = mixed = shown = 0
    snapshot = None
    with VideoWriter(dest, fps=FPS, crf=18) as writer:
        for i in range(n):
            items = output[i]
            scene = bg.copy()
            used = np.zeros((H, W), np.uint8)
            if len({k-i for _, k, _ in items}) >= 2:
                mixed += 1
            tags = []
            for key, k, (x, y, x2, y2) in items:
                _, _, rgb, alpha = crops[key][k]
                chosen = alpha.astype(bool)
                collisions += np.count_nonzero(used[y:y2, x:x2][chosen])
                used[y:y2, x:x2][chosen] = 1
                scene[y:y2, x:x2][chosen] = rgb[chosen]
                shown += 1
                color = PALETTE[key % len(PALETTE)]
                contours = cv2.findContours(alpha, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                cv2.drawContours(scene, contours, -1, color, 1, cv2.LINE_AA, offset=(x, y))
                tags.append(((x+x2)//2, y, f'#{key}   {k/FPS:05.2f}s', color))
            # Separate labels on fixed levels so timestamps never cover vehicle masks.
            levels = []
            for cx, cy, label, color in sorted(tags):
                xc = max(72, min(W-72, cx))
                y0 = max(72, cy - 54)
                while any(abs(xc-a) < 142 and abs(y0-b) < 32 for a, b in levels):
                    y0 -= 33
                levels.append((xc, y0))
                cv2.line(scene, (xc, y0+28), (cx, cy-3), color, 2, cv2.LINE_AA)
                cv2.rectangle(scene, (xc-67, y0), (xc+67, y0+28), INK, -1)
                cv2.rectangle(scene, (xc-67, y0), (xc-63, y0+28), color, -1)
                caption(scene, label, (xc-55, y0+20), .54, color)
            cv2.rectangle(scene, (0, 0), (W, 58), INK, -1)
            caption(scene, "VISIONFORGE   /   SYNOPSIS", (25, 37), .67, PALETTE[0], 2)
            caption(scene, "COMPOSITE   /   Separate times shown together", (418, 36), .55)
            caption(scene, f'{seconds}s   >   {n/FPS:.2f}s', (1090, 37), .62, PALE, 2)
            cv2.rectangle(scene, (0, H-52), (W, H), INK, -1)
            caption(scene, "Vehicle #   /   Source time in seconds", (25, H-19), .54)
            caption(scene, f'Replay  {i/FPS:05.2f} s', (1085, H-19), .58)
            cv2.line(scene, (0, H-51), (round(W*(i+1)/n), H-51), PALETTE[0], 3)
            writer.write(scene)
            if len(items) >= 2:
                spread = max(k for _, k, _ in items) - min(k for _, k, _ in items)
                score = (min(len(items), 4), spread + np.count_nonzero(used) / 300)
                if score > peak:
                    snapshot = scene.copy()
                    peak = score
    if snapshot is not None:
        cv2.imwrite(str(dest.with_suffix(".jpg")), snapshot)
    return dict(replay_frames=n, replay_s=round(n/FPS, 3), mixed_frames=mixed,
                retained_crops=shown, overlapping_mask_pixels=int(collisions))


def review(crops, rows, dest):
    # Five visual checks per reported trajectory, including those excluded.
    sheet = np.full((len(rows)*94+14, 950, 3), INK, np.uint8)
    for i, row in enumerate(rows):
        key = row["vehicle"]
        route = crops[key]
        keys = sorted(route)
        y = 12+i*94
        text = f'#{key}   {row["origin"]} > {row["destination"]}'
        caption(sheet, text, (12, y+24), .52, PALETTE[key % len(PALETTE)])
        caption(sheet, f'{min(keys)/FPS:.2f} - {max(keys)/FPS:.2f}s', (12, y+45), .48)
        caption(sheet, row['status'], (12, y+66), .46)
        for j, pos in enumerate(np.linspace(.08, .92, 5)):
            _, _, rgb, alpha = route[keys[round(pos*(len(keys)-1))]]
            h, w = alpha.shape
            scale = min(145/w, 82/h)
            tile = np.where(alpha[:, :, None], rgb, (56, 49, 42)).astype(np.uint8)
            tile = cv2.resize(tile, (max(1, round(w*scale)), max(1, round(h*scale))))
            h, w = tile.shape[:2]
            x, top = 250 + j*153 - w//2, y+41-h//2
            sheet[top:top+h, x:x+w] = tile
    cv2.imwrite(str(dest), sheet)


def main():
    begin = time.perf_counter()
    turn = load_project_module("turning-counts")
    cfg = load_config(TURN / "config.yaml", turn.TurningCountsConfig)
    pipe = turn.TurningCountsPipeline(cfg)
    anchor = turn.ANCHORS[cfg.turning.anchor]
    print("Init", pipe.segmenter.device, round(time.perf_counter()-begin, 2), flush=True)
    for name, duration in (("sample", 40), ("holdout", 17)):
        path = cfg.source if name == "sample" else original()
        t = time.perf_counter()
        bg, crops, rows = extract(pipe, path, duration, anchor)
        output = schedule(rows, crops)
        stats = render(bg, crops, output, duration, HERE / f"{name}.mp4")
        review(crops, rows, HERE / f"{name}_review.jpg")
        fields = sorted(set().union(*(r.keys() for r in rows)))
        with (HERE / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        stats.update(source_s=duration, statuses=Counter(r["status"] for r in rows),
                     elapsed_s=round(time.perf_counter()-t, 2), device=pipe.segmenter.device)
        (HERE / f"{name}.json").write_text(json.dumps(stats, indent=2)+"\n")
        print(name, stats, flush=True)


if __name__ == "__main__":
    main()
