"""After run.py, compare the fitted wire motion with a second part of the sample clock."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from logic import measure, position
from pipeline import MotionConfig

from core.config import load_config
from core.video import read_frames


def reference(gray):
    """Read the lower brass pendulum independently of the upper wire."""
    mask = (gray[442:451, 244:362] > 140).astype(np.uint8)
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    return 244 + centers[1 + stats[1:, cv2.CC_STAT_AREA].argmax(), 0]


def crossings(t, x, level):
    i = np.flatnonzero((x[:-1] < level) & (x[1:] >= level))
    return t[i] + (level - x[i]) / (x[i + 1] - x[i]) * (t[i + 1] - t[i])


def simulation():
    """Known shifts, noise and a deliberate aliasing failure. No video compression."""
    rng = np.random.default_rng(840)
    t = np.arange(300) / 30
    yy, xx = np.mgrid[0:8, 0:11]
    cases = []
    for hz, amp in [(2.37, 0.15), (6.23, 0.45), (4.04, 0.05), (0, 0), (24, 0.35)]:
        center = 5 + amp * np.sin(2 * np.pi * hz * t + 0.8)
        dist = xx - center[:, None, None] - (yy - 3.5) * 0.15
        patches = 28 + 95 * np.exp(-0.5 * (dist / 0.95)**2)
        patches = np.rint(patches + rng.normal(0, 1.5, patches.shape)).astype(np.uint8)
        fit = measure(t, [position(p) for p in patches], 11, 0.4, 8, 6)
        cases.append({"truth_hz": hz, "truth_peak_px": amp, **fit.row()})
    return cases


def check_clock(source, folder):
    with (folder / "sample_motion.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 422 or any(int(r["display_count"]) != 1 for r in rows):
        raise ValueError("First run the complete clock sample with the default settings.")
    t = np.array([float(r["time_s"]) for r in rows])
    wire = np.array([float(r["center_x_px"]) - 329 for r in rows])
    wave = np.array([float(r["fit_px"]) for r in rows])
    pendulum, screw, displayed, tiles = [], [], [], []
    recording = read_frames(folder / "sample_annotated.mp4")
    for i, (frame, img) in enumerate(zip(read_frames(source), recording, strict=True)):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        pendulum.append(reference(gray))
        screw.append(position(gray[52:60, 214:225]))
        displayed.append([position(img[156:368, j:j + 330, 0]) / 30 for j in (548, 914)])
        if 6 <= t[i] < 21 and i % 10 == 0:
            tile = img[389:495, 182:344].copy()
            cv2.putText(tile, f"{t[i]:.2f} s", (8, 20), 0, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
    sheet = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
    cv2.imwrite(str(folder / "sample_check.jpg"), sheet)
    reference_x = np.array(pendulum)
    samples = []
    for start, end in [(0, 22), (6, 11), (11, 16), (16, 21), (6, 21)]:
        sel = (t >= start) & (t < end)
        c = crossings(t[sel], reference_x[sel], 306)
        result = measure(t[sel], wire[sel], 11, 0.4, 8, 6)
        upward = crossings(t[sel], result.wave, 0)
        samples.append({"start_s": start, "end_s_exclusive": end, "frames": int(sel.sum()),
                        "pendulum_hz": (len(c) - 1) / (c[-1] - c[0]),
                        "pendulum_crossings": len(c), "fit_crossings": len(upward),
                        "max_lag_s": (float(np.max(abs(c - upward))) if len(c) == len(upward)
                                      else None), **result.row()})
    visible = np.asarray(displayed)
    coeff = np.linalg.lstsq(wave[:, None], visible - visible.mean(axis=0), rcond=None)[0][0]
    hold = (t >= 6) & (t < 21)
    return {"clock": samples, "encoded_gain": float(coeff[1] / coeff[0]),
            "static_screw": measure(t[hold], np.asarray(screw)[hold], 11, 0.4, 8, 6).row()}


def main():
    cfg = load_config(Path(__file__).with_name("config.yaml"), MotionConfig)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=cfg.output_dir)
    folder = parser.parse_args().output_dir
    report = {**check_clock(cfg.source, folder), "synthetic": simulation()}
    data = json.dumps(report, indent=2)
    (folder / "sample_check.json").write_text(data, encoding="utf-8")
    print(data)


if __name__ == "__main__":
    main()
