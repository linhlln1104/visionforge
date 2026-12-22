"""Paired before/after check on synthetic image sequences with independent calibration.

Each run re-encodes the entire panel. Each tile has its own noise,
phase and frequency. The camera model is synthetic, the H.264 round trip is real.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from logic import MIN_CONFIRMED_PX, measure, position
from scipy.special import ndtr

from core.runner import write_table
from core.video import read_frames

N = 240
TOLERANCE_HZ = 0.05


@dataclass(frozen=True)
class Panel:
    seed: int
    fps: int = 30
    shoulder: bool = False


PANELS = {
    "first": [Panel(19412)],
    "calibration": [Panel(3214), Panel(3389)],
    "final": [Panel(41807), Panel(93641, 25, True)],
}


def cases(split, panel):
    rng = np.random.default_rng(panel.seed)
    controls = [(kind, 0.0) for kind in ("static", "drift", "pulse", "flicker") for _ in range(3)]
    if split == "calibration":
        groups = controls * 2
        noises, widths = (0.7, 3.0), (0.68, 1.20)
    else:
        first = split == "first"
        amplitudes = (0.025, 0.040, 0.050) if first else (0.020, 0.035, 0.050)
        groups = [("tone", a) for a in amplitudes for _ in range(4)] + controls
        noises = (0.8, 2.1) if first else (0.9, 2.5)
        widths = (0.72, 1.15) if first else (0.85, 1.05)
    rows = []
    for noise, width, (kind, amp) in product(noises, widths, groups):
        rate = rng.uniform(1.23, 7.44) if split == "final" else rng.uniform(1.3, 6.7)
        phase = rng.uniform(0, 2 * np.pi)
        rows.append(dict(kind=kind, amp=amp, noise=noise, width=width, rate=rate, phase=phase))
    return rows


def tile(rng, panel, kind, amp, noise, width, rate, phase):
    """Integrate a line profile across each pixel. Controls have no periodic displacement."""
    t = np.arange(N)[:, None, None] / panel.fps
    yy, xx = np.mgrid[:8, :11]
    tone = np.sin(2 * np.pi * rate * t + phase)
    offset = amp * tone
    if kind == "drift":
        offset = 0.15 * (t / (N / panel.fps) - 0.5)
    if kind == "pulse":
        offset = 0.15 * np.exp(-0.5 * ((t - 3.8) / 0.15)**2)
    d = xx - 5 - offset - (yy - 3.5) * 0.12
    line = ndtr((d + 0.5) / width) - ndtr((d - 0.5) / width)
    if panel.shoulder:
        side = ndtr((d - 0.5) / width) - ndtr((d - 1.5) / width)
        line = 0.8 * line + 0.2 * side
    light = 1 + 0.20 * tone if kind == "flicker" else 1
    raw = (28 + 235 * width * line) * light + rng.normal(0, noise, d.shape)
    return np.clip(raw.round(), 0, 255).astype(np.uint8)


def region(i):
    row, col = divmod(i, 12)
    y, x = row * 32 + 12, col * 32 + 10
    return np.s_[y:y + 8, x:x + 11]


def encode(path, specs, panel):
    rng = np.random.default_rng(panel.seed + 1)
    series = [tile(rng, panel, **item) for item in specs]
    writer = imageio_ffmpeg.write_frames(
        str(path), (384, 256), fps=panel.fps, codec="libx264", pix_fmt_in="gray",
        pix_fmt_out="yuv420p", output_params=["-crf", "12", "-threads", "1"],
        ffmpeg_log_level="error")
    writer.send(None)
    try:
        frame = np.full((256, 384), 28, np.uint8)
        for k in range(N):
            for i, frames in enumerate(series):
                frame[region(i)] = frames[k]
            writer.send(frame.tobytes())
    finally:
        writer.close()


def score(item, t, x, floor):
    fit = measure(t, x, 11, 0.4, 8, 6, small_floor_px=floor)
    # The step-6 estimator and its 0.30 power test are unchanged at RMS >= 0.04 px.
    # Below that threshold the old version unconditionally withheld the result.
    tc = t - t.mean()
    rms = np.std(x - np.polyval(np.polyfit(tc, x, 1), tc))
    before = None if rms < 0.04 else fit.hz
    target = item["rate"] if item["kind"] == "tone" else None

    def outcome(hz):
        if target is None:
            return "quiet" if hz is None else "false"
        if hz is None:
            return "miss"
        return "hit" if abs(hz - target) <= TOLERANCE_HZ else "wrong"

    return {**item, "target_hz": target, "before_hz": before, "after_hz": fit.hz,
            "after_peak_px": fit.peak_px, "before": outcome(before), "after": outcome(fit.hz),
            "status": fit.reason or "measured", "split_check": fit.split_check}


def panel_rows(folder, split, panel, floor):
    path = folder / f"panel_{panel.seed}.mp4"
    specs = cases(split, panel)
    encode(path, specs, panel)
    frames = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in read_frames(path)]
    if len(frames) != N:
        raise RuntimeError(f"Expected {N} H.264 frames, decoded {len(frames)}.")
    t = np.arange(N) / panel.fps
    rows = []
    for i, item in enumerate(specs):
        x = np.asarray([position(f[region(i)]) for f in frames])
        rows.append({"seed": panel.seed, "tile": i, **score(item, t, x, floor)})
    return rows


def benchmark(folder: Path, split: str):
    folder.mkdir(exist_ok=True, parents=True)
    floor = MIN_CONFIRMED_PX if split == "final" else 0.0
    rows = [r for panel in PANELS[split] for r in panel_rows(folder, split, panel, floor)]
    write_table(folder / "small_signals.csv", rows)
    summary = {}
    for stage in ("before", "after"):
        summary[stage] = {key: sum(r[stage] == key for r in rows)
                          for key in ("hit", "miss", "wrong", "quiet", "false")}
        for amplitude in sorted({r["amp"] for r in rows if r["kind"] == "tone"}):
            summary[stage][f"hits_{amplitude:.3f}px"] = sum(
                r[stage] == "hit" and r["amp"] == amplitude for r in rows)
    if split == "calibration":
        maximum = max((r["after_peak_px"] for r in rows if r["split_check"]), default=0)
        summary["calibrated_floor_px"] = math.ceil(maximum * 1000) / 1000
    else:
        summary["floor_px"] = floor
    data = json.dumps(summary, indent=2)
    (folder / "small_signals.json").write_text(data, encoding="utf-8")
    print(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parents[2] / "outputs" /
                        "motion-magnification-check")
    parser.add_argument("--split", choices=PANELS, default="final")
    args = parser.parse_args()
    benchmark(args.output_dir / args.split, args.split)
