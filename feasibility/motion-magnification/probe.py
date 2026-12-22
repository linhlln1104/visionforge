"""Feasibility only. Track a bright wire and enlarge its periodic horizontal displacement."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import lombscargle

from core.video import VideoWriter

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "clock-480.webm"
SHA256 = "b5374aeb2a93782c91eef143cbc4355fad8787200f0e5a5fe4886a2a767f9b6c"
# Fixed from the first six seconds. The rest of the recording is the temporal holdout.
WIRE = np.s_[42:50, 329:340]
SCREW = np.s_[52:60, 214:225]
FREQ = np.arange(400, 8001) / 1000
GAIN = 6


def wire_x(patch):
    """Centroid of positive contrast above each row's median."""
    mass = np.maximum(0, patch - np.median(patch, axis=1, keepdims=True))
    return float(mass.sum(axis=0) @ np.arange(patch.shape[1]) / mass.sum())


def pendulum_x(gray):
    """Independent large-motion reference using a different area and a binary mask."""
    mask = (gray[442:451, 244:362] > 140).astype(np.uint8)
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    return 244 + centers[1 + stats[1:, cv2.CC_STAT_AREA].argmax(), 0]


def crossings(t, x):
    """Left to right crossings of a vertical line through the pendulum's path."""
    i = np.flatnonzero((x[:-1] < 306) & (x[1:] >= 306))
    return t[i] + (306 - x[i]) / (x[i + 1] - x[i]) * (t[i + 1] - t[i])


def fit(t, x):
    """Lomb-Scargle on presentation timestamps. No assumption of constant frame rate."""
    tc = t - t.mean()
    y = x - np.polyval(np.polyfit(tc, x, 1), tc)
    if np.std(y) < 0.04:
        return {"hz": None, "reason": "rms_under_0.04px"}, np.zeros_like(x)
    power = lombscargle(tc, y, 2 * np.pi * FREQ, normalize=True)
    if power.max() < 0.30:
        return {"hz": None, "reason": "weak_peak"}, np.zeros_like(x)
    f = FREQ[np.argmax(power)]
    phi = 2 * np.pi * tc * f
    xy = np.column_stack([np.sin(phi), np.cos(phi)])
    coeff = np.linalg.lstsq(xy, y, rcond=None)[0]
    return {"hz": float(f), "peak_px": float(np.linalg.norm(coeff)),
            "power": float(power.max())}, xy @ coeff


def synthetic():
    """Independent test inputs, calibrated analytically in pixels. No source video pixels."""
    rng = np.random.default_rng(840)
    t = np.arange(300) / 30
    yy, xx = np.mgrid[0:8, 0:11]
    results = []
    for hz, amp in [(2.37, 0.15), (6.23, 0.45), (4.04, 0.05), (0, 0), (24, 0.35)]:
        center = 5 + amp * np.sin(2 * np.pi * hz * t + 0.8)
        patches = 28 + 95 * np.exp(-0.5 * ((xx - center[:, None, None] - (yy - 3.5)
                                           * 0.15) / 0.95)**2)
        patches = np.rint(patches + rng.normal(0, 1.5, patches.shape)).astype(np.uint8)
        result, _ = fit(t, np.array([wire_x(p) for p in patches]))
        results.append({"truth_hz": hz, "truth_peak_px": amp, **result})
    return results


def measure(t, x, ref):
    results = []
    for start, end in [(0, 6), (6, 11), (11, 16), (16, 21), (6, 21)]:
        take = (t >= start) & (t < end)
        c = crossings(t[take], ref[take])
        result, fitted = fit(t[take], x[take])
        results.append({"seconds": [start, end], "frames": int(take.sum()),
                        "crossings": c.tolist(), "ref_hz": (len(c) - 1) / (c[-1] - c[0]),
                        "raw_range_px": float(np.ptp(x[take])), **result})
    return results, fitted


def read_source():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Expected the 480p VP9 Wikimedia transcode (see README).")
    t, x, ref, screw, frames = [], [], [], [], []
    cap = cv2.VideoCapture(str(SOURCE))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        sec = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        t.append(sec)
        x.append(wire_x(gray[WIRE]))
        ref.append(pendulum_x(gray))
        if 6 <= sec < 21:
            frames.append(frame)
            screw.append(wire_x(gray[SCREW]))
    cap.release()
    assert min(np.diff(t)) > 0, "Decoder must return presentation timestamps"
    return np.array(t), np.array(x), np.array(ref), np.array(screw), frames


SEA = (184, 220, 59)
GOLD = (84, 182, 245)
WHITE = (243, 245, 245)
GRAY = (160, 151, 141)
ZOOM = 30


def label(img, x, y, text, scale=0.55, color=WHITE, thick=1):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def canvas(t, x, ref, stats):
    panel = np.full((720, 1280, 3), (27, 23, 17), dtype=np.uint8)
    label(panel, 32, 48, "Clock mechanism", 1.02, WHITE, 2)
    label(panel, 32, 79, "Periodic motion from a single 11 x 8 pixel window", 0.57, GRAY)
    label(panel, 548, 48, f"{stats['hz']:.3f} Hz", 1.0, SEA, 2)
    label(panel, 548, 79, "WIRE FREQUENCY", 0.49, SEA)
    label(panel, 914, 48, f"{stats['peak_px']:.3f} px", 1.0, GOLD, 2)
    label(panel, 914, 79, "INPUT PEAK AMPLITUDE", 0.49, GOLD)
    label(panel, 32, 122, "01    SOURCE", 0.55)
    label(panel, 548, 122, "02    INPUT", 0.55)
    label(panel, 914, 122, f"03    MOTION x{GAIN}", 0.55)
    label(panel, 548, 412, "Both crops use the same zoom and contrast.", 0.58, WHITE)
    label(panel, 548, 443, "Only the fitted horizontal oscillation is amplified.", 0.58, GRAY)
    label(panel, 548, 484, "Reference", 0.60, GOLD)
    label(panel, 680, 484, f"{stats['ref_hz']:.3f} Hz from lower pendulum", 0.60)
    label(panel, 32, 545, "Wire", 0.59, SEA)
    label(panel, 104, 545, "Pendulum", 0.59, GOLD)
    label(panel, 846, 545, "Horizontal position, normalized separately", 0.52, GRAY)
    cv2.line(panel, (32, 606), (1244, 606), (62, 55, 51), 1)
    for v, color in [(ref, GOLD), (x, SEA)]:
        y = 606 - (v - v.mean()) * 40 / np.max(np.abs(v - v.mean()))
        pts = np.column_stack([32 + (t - 6) * 1212 / 15, y])
        cv2.polylines(panel, [np.rint(pts).astype('int32')], False, color, 2, cv2.LINE_AA)
    for sec in range(6, 22, 3):
        label(panel, round(32 + (sec - 6) * 1212 / 15) - 14, 686, f"{sec} s", 0.5, GRAY)
    return panel


def preview(frame, t, wave, layout):
    img = layout.copy()
    img[135:495, 32:512] = cv2.resize(frame, (480, 360), interpolation=cv2.INTER_AREA)
    cv2.circle(img, (283, 169), 11, SEA, 2, cv2.LINE_AA)
    cv2.line(img, (262, 454), (262, 480), GOLD, 2)
    label(img, 410, 122, f"{t:.2f} s", 0.55, SEA)
    cursor = round(32 + (t - 6) * 1212 / 15)
    cv2.line(img, (cursor, 557), (cursor, 656), WHITE, 1)
    patch = cv2.cvtColor(frame[WIRE], cv2.COLOR_BGR2GRAY)
    large = cv2.resize(patch, (330, 240), interpolation=cv2.INTER_CUBIC)
    # Fade the outer 20 display pixels to the local median to soften padding seams.
    taper = np.minimum(np.arange(330), np.arange(329, -1, -1)).clip(max=20) / 20
    center = float(np.median(patch))
    large = np.rint(center + taper * (large - center)).astype(np.uint8)
    for offset, shift in [(548, 0), (914, (GAIN - 1) * wave * ZOOM)]:
        matrix = np.float32([[1, 0, shift], [0, 1, 0]])
        crop = cv2.warpAffine(large, matrix, (330, 240), borderValue=center)
        img[135:375, offset:offset + 330] = cv2.convertScaleAbs(crop, alpha=1.8)[..., None]
        for y in [134, 375]:
            cv2.line(img, (offset + 165, y), (offset + 165, y + (8 if y < 150 else -8)), SEA, 2)
    return img


def video(t, x, ref, frames, wave, stats):
    path = HERE / "clock-comparison.mp4"
    take = (t >= 6) & (t < 21)
    layout = canvas(t[take], x[take], ref[take], stats)
    with VideoWriter(path, fps=20, crf=19) as writer:
        for frame, sec, dx in zip(frames, t[take], wave, strict=True):
            writer.write(preview(frame, sec, dx, layout))
    # Re-read the encoded video to quantify displayed motion and save both phases.
    cap = cv2.VideoCapture(str(path))
    xs, examples, samples = [], [], []
    for i in range(len(wave)):
        ok, img = cap.read()
        assert ok
        xs.append([wire_x(img[150:360, j:j + 330, 0]) / ZOOM for j in (548, 914)])
        if i % 10 == 0:
            tile = img[385:495, 182:344].copy()
            label(tile, 8, 20, f"{6 + i / 20:.1f}", 0.5)
            samples.append(tile)
        if i in (np.argmax(wave[40:60]) + 40, np.argmin(wave[40:60]) + 40):
            examples.append(img)
    cap.release()
    side = [e[93:393, 526:1268] for e in examples]
    sheet = np.vstack([np.hstack(samples[i:i + 6]) for i in range(0, len(samples), 6)])
    cv2.imwrite(str(HERE / "visual-check.jpg"), sheet)
    cv2.imwrite(str(HERE / "phases.jpg"), np.vstack(side))
    cv2.imwrite(str(HERE / "preview.jpg"), examples[0])
    # Project onto the measured sinusoid, keeping its phase fixed.
    dx = np.array(xs)
    coeff = np.linalg.lstsq(wave[:, None], dx - dx.mean(axis=0), rcond=None)[0][0]
    return {"frames": len(xs), "nominal_gain": GAIN, "encoded_gain": coeff[1] / coeff[0]}


if __name__ == "__main__":
    times, wire, pendulum, screw, holdout = read_source()
    clock, wave = measure(times, wire, pendulum)
    displayed = video(times, wire, pendulum, holdout, wave, clock[-1])
    static, _ = fit(times[(times >= 6) & (times < 21)], screw)
    report = {"clock": clock, "screw": static, "synthetic": synthetic(), "display": displayed}
    print(json.dumps(report, indent=2))
    (HERE / "measurements.json").write_text(json.dumps(report, indent=2))
