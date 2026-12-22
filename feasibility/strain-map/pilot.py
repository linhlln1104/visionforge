"""Compare incremental Lucas-Kanade with correlation against the initial texture."""

import argparse
import csv
import io
import json
import time
import zipfile
from pathlib import Path

import cv2 as cv
import numpy as np
from fetch import CACHE

HOME = Path(__file__).parent
W = 25
RAD = 9


def frames(code):
    with zipfile.ZipFile(CACHE / f"{code}.zip") as src:
        for name in sorted(n for n in src.namelist() if n.lower().endswith(".png")):
            raw = cv.imdecode(np.frombuffer(src.read(name), np.uint8), cv.IMREAD_GRAYSCALE)
            if raw.shape[0] < raw.shape[1]:
                raw = cv.rotate(raw, cv.ROTATE_90_CLOCKWISE)
            yield int(name[-8:-4]), raw


def grid(frame):
    h, w = frame.shape
    profile = np.mean(frame[h // 3 : 2 * h // 3], axis=0)
    x = np.flatnonzero(profile > (profile.max() + np.percentile(profile, 10)) * 0.5)
    left, right = x.min(), x.max()
    span = right - left
    center = (left + right) / 2
    if not 0.15 * w < span < 0.9 * w:
        raise ValueError("No clear specimen edges")
    xs = center + np.linspace(-0.38, 0.38, 9) * span
    ys = h / 2 + np.linspace(-1.2, 1.2, 25) * min(span, 0.22 * h)
    return np.float32(np.stack(np.meshgrid(xs, ys), axis=-1)).reshape(-1, 2)


def lk(a, b, pts):
    args = dict(winSize=(31, 31), maxLevel=2)
    nxt, st, _ = cv.calcOpticalFlowPyrLK(a, b, pts, None, **args)
    rev, ok, _ = cv.calcOpticalFlowPyrLK(b, a, nxt, None, **args)
    err = np.linalg.norm(rev - pts, axis=1)
    return nxt, (st.ravel() & ok.ravel()).astype(bool) & (err <= 0.75), err


def ncc(frame, before, templates):
    out = before.copy()
    scores = np.zeros(len(out))
    for i, (pt, template) in enumerate(zip(before, templates, strict=True)):
        side = W + 2 * RAD
        search = cv.getRectSubPix(frame, (side, side), tuple(pt))
        corr = cv.matchTemplate(search, template, cv.TM_CCOEFF_NORMED)
        _, peak, _, (x, y) = cv.minMaxLoc(corr)
        if x in (0, 2 * RAD) or y in (0, 2 * RAD):
            continue

        def refine(a, b, peak=peak):
            return 0.5 * (b - a) / max(1e-7, 2 * peak - a - b)

        out[i] += (
            x - RAD + refine(corr[y, x - 1], corr[y, x + 1]),
            y - RAD + refine(corr[y - 1, x], corr[y + 1, x]),
        )
        scores[i] = peak
    return out, scores >= 0.55


def measure(p0, p, ok):
    a, b = [x.reshape(25, 9, 2) for x in (p0, p)]
    init = np.linalg.norm(a[2:] - a[:-2], axis=2)
    lengths = np.linalg.norm(b[2:] - b[:-2], axis=2)
    local = (lengths / init - 1) * 100
    keep = ok.reshape(25, 9)
    valid = keep[:-2] & keep[1:-1] & keep[2:] & (local > -5) & (local < 35)
    gauge = (np.linalg.norm(b[-1] - b[0], axis=1) / np.linalg.norm(a[-1] - a[0], axis=1) - 1) * 100
    use = keep[-1] & keep[0]
    return np.where(valid, local, np.nan), float(np.median(gauge[use])) if use.sum() >= 5 else None


def check(frame, p0):
    out = {}
    for name, scale, tx, ty in [("static", 1, 0, 0), ("rigid", 1, 4, 3), ("stretch", 1.01, 0, 0)]:
        mat = np.float32([[1, 0, tx], [0, scale, ty + (1 - scale) * frame.shape[0] / 2]])
        warped = cv.warpAffine(frame, mat, (frame.shape[1], frame.shape[0]))
        p, ok, _ = lk(frame, warped, p0)
        templ = [cv.getRectSubPix(frame, (W, W), tuple(q)) for q in p0]
        q, good = ncc(warped, p0, templ)
        both = ok & good & (np.linalg.norm(q - p, axis=1) <= 2)
        local, g = measure(p0, q, both)
        target = (scale - 1) * 100
        expected = cv.transform(p0[:, None, :], mat)[:, 0, :]
        out[name] = dict(
            gauge=g,
            expected=round(target, 2),
            drift_px=float(np.median(np.linalg.norm(expected[both] - q[both], axis=1))),
            cells=int(np.isfinite(local).sum()),
            mae_pp=float(np.nanmean(abs(local - target))),
        )
    return out


def analyze(code):
    t = time.perf_counter()
    stream = frames(code)
    first, base = next(stream)
    p0 = grid(base)
    controls = check(base, p0)
    templ = [cv.getRectSubPix(base, (W, W), tuple(pt)) for pt in p0]
    p = q = p0
    prev = base
    alive = np.ones(len(p0), bool)
    stable = alive.copy()
    details = []
    states = []
    for idx, frame in stream:
        p, ok, err = lk(prev, frame, p)
        q, good = ncc(frame, q, templ)
        alive &= ok
        stable &= good
        dist = np.linalg.norm(q - p, axis=1)
        both = alive & stable & (dist <= 2)
        local, g = measure(p0, q, both)
        valid = np.isfinite(local).sum()
        _, lk_g = measure(p0, p, alive)
        _, ncc_g = measure(p0, q, stable)
        span = q.reshape(25, 9, 2)
        # A connected dark path across most of the gauge is consistent with a gap.
        cx, cy = np.rint(span[12, 4]).astype(int)
        mask = frame[max(0, cy - 320) : cy + 320, cx - 105 : cx + 105]
        _, _, regions, _ = cv.connectedComponentsWithStats(
            (mask < base.mean() * 0.55).astype(np.uint8)
        )
        gap = bool(len(regions) > 1 and regions[1:, cv.CC_STAT_WIDTH].max() > 140)
        safe = valid >= 0.80 * local.size and not gap
        details.append(
            dict(
                frame=idx,
                lk_points=int(alive.sum()),
                ncc_points=int(stable.sum()),
                agreeing_points=int(both.sum()),
                valid_cells=int(valid),
                fb_median=float(np.median(err)),
                lk_percent=lk_g,
                ncc_percent=ncc_g,
                gauge_percent=g if safe else None,
                dark_gap=int(gap),
            )
        )
        states.append((q.copy(), local))
        prev = frame
    with zipfile.ZipFile(CACHE / "timeSeries.zip") as z:
        series = np.loadtxt(io.BytesIO(z.read(f"timeSeries/{code}_timeSeries.dat")))
    with (HOME / f"{code}.csv").open("w", newline="", encoding="utf8") as f:
        table = csv.DictWriter(f, fieldnames=details[0].keys(), lineterminator="\n")
        table.writeheader()
        table.writerows(details)
    np.savez_compressed(
        CACHE / f"{code}.npz",
        grid=p0,
        coords=np.array([s[0] for s in states]),
        local=np.array([s[1] for s in states]),
    )
    info = dict(
        first=first,
        shape=base.shape,
        frames=len(details) + 1,
        force_rows=len(series),
        index=[int(series[0, 0]), int(series[-1, 0])],
        force_peak=float(series[:, 2].max()),
        force_peak_index=int(series[series[:, 2].argmax(), 0]),
        last_force=float(series[-1, 2]),
        seconds=round(time.perf_counter() - t, 2),
        control=controls,
    )
    print(json.dumps(info, indent=2))
    (CACHE / f"{code}.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    for ix in [0, len(details) // 2, -6, -3, -2, -1]:
        print(details[ix])


if __name__ == "__main__":
    cv.setNumThreads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("sample", choices=["01", "02"])
    args = parser.parse_args()
    analyze("1e-1mac" + args.sample)
