"""Construct minute-level, forward-looking forecast samples without resampling the meter."""

import pickletools
import tarfile
from datetime import date, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
MIN = timedelta(minutes=1)
HORIZON = 5
DROP = 3.0
START, STOP = 9 * 60, 16 * 60 - HORIZON
TRAIN = [date(2017, 11, n) for n in range(1, 5)]
TEST = [date(2017, 12, n) for n in range(25, 32)]


def stanford_test_days():
    # This object array contains pickled datetimes. Read its opcodes without executing them.
    with (CACHE / "times_test.npy").open("rb") as f:
        assert np.lib.format.read_magic(f) == (1, 0)
        shape, _, _ = np.lib.format.read_array_header_1_0(f)
        days = [
            date(int.from_bytes(b[:2], "big"), b[2], b[3])
            for op, b, _ in pickletools.genops(f)
            if op.name == "SHORT_BINBYTES" and len(b) == 10
        ]
    if shape != (len(days),) or len(set(days)) != 20:
        raise ValueError("Stanford's timestamp format has changed.")
    return set(days)


def meter():
    table = pd.read_csv(CACHE / "2017_pv_raw.csv", parse_dates=["Date"])
    dup = table.Date.duplicated(keep=False)
    print("Repeated meter times excluded", table.Date[dup].nunique())
    table = table.loc[~dup].set_index("Date").Huang_E4102_kW
    return {stamp.to_pydatetime(): v for stamp, v in table.items() if stamp.month in (11, 12)}


def frames(month, days):
    """No extraction to disk. Retain 256 px previews and detect repeats without the clock."""
    images = {}
    duplicate = set()
    times = []
    with tarfile.open(CACHE / f"2017_{month}_images_raw.tar") as archive:
        for entry in archive:
            if not entry.isfile() or not entry.name.endswith(".jpg"):
                continue
            stamp = datetime.strptime(Path(entry.name).stem, "%Y%m%d%H%M%S")
            if stamp.date() not in days:
                continue
            times.append(stamp)
            minute = stamp.replace(second=0)
            if minute in images:
                duplicate.add(minute)
                continue
            data = np.frombuffer(archive.extractfile(entry).read(), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_REDUCED_COLOR_8)
            if img is not None and img.shape == (256, 256, 3):
                images[minute] = img
    for minute in duplicate:
        images.pop(minute)
    repeated = {
        t
        for t in images
        if t - MIN in images and np.array_equal(images[t][16:-16], images[t - MIN][16:-16])
    }
    for minute in repeated:
        images.pop(minute)
    audit = {
        "images": len(times),
        "min_clock": min(times).isoformat(),
        "max_clock": max(times).isoformat(),
        "seconds": sorted({t.second for t in times}),
        "duplicate_minutes": len(duplicate),
        "repeated_images": len(repeated),
        "usable_images": len(images),
    }
    return images, audit


def history(x, minute):
    """Power through origin t inclusive. Calendar features identical for both regressions."""
    hour = (minute - 12 * 60) / 60
    return [
        hour,
        hour**2,
        x[-1],
        *(x[-1] - x[-1 - lag] for lag in [1, 2, 3, 5, 10, 15]),
        np.std(x[-5:]),
        np.std(x),
        x[-1] - np.mean(x),
        x[-1] - np.mean(x[-5:]),
    ]


Y, X = np.mgrid[:128, :128]
SKY = (X - 64) ** 2 + (Y - 59) ** 2 <= 54**2


def vision(old, new):
    """A brightness peak and cloud proxies, not a calibrated cloud or solar-position model."""
    a, b = [cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA) for img in (old, new)]
    g0, g1 = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in (a, b)]
    flow = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    blue, _, red = cv2.split(b.astype(float))
    color = (blue - red) / (blue + red + 1.0)
    cloud = color < 0.1
    brightness = cv2.GaussianBlur(g1, (15, 15), 0)
    _, _, _, (xp, yp) = cv2.minMaxLoc(brightness, mask=SKY.astype(np.uint8))
    near = SKY & ((X - xp) ** 2 + (Y - yp) ** 2 < 16**2)
    dx, dy = np.median(flow[near], axis=0)
    features = [
        g1[SKY].mean(),
        g1[SKY].std(),
        color[SKY].mean(),
        cloud[SKY].mean(),
        (g1[SKY] > 245).mean(),
        g1[near].mean(),
        color[near].mean(),
        (np.abs(g1.astype(float) - g0))[near].mean(),
        dx,
        dy,
        np.mean(np.linalg.norm(flow[SKY], axis=1)),
    ]
    for sector in (X < 64, X >= 64, Y < 59, Y >= 59):
        features.append(cloud[SKY & sector].mean())
    return features


def samples(days, pv):
    images, audit = frames(days[0].month, days)
    rows, power, sky = [], [], []
    no_images = no_meter = 0
    for day in days:
        for m in range(START, STOP + 1):
            t = datetime.combine(day, datetime.min.time()) + m * MIN
            # A meter reading may represent an average. Forecast after t is complete.
            # Images labeled t-2 and t-1 are the latest inputs, never t or later.
            if t - 2 * MIN not in images or t - MIN not in images:
                no_images += 1
                continue
            values = np.array([pv.get(t + i * MIN, np.nan) for i in range(-15, HORIZON + 1)])
            if not np.isfinite(values).all() or values.min() < 0:
                no_meter += 1
                continue
            rows.append((t, values[-HORIZON - 1], values[-1]))
            power.append(history(values[:-HORIZON], m))
            sky.append(vision(images[t - 2 * MIN], images[t - MIN]))
    data = pd.DataFrame(rows, columns=["origin", "current", "observed"])
    audit["scheduled"] = (STOP - START + 1) * len(days)
    audit["accepted"] = len(rows)
    audit["missing_image_pair"] = no_images
    audit["invalid_meter_after_images"] = no_meter
    return data, np.array(power), np.array(sky), images, audit
