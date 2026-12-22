"""Render measured examples with one image from before and one from after each origin."""

import csv

import cv2
import numpy as np
from samples import DROP, HERE, HORIZON, MIN


def examples(table, images):
    # The unavailable future preview only affects rendering, never the score.
    data = table.loc[[t + HORIZON * MIN in images for t in table.origin]]
    error = (data.sky - data.observed).abs()
    gain = np.minimum((data.history - data.observed).abs(), (data.current - data.observed).abs())
    real = data.current - data.observed >= DROP
    alarm = data.current - data.sky >= DROP
    choices = [
        ("Drop detected", real & alarm, gain - error),
        ("Accurate forecast", gain > error, -error),
        ("Largest gain over both", gain > error, gain - error),
        ("False alarm", ~real & alarm, error),
        ("Missed drop", real & ~alarm, error),
        ("Largest sky error", error >= 0, error),
    ]
    seen = set()
    for label, mask, metric in choices:
        if mask.any():
            index = metric.loc[mask].idxmax()
            if index not in seen:
                seen.add(index)
                yield label, data.loc[index]


def review(table, images, pv):
    rows = list(examples(table, images))
    canvas = np.full((88 + 270 * len(rows), 1220, 3), (247, 247, 242), np.uint8)
    ink, muted = (46, 46, 22), (105, 95, 78)
    teal, red = (108, 120, 5), (55, 65, 180)

    def text(x, y, label, color=ink, scale=0.56, width=1):
        cv2.putText(
            canvas, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, width, cv2.LINE_AA
        )

    text(18, 32, "Stanford SKIPP'D   /   5-minute PV forecast", scale=0.8, width=2)
    text(18, 65, "Input at t-1", muted)
    text(255, 65, "Review only at t+5", muted)
    text(507, 65, "Forecast origin & output (kW)", muted)
    text(890, 65, "Meter    t-10 to t+5", muted)
    for n, (label, row) in enumerate(rows):
        t = row.origin.to_pydatetime()
        y = 85 + n * 270
        for x, offset in [(18, -1), (256, HORIZON)]:
            stamp = t + offset * MIN
            canvas[y : y + 218, x : x + 218] = cv2.resize(images[stamp], (218, 218))
            text(x, y + 241, stamp.strftime("%d %b %H:%M"), muted)
        print(label, t, row.current, row.sky, row.observed)
        accent = red if label in ("Missed drop", "False alarm", "Largest sky error") else teal
        text(507, y + 24, label, accent, 0.66, 2)
        text(507, y + 56, t.strftime("%Y-%m-%d  %H:%M"), muted)
        for i, (name, value, color) in enumerate(
            [
                ("Persistence", row.current, muted),
                ("History", row.history, muted),
                ("History + sky", row.sky, accent),
                ("Meter at t+5", row.observed, ink),
            ]
        ):
            text(507, y + 98 + i * 35, name, color)
            text(708, y + 98 + i * 35, f"{value:5.2f}", color, 0.62, 2)
        values = [pv[t + offset * MIN] for offset in range(-10, HORIZON + 1)]
        top = max(*values, row.sky, 3.0) * 1.12
        bottom = min(0, row.sky)

        def point(i, value, y=y, bottom=bottom, top=top):
            return 892 + i * 19, y + 203 - int((value - bottom) / (top - bottom) * 177)

        for h in (0, top / 2, top):
            cv2.line(canvas, point(0, h), point(15, h), (222, 224, 220), 1, cv2.LINE_AA)
            text(824, point(0, h)[1] + 5, f"{h:.1f}", muted, 0.45)
        cv2.line(canvas, point(10, 0), point(10, top), muted, 1, cv2.LINE_AA)
        for i in range(15):
            cv2.line(canvas, point(i, values[i]), point(i + 1, values[i + 1]), ink, 2, cv2.LINE_AA)
        cv2.circle(canvas, point(15, row.sky), 6, accent, -1, cv2.LINE_AA)
        text(1078, y + 223, "t", muted)
        text(1148, y + 223, "t+5", muted)
        text(887, y + 246, "Dot = forecast with sky", accent, 0.48)
    if not cv2.imwrite(str(HERE / "review.jpg"), canvas):
        raise OSError("Could not write review.jpg")


def gallery(images):
    """Each pair shows camera frames at the two meter timestamps, after scoring."""
    with (HERE / "drops.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    by_name = {t.strftime("%Y%m%d%H%M%S.jpg"): img for t, img in images.items()}
    page = np.full((60 + (len(rows) + 3) // 4 * 182, 1240, 3), 246, np.uint8)
    ink = (46, 46, 22)
    cv2.putText(
        page,
        "Measured drops   /   Dec 2017    |    t and t + 5 min",
        (14, 35),
        0,
        0.8,
        ink,
        2,
        cv2.LINE_AA,
    )
    for i, row in enumerate(rows):
        x, y = 12 + 310 * (i % 4), 56 + 182 * (i // 4)
        for key, off in (("image_t", 0), ("image_t_plus_5", 143)):
            if row[key]:
                page[y : y + 140, x + off : x + off + 140] = cv2.resize(
                    by_name[row[key]], (140, 140)
                )
        label = f"{row['max_drop_t'][8:16]}    -{float(row['loss_kw']):.2f} kW"
        cv2.putText(page, label, (x, y + 164), 0, 0.54, ink, 1, cv2.LINE_AA)
    if not cv2.imwrite(str(HERE / "drops.jpg"), page):
        raise OSError("Could not write drops.jpg")
