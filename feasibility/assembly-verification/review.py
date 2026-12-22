"""Contact sheets for checking boxes against the actual RGB recordings."""
import csv
import json
import textwrap

import cv2
import numpy as np
from fetch import CLIPS, ROOT
from score import OUT, STEPS, truth

CASES = {
    CLIPS[0]: [(47.7, "Label: rear chassis + first pin"), (119, "First evidence of rear chassis"),
               (274, "Complete state")],
    CLIPS[1]: [(83, "Label: front chassis wrong"), (90, "Front chassis marked installed"),
               (262.5, "No stable state at the end")],
    CLIPS[2]: [(167, "Early: front wheels"), (191.3, "Label: front wheels"),
               (257, "Complete state")],
    CLIPS[3]: [(105.6, "Label: incorrect rear pin"), (169, "Rear pin marked installed"),
               (259, "Incomplete state at the end")],
}


def draw(v, idx, title, rows, width):
    v.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, image = v.read()
    if not ok:
        raise ValueError(idx)
    det = rows.get(idx)
    if det and det["state"] != "-":
        x, y, x2, y2 = (int(det[k]) for k in ("x", "y", "x2", "y2"))
        cv2.rectangle(image, (x, y), (x2, y2), (89, 202, 255), 5)
        desc = f'{det["state"]}    conf {float(det["confidence"]):.2f}'
    elif det:
        desc = "no detection over threshold"
    else:
        desc = "label frame outside 2 Hz sample"
    h = round(width * 9 / 16)
    tile = np.full((h + 76, width, 3), (37, 29, 22), np.uint8)
    tile[:h] = cv2.resize(image, (width, h), interpolation=cv2.INTER_AREA)
    for j, line in enumerate([f"{idx / 10:.1f} s     {desc}", *textwrap.wrap(title, 41)][:3]):
        cv2.putText(tile, line, (8, h + 19 + 22 * j), cv2.FONT_HERSHEY_SIMPLEX,
                    .46, (224, 211, 198) if j == 0 else (86, 209, 255), 1, cv2.LINE_AA)
    return tile


if __name__ == "__main__":
    with (OUT / "detections.csv").open(newline="") as f:
        data = list(csv.DictReader(f))
    summary = json.loads((OUT / "summary.json").read_text())
    grid = []
    for clip in CLIPS:
        v = cv2.VideoCapture(str(ROOT / f"{clip}.mp4"))
        rows = {int(r["frame"]): r for r in data if r["clip"] == clip}
        grid.append(np.hstack([draw(v, round(t * 10), f"{clip}   {title}", rows, 460)
                               for t, title in CASES[clip]]))
        events = {}
        for step, t in truth(clip)[0].items():
            events.setdefault(round(t * 10), []).append("GT " + STEPS[step])
        for t, label in truth(clip)[2]:
            events.setdefault(round(t * 10), []).append("GT " + label)
        for t, state in summary[clip]["changes"]:
            events.setdefault(round(t * 10), []).append("Confirmed " + state)
        tiles = [draw(v, i, ", ".join(events[i]), rows, 400) for i in sorted(events)]
        while len(tiles) % 3:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i+3]) for i in range(0, len(tiles), 3)])
        cv2.imwrite(str(OUT / f"{clip}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        v.release()
    cv2.imwrite(str(OUT / "review.jpg"), np.vstack(grid), [cv2.IMWRITE_JPEG_QUALITY, 91])
