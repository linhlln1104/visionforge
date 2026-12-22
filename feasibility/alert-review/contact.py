"""Contact sheets of the fresh alerts with their labels and the decisions: ``python contact.py``.

Writes contact-<kind>.jpg here, one tile per alert (a fall gets a second tile, 2 s later), sorted by
label, and contact-mistakes.jpg. ABODA states no licence, so its sheet goes to cache/ and is not
part of the repository. Mixkit clips are shown only when mixkit_licences.csv says "Free License".
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from collect import read_csv
from generate import CACHE

HERE = Path(__file__).resolve().parent
GROUPS = {"fall": ("fall",), "ppe": ("hard_hat", "vest"), "helmet": ("helmet",),
          "object": ("object",)}
LOCAL_ONLY = ("object",)
WIDTH, HEIGHT, HEAD = 256, 176, 34
COLOURS = {"real": (80, 200, 80), "false": (80, 80, 235), "ambiguous": (170, 170, 170)}
ORDER = ("real", "false", "ambiguous")


def showable(alerts: list[dict]) -> list[dict]:
    """Without the Mixkit clips that are restricted, or whose licence is not recorded."""
    free = {r["clip"] for r in read_csv(HERE / "mixkit_licences.csv")
            if r["licence"] == "Mixkit Stock Video Free License"}
    return [a for a in alerts if not a["clip"].startswith("mix") or a["clip"] in free]


def picture(entry: dict, name: str) -> np.ndarray:
    """The marked frame, cut to the box and its surroundings, fitted into one tile."""
    image = cv2.imread(str(CACHE / "pictures" / entry["id"] / f"{name}.png"))
    scale = 1280 / float(entry["long_side"])
    x0, y0, x1, y1 = (float(entry[k]) * scale for k in ("x0", "y0", "x1", "y1"))
    pad = 0.35 if entry["kind"] in ("hard_hat", "vest") else 0.9
    px, py = max(40, pad * (x1 - x0)), max(40, pad * (y1 - y0))
    image = image[max(0, int(y0 - py)):int(y1 + py), max(0, int(x0 - px)):int(x1 + px)]
    fit = min(WIDTH / image.shape[1], HEIGHT / image.shape[0])
    image = cv2.resize(image, None, fx=fit, fy=fit, interpolation=cv2.INTER_AREA)
    tile = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    tile[: image.shape[0], : image.shape[1]] = image[:HEIGHT, :WIDTH]
    return tile


def tile(entry: dict) -> list[np.ndarray]:
    out = []
    for name in ("full", "late") if entry["kind"] == "fall" else ("full",):
        head = np.zeros((HEAD, WIDTH, 3), np.uint8)
        text = entry["id"] if name == "full" else "+2 s"
        cv2.putText(head, text, (3, 13), 0, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        if name == "full":
            wrong = (entry["label"], entry["decision"]) in (("real", "dismiss"), ("false", "keep"))
            note = (f"{entry['kind']}: {entry['label']} / {entry['decision']}"
                    f"{'  X' if wrong else ''}")
            cv2.putText(head, note, (3, 29), 0, 0.45, COLOURS[entry["label"]], 1, cv2.LINE_AA)
        out.append(np.vstack([head, picture(entry, name)]))
    return out


def mistakes(alerts: list[dict]) -> None:
    """Whole marked frames of what went wrong; beside them the crop, or a fall 2 s later."""
    rows = []
    for entry in alerts:
        wrong = (entry["label"], entry["decision"]) in (("real", "dismiss"), ("false", "keep"))
        bed = entry["kind"] == "fall" and entry["label"] == "ambiguous"
        if entry["kind"] in LOCAL_ONLY or not (wrong or bed):
            continue
        row = np.zeros((HEAD + 270, 960, 3), np.uint8)
        text = f"{entry['id']}  {entry['kind']}: {entry['label']} / {entry['decision']}"
        cv2.putText(row, text, (3, 20), 0, 0.5, COLOURS[entry["label"]], 1, cv2.LINE_AA)
        for left, name in ((0, "full"), (485, "late" if entry["kind"] == "fall" else "crop")):
            image = cv2.imread(str(CACHE / "pictures" / entry["id"] / f"{name}.png"))
            fit = min(475 / image.shape[1], 270 / image.shape[0])
            image = cv2.resize(image, None, fx=fit, fy=fit, interpolation=cv2.INTER_AREA)
            row[HEAD : HEAD + image.shape[0], left : left + image.shape[1]] = image
        rows.append(row)
    rows += [np.zeros_like(rows[0])] * (len(rows) % 2)
    half = len(rows) // 2
    sheet = np.hstack([np.vstack(rows[:half]), np.vstack(rows[half:])])
    cv2.imwrite(str(HERE / "contact-mistakes.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 82])


def main() -> None:
    decisions = {r["id"]: r for r in read_csv(HERE / "decisions2.csv")}
    alerts = showable(read_csv(HERE / "alerts_fresh.csv"))
    for entry in alerts:
        entry.update(label=decisions[entry["id"]]["label"],
                     decision=decisions[entry["id"]]["decision"])
        shape = cv2.imread(str(CACHE / entry["snapshot"])).shape
        entry["long_side"] = max(shape[:2])
    mistakes(alerts)
    for group, kinds in GROUPS.items():
        mine = sorted((a for a in alerts if a["kind"] in kinds),
                      key=lambda a: (ORDER.index(a["label"]), a["id"]))
        tiles = [t for entry in mine for t in tile(entry)]
        if not tiles:
            continue
        columns = min(8, len(tiles))
        blank = np.zeros_like(tiles[0])
        tiles += [blank] * (-len(tiles) % columns)
        sheet = np.vstack([np.hstack(tiles[i:i + columns])
                           for i in range(0, len(tiles), columns)])
        folder = CACHE if group in LOCAL_ONLY else HERE
        cv2.imwrite(str(folder / f"contact-{group}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
        print(f"{folder / f'contact-{group}.jpg'}: {len(mine)} alerts")


if __name__ == "__main__":
    main()
