"""Separate synthetic occlusion. No masking in probe.py's primary evaluation."""

import json
import sys
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from probe import corners, pose, preview

archive = Path(sys.argv[1])
output = Path(sys.argv[2])
output.mkdir(exist_ok=True, parents=True)
dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_50)
params = cv2.aruco.DetectorParameters()
params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
detector = cv2.aruco.ArucoDetector(dictionary, params)
previous = None
sequence = []
with ZipFile(archive) as z:
    for i in range(111, 130):
        key = f"01/{i:04d}"
        image = cv2.imdecode(np.frombuffer(z.read(key + ".jpg"), np.uint8), 1)
        height, width = image.shape[:2]
        camera = np.float64([[width, 0, width / 2], [0, width, height / 2], [0, 0, 1]])
        if 116 <= i <= 120:
            targets = json.loads(z.read(key + ".json"))["markers"]
            patch = next(
                m["corners"] for m in targets if m["dict"] == "DICT_5X5_50" and m["id"] == 37
            )
            x, y, w, h = cv2.boundingRect(np.float32(patch))
            cv2.rectangle(image, (x - 5, y - 5), (x + w + 5, y + h + 5), (80, 80, 80), -1)
        pts = corners(detector, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        _, view = pose(pts, camera, previous)
        previous = view[0] if view is not None else None
        sequence.append(int(view is not None))
        if i in [115, 116, 121]:
            display = preview(image, pts, view, camera, "01", i, 1.5)
            cv2.putText(
                display,
                "SIMULATED OCCLUSION TEST",
                (20, 480),
                0,
                0.51,
                (71, 185, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imwrite(str(output / f"mask-{i}.jpg"), display)
print("Anchor shown, frames 111-129", sequence)
