"""Rebuild the bundled time lapse from two Stanford Raw files in a local directory."""

import argparse
import csv
import hashlib
import tarfile
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from core.paths import ASSETS_DIR
from core.video import VideoWriter

ASSETS = ASSETS_DIR / "solar-event-review"
START = datetime(2017, 12, 25, 11, 37)
STAMPS = [START + timedelta(minutes=i) for i in range(94)]
# Seconds read from the 94 original JPEG clock overlays in camera-clocks.png.
# Only valid for these specific files. Frame 66 reads :01 between two :02 readings.
CAMERA_SECONDS = [1] * 65 + [2, 1] + [2] * 17 + [0] * 10


def build(folder: Path):
    with (folder / "2017_pv_raw.csv").open(newline="") as file:
        power = {
            row["Date"]: row["Huang_E4102_kW"]
            for row in csv.DictReader(file)
            if row["Date"].startswith("2017-12-25")
        }
    target = ASSETS / "sample.mp4"
    with (
        tarfile.open(folder / "2017_12_images_raw.tar") as source,
        VideoWriter(target, fps=4, crf=19) as writer,
    ):
        for stamp in STAMPS:
            photo = source.extractfile(stamp.strftime("12/25/%Y%m%d%H%M%S.jpg"))
            img = cv2.imdecode(np.frombuffer(photo.read(), np.uint8), cv2.IMREAD_COLOR)
            writer.write(cv2.resize(img, (768, 768), interpolation=cv2.INTER_AREA))
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    with (ASSETS / "meter.csv").open("w", newline="", encoding="utf-8") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(["frame", "timestamp", "kw", "video_sha256", "camera_timestamp"])
        for i, (stamp, seconds) in enumerate(zip(STAMPS, CAMERA_SECONDS, strict=True)):
            camera = stamp.replace(second=seconds)
            out.writerow(
                [i, stamp.isoformat(), power[stamp.isoformat()], digest, camera.isoformat()]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    build(parser.parse_args().folder)
