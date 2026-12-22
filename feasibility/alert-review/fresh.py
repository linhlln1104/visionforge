"""The fresh test footage of round 2: which clips, from where, under which neutral names.

The clip names do not tell what the publisher says about a clip ("Fall", "ADL"), so the labels
can be made without knowing it. ``sources.csv`` holds the link back to the original file.
"""

from __future__ import annotations

import random
from urllib.parse import quote

GMDCSA = ("https://raw.githubusercontent.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-"
          "Detection-in-Videos/5abac7693229900cf80f722e878fbb119211fc1c/")
# clips per subject: (activities of daily living, falls)
GMDCSA_CLIPS = {1: (16, 16), 2: (23, 25), 3: (22, 21), 4: (20, 17)}
ABODA = "https://raw.githubusercontent.com/kevinlin311tw/ABODA/08284de80c5a8c5120e95902b5b44f548a691321/"
MATCHING = "https://zenodo.org/api/records/839674/files/"
MATCHING_CLIPS = ("left_DataSetA_1", "left_DataSetA_2", "left_DataSetB_1", "left_DataSetB_2",
                  "left_DataSetB_3", "left_DataSetB_4")  # the right camera shows the same people
MIXKIT = "https://assets.mixkit.co/videos/{0}/{0}-720.mp4"
WORK_SITES = (
    600, 1436, 1437, 1440, 1442, 1443, 1457, 1458, 1459, 1462, 4125, 4648, 14729, 20874, 21230,
    22032, 23010, 23037, 23107, 23124, 23170, 23211, 23224, 23238, 23243, 23274, 23275, 23378,
    23406, 23493, 23693, 23695, 23696, 23699, 23852, 23991, 24127, 26463, 31449, 31473, 32296,
    36318, 46753, 47218, 47298, 47755, 49023, 49024)
MOTORBIKES = (7, 46, 495, 4263, 12975, 15807, 33351, 37009, 39912, 39920, 39928, 39929, 39930,
              39931, 39934, 45487, 45860)


def gmdcsa() -> dict[str, str]:
    """Clip name -> path in the dataset, numbered in a shuffled order within each subject."""
    clips = {}
    for subject, (daily, falls) in GMDCSA_CLIPS.items():
        paths = [f"Subject {subject}/{kind}/{n:02d}.mp4"
                 for kind, count in (("ADL", daily), ("Fall", falls)) for n in range(1, count + 1)]
        random.Random(subject).shuffle(paths)
        clips.update({f"gm{subject}x{n:02d}": path for n, path in enumerate(paths, 1)})
    return clips


def clips(demo: str) -> dict[str, tuple[str, str]]:
    """Clip name -> (file below cache/, URL) of one demo's fresh footage."""
    if demo == "fall-detection":
        return {name: (f"fresh/gmdcsa/{name}.mp4", GMDCSA + quote(path))
                for name, path in gmdcsa().items()}
    if demo == "abandoned-object":
        return {f"aboda{n:02d}": (f"fresh/aboda/aboda{n:02d}.avi", f"{ABODA}video{n}.avi")
                for n in range(1, 12)}
    if demo == "ppe-compliance":
        sites = {f"mix{n}": (f"fresh/mixkit/{n}.mp4", MIXKIT.format(n)) for n in WORK_SITES}
        return sites | {f"zen{n}": (f"fresh/zenodo839674/{name}.mp4",
                                    f"{MATCHING}{name}.mp4/content")
                        for n, name in enumerate(MATCHING_CLIPS, 1)}
    if demo == "helmet-check":
        return {f"mix{n}": (f"fresh/mixkit/{n}.mp4", MIXKIT.format(n)) for n in MOTORBIKES}
    return {}
