"""The footage of round 3: which files, from where, under which neutral clip names.

As in round 2, a clip name does not tell what the publisher says about the clip: the CAUCAFall and
UR Fall files are numbered in a shuffled order. ``ORIGINALS`` are the downloads; ``clips`` are what
the demos see: an original, or one part of it (the colour half of a UR Fall video, one scene of a
long video).
"""

from __future__ import annotations

import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))  # the pilot's own files, read but not changed

from fresh import GMDCSA  # noqa: E402
from fresh import gmdcsa as gmdcsa_names  # noqa: E402

UR_FALL = "https://fenix.ur.edu.pl/~mkepski/ds/"
MIXKIT = "https://assets.mixkit.co/videos/{0}/{0}-720.mp4"
NASA = "https://images-assets.nasa.gov/video/{0}/{0}~medium.mp4"
# GMDCSA24 clips that round 2 left out (its numbering, above 20): the first ten of each subject
GMDCSA_FROM, GMDCSA_TO = 21, 30
# Mixkit id -> name of its page; chosen from preview pictures, before any detector ran
MIXKIT_FALL = {
    1053: "woman-doing-yoga-on-a-deck", 1091: "woman-doing-yoga-on-a-deck-at-the-beach",
    2301: "a-couple-resting-lying-in-the-floor", 4548: "woman-lying-on-a-sofa",
    4591: "girl-doing-sit-ups-lying-on-the-floor", 4710: "sick-little-girl-lying-on-a-sofa",
    5048: "young-man-doing-push-ups-on-the-floor",
    5064: "young-woman-doing-stretching-on-the-floor",
    5351: "young-woman-doing-push-ups-on-the-grass-in-a-park", 6719: "skater-slips-off-his-board",
    11544: "woman-doing-push-ups-in-the-park", 13861: "young-woman-lying-on-the-floor-doing-yoga",
    14988: "girl-holding-her-leg-after-a-fall",
    15870: "young-guy-dives-into-bed-and-pulls-covers-up", 23814: "tired-man-falls-in-the-snow",
    24164: "exhausted-businessman-arriving-to-the-hotel-room",
    24308: "young-man-doing-push-ups", 24383: "strong-woman-doing-push-ups-ground-view",
    25579: "sad-and-desperate-man-lying-on-a-sofa",
    32625: "woman-doing-yoga-on-the-floor-of-her-house",
    40784: "athletic-man-doing-push-ups-on-a-running-track",
    40933: "dancer-moving-her-body-lying-on-the-floor",
    41518: "redhead-woman-laying-on-the-bed",
    41737: "young-woman-lying-on-the-floor-surrounded-by-candles",
    42239: "happily-couple-jumping-on-a-bed", 43346: "happy-little-girl-lying-on-the-floor",
    43736: "people-practicing-yoga-together", 47090: "happy-couple-falling-on-a-hotel-bed",
    48552: "women-doing-leg-exercise", 50761: "a-young-black-man-does-push-ups-on-the-balcony",
}
MIXKIT_PPE = {
    602: "man-in-hard-hat-flying-a-drone", 605: "man-in-hard-hat-flying-drone-on-side-of-the",
    4705: "young-worker-doing-inventory", 21082: "welding-by-hand-in-a-workshop",
    22992: "couple-of-scientists-on-a-factory", 23083: "workers-of-solar-energy-plant-outdoors",
    23158: "engineer-team-working-in-a-server-room",
    23210: "technician-working-with-cables-in-the-data-center",
    23228: "young-construction-worker-posing-with-helmet",
    23237: "business-people-walking-in-the-warehouse", 23285: "architects-discussing-building-plan",
    23303: "businessman-talking-to-lifting-vehicle-operator",
    23389: "team-of-engineers-working-with-solar-panels", 23393: "engineer-installing-solar-panels",
    23394: "worker-with-a-security-helmet-smiling-and-modeling",
    23397: "worker-posing-in-a-solar-panel-field",
    23407: "engineers-talking-in-front-of-the-electrical-towers",
    23491: "workers-installing-a-solar-panel-outdoors",
    23514: "men-checking-project-at-the-construction-site",
    23529: "a-young-construction-worker-posing-for-the-camera",
    23550: "business-people-walking-through-the-warehouse",
    23694: "installing-a-solar-panel-in-the-field",
    23698: "engineer-with-a-tablet-in-the-solar-panels-field",
    23777: "business-people-using-vr-headsets-in-the-warehouse",
    23779: "woman-engineer-is-smiling-and-holding-a-tablet",
    23785: "workers-walking-among-solar-panels",
    23789: "loading-vehicle-operator-smiling-to-the-camera",
    23879: "solar-power-engineers-posing-to-camera",
    23990: "mechanic-inspecting-an-airplane-engine",
    24027: "worker-walking-in-the-hallway-of-energy-station",
    24049: "quality-control-check-at-construction-site",
    24078: "young-construction-worker-talking-on-the-phone",
    24129: "woman-using-a-tablet-in-a-wind-turbine-field", 24193: "mechanic-checking-a-car-motor",
    27696: "workers-welding-in-a-yard", 33006: "inspector-checking-production-in-the-industry",
    33450: "young-construction-worker-eating-a-sandwich",
    34184: "men-cleaning-a-street-with-a-dirt-road-signs",
    36434: "blacksmith-woman-putting-on-a-welding-mask",
    36644: "men-with-helmet-and-vests-working",
    44861: "expert-carpenter-prepares-to-work-on-a-project-in-his",
    45848: "view-of-a-forklift-driver-operating-in-a-warehouse",
    46754: "civil-engineers-reading-construction-plans",
    46907: "communications-engineer-controlling-television-antennas",
    47292: "welder-welding-metal-parts", 47294: "worker-using-a-metal-welder",
    49280: "senior-engineer-communicating-via-walkie-talkie",
}
# short name -> asset id at images.nasa.gov (Kennedy Space Center) and the scenes with people near
# the camera, as (start, length) in seconds; chosen from still pictures, before any detector ran
NASA_VIDEOS: dict[str, tuple[str, tuple[tuple[float, float], ...]]] = {
    "crew": ("KSC-20260903-MH-RCR01-0001-Artemis_III_Crew_Visit_to_KSC_LC_39A-M26960",
             ((18, 18), (36, 20), (56, 18), (74, 18), (92, 11), (108, 13), (125, 18), (143, 14))),
    "icps": ("KSC-20250430-MH-GEB01-0002-Artemis_II_ICPS_2nd_Stage_Lift_to_Core_Stage-M13211",
             ((155, 30), (185, 30))),
    "engine": ("KSC-20260825-MH-CSH01-0001-Artemis_III_Booster_Engine_3_Prepping_For_"
               "Installation-M21897.MP4", ((174, 20), (194, 20), (240, 26))),
    "stage": ("KSC-20210705-MH-JBS01_0001-ICPS_Stacking_Coverage-3278504", ((59, 8), (242, 25))),
    "tour": ("KSC-20190710-MH-FMX01_0001-Director_White_House_OSTP_Tour-3225844",
             ((29, 14), (52, 16), (107, 20))),
    "survey": ("KSC-20210122-MH-GEB01-0001-Crawlerway_Conditioning-3266297",
               ((143, 7), (203, 8))),
    "ring": ("KSC-20250403-MH-CSH01-0002-Artemis_II_LVSA_Stacking-M12962", ((250, 9),)),
}


@dataclass(frozen=True)
class Original:
    """One download: its path below cache/, its URL, the page with its licence."""

    file: str
    url: str
    licence: str
    page: str
    sha256: str | None = None  # published by the source, where it is


@dataclass(frozen=True)
class Clip:
    """What a demo sees: ``original`` whole, its right half, or ``seconds`` = (start, length)."""

    file: str
    original: str
    right_half: bool = False
    seconds: tuple[float, float] | None = None


def cauca() -> dict[str, Original]:
    """CAUCAFall videos (list from the Mendeley Data API, kept in caucafall.json), shuffled."""
    rows = sorted(json.loads((HERE / "caucafall.json").read_text(encoding="utf-8")),
                  key=lambda r: (r["subject"], r["activity"]))
    random.Random(3).shuffle(rows)
    return {f"ca{n:03d}": Original(f"cauca/ca{n:03d}.avi", row["url"], "CC BY 4.0",
                                   "https://data.mendeley.com/datasets/7w7fccy7ky/5",
                                   row["sha256"])
            for n, row in enumerate(rows, 1)}


def ur_fall() -> dict[str, Original]:
    """UR Fall Detection Dataset, the camera parallel to the floor, shuffled."""
    names = [f"fall-{n:02d}" for n in range(1, 31)] + [f"adl-{n:02d}" for n in range(1, 41)]
    random.Random(4).shuffle(names)
    return {f"ur{n:02d}": Original(f"ur_original/ur{n:02d}.mp4", f"{UR_FALL}data/{name}-cam0.mp4",
                                   "CC BY-NC-SA 4.0, non-commercial academic use",
                                   f"{UR_FALL}uf.html")
            for n, name in enumerate(names, 1)}


def mixkit(table: dict[int, str]) -> dict[str, Original]:
    return {f"mix{n}": Original(f"mixkit/{n}.mp4", MIXKIT.format(n), "see mixkit_licences.csv",
                                f"https://mixkit.co/free-stock-video/{name}-{n}/")
            for n, name in table.items()}


def nasa() -> dict[str, Original]:
    return {f"nasa-{short}": Original(
        f"nasa/{short}.mp4", NASA.format(quote(name)), "NASA media, not subject to copyright in "
        "the US", f"https://images.nasa.gov/details/{quote(name)}")
        for short, (name, _) in NASA_VIDEOS.items()}


def gmdcsa() -> dict[str, Original]:
    """GMDCSA24 clips not used in round 2, under the neutral names they have there."""
    return {name: Original(f"gmdcsa/{name}.mp4", GMDCSA + quote(path), "MIT",
                           "https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-"
                           "Detection-in-Videos")
            for name, path in gmdcsa_names().items()
            if GMDCSA_FROM <= int(name.split("x")[1]) <= GMDCSA_TO}


def originals() -> dict[str, Original]:
    """Every download."""
    return {**cauca(), **ur_fall(), **gmdcsa(), **mixkit(MIXKIT_FALL | MIXKIT_PPE), **nasa()}


def clips(demo: str) -> dict[str, Clip]:
    """Clip name -> what one demo is run on."""
    if demo == "fall-detection":
        whole = {**cauca(), **gmdcsa(), **mixkit(MIXKIT_FALL)}
        halves = {name: Clip(f"parts/{name}.mp4", name, right_half=True) for name in ur_fall()}
        return {name: Clip(o.file, name) for name, o in whole.items()} | halves
    if demo == "ppe-compliance":
        scenes = {f"nasa{short}{n}": Clip(f"parts/nasa{short}{n}.mp4", f"nasa-{short}",
                                          seconds=seconds)
                  for short, (_, parts) in NASA_VIDEOS.items()
                  for n, seconds in enumerate(parts, 1)}
        return {name: Clip(o.file, name) for name, o in mixkit(MIXKIT_PPE).items()} | scenes
    return {}
