"""Diagnostic second scoring with a corrected alignment. The method and its settings are untouched.

The frozen scoring (score.py) lays each estimated cloud onto the laser scan with a free scale
between 0.6 and 1.5. Its search counts how much of the *estimate* is covered, so shrinking the
estimate always helps, and three of four scoring rooms ended up at the smallest scales, in the
wrong place. Here the scale search is limited to 15 % around the ratio of ceiling heights. Written
after seeing the frozen result, so it explains that result and does not replace it.

python rescore.py [VISIT ...]    prints one line per room and method, writes cache/rescore_VISIT.npz
"""

import sys

import numpy as np
from clouds import register, transform, voxel
from metrics import area, edges, match, summarise
from plan import load_cloud, polygon, rectangle
from reference import reference, scene
from rooms import HERE, ROOMS, RUNS
from score import BASELINE, VIEWS, frozen, percent


def rescore(visit: str) -> None:
    """Score one room with both methods after a scale-limited alignment."""
    truth = reference(visit)
    saved = {"reference": truth["corners"]}
    for name, outline, params in (
        ("plan", polygon, frozen("plan")),
        ("rectangle", rectangle, BASELINE),
    ):
        cloud = load_cloud(RUNS / f"{visit}_n{VIEWS}.npz", params)
        ratio = truth["ceiling"] / cloud.ceiling
        scales = ratio * np.array([0.85, 0.92, 1, 1.08, 1.15])
        source = voxel(cloud.points[::3], 0.03)
        pose = register(source, scene(visit)["points"], scales)
        local = outline(cloud, params)
        corners = transform(np.c_[local, np.zeros(len(local))], pose)[:, :2]
        pairs, main = match(truth["corners"], corners)
        lengths = np.array([np.linalg.norm(q - p) for p, q in edges(local)])
        found = truth["lengths"][[i for i, _ in pairs]]
        size = lengths[[j for _, j in pairs]]
        r = summarise(found, size, truth["area"], area(local), pose["scale"])
        saved |= {name: corners, f"{name}_raw": r["raw"], f"{name}_known": r["known"]}
        print(
            f"{visit} {name}: walls {len(pairs)}/{main}, raw {percent(r['raw'])}%, "
            f"one length {percent(r['known'])}%, area {100 * r['area_raw']:.0f}% "
            f"(one length {100 * r['area_known']:.0f}%), "
            f"scale {100 * (1 / pose['scale'] - 1):+.0f}%, "
            f"ceiling ratio {100 * (1 / ratio - 1):+.0f}%, "
            f"within 10 cm {100 * pose['within_10cm']:.0f}%",
            flush=True,
        )
    np.savez(HERE / "cache" / f"rescore_{visit}.npz", **saved)


if __name__ == "__main__":
    for visit in sys.argv[1:] or [room.visit for room in ROOMS]:
        rescore(visit)
