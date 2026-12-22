"""Score the cached runs against the laser reference.

python score.py tune    grid search on the development rooms, prints the best settings
python score.py         score all rooms with the frozen settings: results.csv and plans.png
"""

import csv
import itertools
import sys
from dataclasses import asdict
from functools import cache

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from clouds import register, transform, voxel  # noqa: E402
from metrics import MAIN, area, edges, match, summarise  # noqa: E402
from plan import Cloud, Params, load_cloud, polygon, rectangle  # noqa: E402
from reference import reference, scene  # noqa: E402
from rooms import HERE, ROOMS, RUNS, Room  # noqa: E402

VIEWS = 50  # chosen on the development rooms
SCALES = np.arange(0.6, 1.55, 0.05)
METHODS = {"plan": polygon, "rectangle": rectangle}


@cache
def aligned(visit: str, run: str, keep_confidence: float) -> tuple[Cloud, dict]:
    """The estimated cloud and the similarity that lays it onto the laser scan (scoring only)."""
    cloud = load_cloud(RUNS / f"{run}.npz", Params(keep_confidence=keep_confidence))
    pose = register(voxel(cloud.points[::3], 0.03), scene(visit)["points"], SCALES)
    return cloud, pose


def evaluate(room: Room, method: str, params: Params, run: str | None = None) -> dict:
    """Outline one room with one method and compare it with the reference."""
    cloud, pose = aligned(room.visit, run or f"{room.visit}_n{VIEWS}", params.keep_confidence)
    truth = reference(room.visit)
    local = METHODS[method](cloud, params)
    corners = transform(np.c_[local, np.zeros(len(local))], pose)[:, :2]
    pairs, main = match(truth["corners"], corners)
    lengths = np.array([np.linalg.norm(q - p) for p, q in edges(local)])
    result = summarise(
        truth["lengths"][[i for i, _ in pairs]],
        lengths[[j for _, j in pairs]],
        truth["area"],
        area(local),
        pose["scale"],
    )
    return result | {
        "pairs": pairs,
        "main": main,
        "corners": corners,
        "local_lengths": lengths,
        "scale_error": 1 / pose["scale"] - 1,
        "ceiling_error": cloud.ceiling / truth["ceiling"] - 1,
        "fit": pose["within_10cm"],
    }


def loss(results: list[dict]) -> float:
    """Tuning target on development rooms: shape error, missed walls and area, scale aside."""
    terms = []
    for r in results:
        found = len(r["pairs"]) / r["main"]
        shape = min(float(np.median(r["shape"])), 1.0) if len(r["shape"]) else 1.0
        terms.append(shape + (1 - found) + min(r["area_shape"], 1.0))
    return float(np.mean(terms))


def tune() -> None:
    """Grid search per method on the development rooms only."""
    dev = [r for r in ROOMS if r.split == "dev"]
    grids = {
        "plan": {
            "keep_confidence": [0.6, 0.8, 0.95],
            "wall_from": [0.5, 1.0, 1.5],
            "min_wall_area": [0.15, 0.3, 0.6],
            "line_gap": [0.15, 0.25],
            "inside": [0.3, 0.5, 0.7],
            "min_edge": [0.25, 0.35],
            "open_width": [0.0, 0.9, 1.3],
        },
        "rectangle": {"keep_confidence": [0.6, 0.8, 0.95], "trim": [0.1, 0.5, 1, 2, 4, 8]},
    }
    for method, grid in grids.items():
        trials = []
        for values in itertools.product(*grid.values()):
            params = Params(**dict(zip(grid, values, strict=True)))
            trials.append((loss([evaluate(r, method, params) for r in dev]), values))
        trials.sort(key=lambda t: t[0])
        print(method, "best loss", round(trials[0][0], 4), dict(zip(grid, trials[0][1])))  # noqa: B905
        print("  ties within 0.01:", sum(t[0] < trials[0][0] + 0.01 for t in trials))


def frozen(method: str) -> Params:
    """Settings chosen by tune, stored in plan.Params and BASELINE."""
    return Params() if method == "plan" else BASELINE


BASELINE = Params(keep_confidence=0.8, trim=4)


def percent(values: np.ndarray) -> str:
    """Median of relative errors as a percentage, or a dash."""
    return f"{100 * np.median(values):.1f}" if len(values) else "-"


def draw(results: dict) -> None:
    """One panel per room: laser walls, reference, plan and baseline in the predicted scale."""
    figure, axes = plt.subplots(2, 3, figsize=(15, 11))
    for axis, room in zip(axes.ravel(), ROOMS, strict=True):
        truth = reference(room.visit)
        data = scene(room.visit)
        points = data["points"]
        band = points[(points[:, 2] > data["ceiling"] - 0.6) & (points[:, 2] < data["ceiling"])]
        centre = truth["corners"].mean(0)
        axis.scatter(*band[::7, :2].T, s=0.15, c="0.7", rasterized=True)
        for method, style in (("rectangle", ("0.45", "--", 1.2)), ("plan", ("#1668c4", "-", 2))):
            r = results[room.visit][method]
            # Undo the fitted scale about the room centre: this is the size the model predicts.
            shape = (r["corners"] - centre) * (1 + r["scale_error"]) + centre
            closed = np.vstack([shape, shape[:1]])
            axis.plot(*closed.T, color=style[0], linestyle=style[1], linewidth=style[2])
            if method != "plan":
                continue
            for _, j in r["pairs"]:
                middle = (shape[j] + shape[(j + 1) % len(shape)]) / 2
                axis.text(*middle, f"{r['local_lengths'][j]:.2f}", color=style[0], fontsize=8)
        closed = np.vstack([truth["corners"], truth["corners"][:1]])
        axis.plot(*closed.T, color="#d62728", linewidth=1.2)
        inward = truth["corners"].mean(0)
        for (p, q), length in zip(edges(truth["corners"]), truth["lengths"], strict=True):
            if length >= MAIN:
                middle = (p + q) / 2
                where = middle + 0.12 * (inward - middle)
                axis.text(*where, f"{length:.2f}", color="#d62728", fontsize=8, ha="center")
        low, high = truth["corners"].min(0) - 1.0, truth["corners"].max(0) + 1.0
        axis.set_xlim(low[0], high[0])
        axis.set_ylim(low[1], high[1])
        axis.set_aspect("equal")
        r = results[room.visit]["plan"]
        split = "phát triển" if room.split == "dev" else "chấm"
        axis.set_title(
            f"{room.visit} · {room.kind} · {split}\n"
            f"thấy {len(r['pairs'])}/{r['main']} tường, sai {percent(r['raw'])}%, "
            f"tỉ lệ {100 * r['scale_error']:+.0f}%",
            fontsize=10,
        )
    figure.suptitle(
        "Đỏ: tường tham chiếu (laser FARO, xám) · Xanh: mặt bằng ước lượng · "
        "Đứt: hình chữ nhật bao (đường cơ sở) · Số tính bằng mét"
    )
    figure.text(
        0.01,
        0.005,
        "Nền và tường tham chiếu dựng từ ARKitScenes (Apple), dùng phi thương mại theo LICENSE "
        "của bộ dữ liệu.",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.015, 1, 0.97))
    figure.savefig(HERE / "plans.png", dpi=95)


def main() -> None:
    """Score every room with both methods and print the README table."""
    results, rows = {}, []
    for room in ROOMS:
        results[room.visit] = {}
        for method in METHODS:
            r = evaluate(room, method, frozen(method))
            results[room.visit][method] = r
            rows.append(
                {
                    "room": room.visit,
                    "split": room.split,
                    "method": method,
                    "walls_found": len(r["pairs"]),
                    "walls_main": r["main"],
                    "wall_error_raw_pct": percent(r["raw"]),
                    "wall_error_shape_pct": percent(r["shape"]),
                    "wall_error_one_length_pct": percent(r["known"]),
                    "area_error_raw_pct": f"{100 * r['area_raw']:.1f}",
                    "area_error_shape_pct": f"{100 * r['area_shape']:.1f}",
                    "area_error_one_length_pct": f"{100 * r['area_known']:.1f}",
                    "scale_error_pct": f"{100 * r['scale_error']:+.1f}",
                    "ceiling_error_pct": f"{100 * r['ceiling_error']:+.1f}",
                    "cloud_within_10cm_pct": f"{100 * r['fit']:.0f}",
                }
            )
    with (HERE / "results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(" | ".join(str(v) for v in row.values()))
    for method in METHODS:
        scored = [results[r.visit][method] for r in ROOMS if r.split == "score"]
        found, main_walls = (sum(len(r["pairs"]) for r in scored), sum(r["main"] for r in scored))
        print(f"\n{method}, scoring rooms: walls found {found}/{main_walls}")
        for key, area_key in (("raw", "area_raw"), ("shape", "area_shape"),
                              ("known", "area_known")):
            pooled = np.concatenate([r[key] for r in scored])
            good = sum(r[area_key] <= 0.15 for r in scored)
            print(
                f"  {key}: median wall error {percent(pooled)}% over {len(pooled)} walls "
                f"(worst {100 * pooled.max():.0f}%, over 10%: {(pooled > 0.1).sum()}), "
                f"area within 15% in {good}/{len(scored)} rooms"
            )
        every = np.concatenate([r["known_every_choice"] for r in scored])
        print(f"  one length, every choice of wall: median {percent(every)}%")
    print("\nsettings", asdict(frozen("plan")), "\nbaseline trim", BASELINE.trim)
    draw(results)


if __name__ == "__main__":
    tune() if sys.argv[1:] == ["tune"] else main()
