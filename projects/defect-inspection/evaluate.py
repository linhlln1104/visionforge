"""Check the inspector on VisA still images it never saw: 100 good trays and all 100 defective.

    python projects/defect-inspection/evaluate.py --visa path/to/VisA
    python projects/defect-inspection/evaluate.py --visa path/to/VisA --backbone wide_resnet50_2

The model is taught exactly like the default run (the 50 bundled good images; the threshold
from 5 folds, each image scored by a bank taught without it). Each still is scaled to the
size a tray has in the video and trimmed like a crop. Reports the AUROC, what the threshold
catches per defect type, the good trays it would reject, and whether the heat peak lies on
the defect (VisA's masks, grown by 17 px).
Writes ``outputs/defect-inspection/eval/<backbone>.json`` (with every score).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from inspector import Inspector, TeachSettings, list_images, read_images
from logic import auroc, trimmed
from make_sample import load_part, split

from core.paths import ASSETS_DIR, REPO_ROOT

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--visa", type=Path, required=True)
    parser.add_argument("--backbone", default="resnet18")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--coreset", type=float, default=0.01)
    parser.add_argument("--teach-dir", type=Path, default=ASSETS_DIR / "defect-inspection/good")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/defect-inspection/eval")
    args = parser.parse_args()
    visa = args.visa.resolve()
    sets = split(visa)
    settings = TeachSettings(backbone=args.backbone, coreset_ratio=args.coreset)
    inspector = Inspector.teach(read_images(list_images(args.teach_dir)), settings,
                                device=args.device,
                                cache_dir=REPO_ROOT / "outputs/defect-inspection/memory_banks")
    trim = inspector.trim

    def prepared(name: str) -> np.ndarray:
        return trimmed(load_part(visa, name), trim)

    started = time.perf_counter()
    good = [inspector.score(prepared(n)).score for n in sets["test_good"]]
    bad_results = [inspector.score(prepared(n)) for n in sets["defects"]]
    seconds = time.perf_counter() - started
    bad = [r.score for r in bad_results]
    threshold = inspector.threshold

    per_type: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    peaks_on_defect = 0
    for name, result in zip(sets["defects"], bad_results, strict=True):
        label = sets["labels"][name]
        key = label if "," not in label else "several types"
        per_type[key][0] += result.score > threshold
        per_type[key][1] += 1
        mask = cv2.imread(str(visa / name.replace("Images", "Masks").replace(".JPG", ".png")),
                          cv2.IMREAD_GRAYSCALE)
        part_h, part_w = load_part(visa, name).shape[:2]
        mask = trimmed(cv2.resize(mask, (part_w, part_h), interpolation=cv2.INTER_NEAREST),
                       trim)
        grown = cv2.dilate((mask > 0).astype(np.uint8), np.ones((17, 17), np.uint8))
        x, y = result.peak
        peaks_on_defect += bool(grown[y, x])

    good_arr, bad_arr = np.asarray(good), np.asarray(bad)
    report = {
        "backbone": args.backbone, "device": inspector.device,
        "threshold": round(threshold, 4), "teach": inspector.info,
        "test_good": len(good), "test_defective": len(bad),
        "auroc": round(auroc(good, bad), 4),
        "caught": int((bad_arr > threshold).sum()),
        "good_rejected": int((good_arr > threshold).sum()),
        "caught_at_1pct_false_rejects": int((bad_arr > np.quantile(good_arr, 0.99)).sum()),
        "caught_at_5pct_false_rejects": int((bad_arr > np.quantile(good_arr, 0.95)).sum()),
        "peak_on_defect": peaks_on_defect,
        "per_type": {k: {"caught": v[0], "of": v[1]} for k, v in sorted(per_type.items())},
        "seconds_per_image": round(seconds / (len(good) + len(bad)), 4),
        "scores_good": dict(zip(sets["test_good"], np.round(good_arr, 4).tolist(), strict=True)),
        "scores_defective": dict(zip(sets["defects"], np.round(bad_arr, 4).tolist(),
                                     strict=True)),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.backbone}.json"
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=1)
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("scores_good", "scores_defective", "teach")}, indent=1))
    print(f"written {path}")


if __name__ == "__main__":
    main()
