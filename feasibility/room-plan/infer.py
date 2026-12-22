"""Run MapAnything (Apache weights) on N evenly spaced frames of a room and cache the outputs.

Usage: python infer.py <views> <visit> [<visit> ...] [--device cpu]
Only RGB frames go in: no intrinsics, poses or depth.
"""

import argparse
import json
import os
import time

import numpy as np
from rooms import CACHE, DATA, HERE, MODEL_REVISION, RUNS

os.environ.setdefault("TORCH_HOME", str(CACHE / "torchhome"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402
from mapanything.models import MapAnything  # noqa: E402
from mapanything.utils.image import load_images  # noqa: E402

STEP = 2  # keep every second pixel of the 518-px output


def frames_of(visit: str, views: int) -> list[str]:
    """Evenly spaced frames of a room; fewer if the video has fewer."""
    frames = sorted((DATA / visit / "frames").glob("*.jpg"))
    picks = np.unique(np.linspace(0, len(frames) - 1, min(views, len(frames))).round().astype(int))
    return [str(frames[i]) for i in picks]


def run(model: MapAnything, visit: str, views: int, device: str) -> dict:
    """One forward pass; save points, masks, colours and poses at reduced resolution."""
    torch.manual_seed(0)
    images = load_images(frames_of(visit, views))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.inference_mode():
        outputs = model.infer(
            images,
            memory_efficient_inference=True,
            minibatch_size=1,
            use_amp=device == "cuda",
            apply_mask=True,
            mask_edges=True,
        )
    seconds = time.perf_counter() - start

    def stack(name: str, kind: type) -> np.ndarray:
        arrays = [o[name][0].float().cpu().numpy()[::STEP, ::STEP] for o in outputs]
        return np.stack(arrays).astype(kind)

    np.savez_compressed(
        RUNS / f"{visit}_n{views}.npz",
        points=stack("pts3d", np.float16),
        mask=stack("mask", bool)[..., 0],
        confidence=stack("conf", np.float16),
        rgb=(stack("img_no_norm", np.float32) * 255).astype(np.uint8),
        poses=np.stack([o["camera_poses"][0].float().cpu().numpy() for o in outputs]),
        intrinsics=np.stack([o["intrinsics"][0].float().cpu().numpy() for o in outputs]),
    )
    stats = {
        "views": len(images),
        "seconds": round(seconds, 1),
        "input_hw": list(images[0]["img"].shape[-2:]),
    }
    if device == "cuda":
        stats["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        stats["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    return stats


def main() -> None:
    """Load the model once, run each requested room and append timings to timings.json."""
    parser = argparse.ArgumentParser()
    parser.add_argument("views", type=int)
    parser.add_argument("visits", nargs="+")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    model = MapAnything.from_pretrained(str(CACHE / "model"), revision=MODEL_REVISION)
    model = model.to(args.device).eval()
    load = round(time.perf_counter() - start, 1)
    path = HERE / "timings.json"
    for visit in args.visits:
        stats = run(model, visit, args.views, args.device) | {"load_seconds": load}
        key = f"{visit}_n{args.views}_{args.device}"
        timings = json.loads(path.read_text()) if path.exists() else {}
        timings[key] = stats
        path.write_text(json.dumps(timings, indent=1) + "\n", newline="\n")
        print(key, stats, flush=True)


if __name__ == "__main__":
    main()
