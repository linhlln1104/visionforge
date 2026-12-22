"""Build a matched photo reel and two sparse reconstructions from numbered photographs."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
from foreground import make_masks
from logic import selections

from core.video import VideoWriter

HIDE = [{2, 5, 11, 27, 37, 50, 54, 59, 61, 64}, {4, 5, 6, 19, 20, 21, 31}]
CROP = 0.25

RING = {
    1,
    4,
    5,
    13,
    14,
    15,
    22,
    23,
    27,
    31,
    32,
    33,
    34,
    36,
    41,
    44,
    45,
    48,
    50,
    51,
    54,
    57,
    59,
    60,
    61,
    62,
    63,
}


def number(path):
    return int(Path(path).name.split(".")[0])


def points(m):
    # Require at least two views, with at least half the observations near the image centre.
    eligible = {}
    for k, p in m.points3D.items():
        seen = []
        for obs in p.track.elements:
            im = m.images[obs.image_id]
            x, y = im.points2D[obs.point2D_idx].xy
            u = x / im.camera.width
            v = y / im.camera.height
            seen.append(
                (
                    number(im.name),
                    round(220 * u),
                    round(124 * v),
                    max(abs(u - 0.5), abs(v - 0.5)) <= CROP,
                )
            )
        if sum(e[3] for e in seen) >= max(2, len(seen) * 0.5):
            eligible[k] = [list(e[:3]) for e in sorted(seen)]
    return eligible


def export_model(model, ids):
    if model is None:
        return dict(cameras=[], tracks=0, mean_error_px=None, points=[])
    cameras = []
    for im in model.images.values():
        if im.has_pose:
            i = number(im.name)
            if i not in ids:
                raise RuntimeError("An excluded camera entered the reconstruction")
            cameras.append(
                [
                    i,
                    *im.projection_center().tolist(),
                    *im.cam_from_world().rotation.matrix()[2].tolist(),
                ]
            )
    cloud = []
    for key, views in points(model).items():
        p = model.points3D[key]
        cloud.append([*p.xyz.round(7).tolist(), *p.color.tolist(), views])
    return dict(
        cameras=sorted(cameras),
        tracks=model.num_points3D(),
        mean_error_px=round(model.compute_mean_reprojection_error(), 4),
        points=cloud,
    )


def rebuild(pc, files, work, groups, wood, masks=None):
    db = work / "matrix.db"
    images = files[0].parent
    fo = pc.FeatureExtractionOptions()
    fo.num_threads = 4
    fo.max_image_size = 1000 if wood else 1200
    fo.sift.max_num_features = 2500 if wood else 3600
    reader = pc.ImageReaderOptions()
    if masks is not None:
        reader.mask_path = masks.resolve()
    pc.extract_features(
        db,
        images,
        image_names=sorted(p.name for p in files),
        camera_mode=pc.CameraMode.SINGLE,
        reader_options=reader,
        extraction_options=fo,
        device=pc.Device.cpu,
    )
    mo = pc.FeatureMatchingOptions()
    mo.num_threads = 4
    pc.match_exhaustive(db, matching_options=mo, device=pc.Device.cpu)
    for index, ids in enumerate(groups):
        folder = work / str(index)
        folder.mkdir()
        op = pc.IncrementalPipelineOptions()
        op.random_seed = 23
        op.num_threads = 4
        op.min_model_size = 5
        if index == 0:
            op.image_names = sorted(p.name for p in files if number(p) in ids)
        models = pc.incremental_mapping(db, images, folder, options=op)
        yield max(models.values(), key=lambda m: m.num_reg_images(), default=None)


def photographs(images):
    files = sorted(
        (p for p in images.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")), key=number
    )
    if not files or [number(p) for p in files] != list(range(1, len(files) + 1)):
        raise ValueError("Use consecutive photo IDs beginning at 1, e.g. 1.jpg, 2.jpg")
    return files


def package(files, out, ring, added, models, source, foreground=None):
    groups = selections(len(files), ring, added)
    cases = [export_model(model, ids) for model, ids in zip(models, groups, strict=True)]
    out.mkdir(parents=True, exist_ok=True)
    video = out / "sample.mp4"
    with VideoWriter(video, 5, crf=18) as writer:
        for path in files:
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(f"Cannot open {path.name}")
            h, w = frame.shape[:2]
            if path == files[0]:
                shape = h, w
            if shape != (h, w):
                raise ValueError("Use photographs with matching dimensions")
            writer.write(
                cv2.resize(frame, (800, 2 * round(400 * h / w)), interpolation=cv2.INTER_AREA)
            )
    with video.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    scan = dict(
        sha256=digest,
        source=source,
        count=len(files),
        ring=sorted(ring),
        added=sorted(added),
        cases=cases,
        foreground=foreground,
    )
    (out / "scan.json").write_text(
        json.dumps(scan, allow_nan=False, separators=(",", ":")), encoding="utf8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--foreground",
        choices=("sam", "none"),
        default="sam",
        help="Filter SIFT centres using SAM 2.1 or reproduce the unmasked build",
    )
    parser.add_argument("--device", default="auto", help="SAM device. COLMAP stays on CPU")
    parser.add_argument("--save-masks", action="store_true", help="Keep the full-size input masks")
    parser.add_argument("--preset", choices=["buddha", "wood", "custom"], default="custom")
    parser.add_argument("--ring", nargs="+", type=int, help="Horizontal orbit, including photo 1")
    parser.add_argument("--added", nargs="+", type=int, help="Photos excluded from the first solve")
    args = parser.parse_args()
    import pycolmap as pc

    files = photographs(args.images)
    wood = args.preset == "wood"
    if args.preset == "custom":
        if not (args.ring and args.added):
            parser.error("Provide --ring and --added for your photos")
        ring, added = args.ring, args.added
    else:
        if args.ring or args.added or len(files) != (36 if wood else 67):
            parser.error("Use --preset custom to change the photo set")
        ring, added = (set(range(1, 17)) if wood else RING), HIDE[wood]
    groups = selections(len(files), ring, added)
    start = time.monotonic()
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        masks = foreground = None
        if args.foreground == "sam":
            masks = (args.output if args.save_masks else work) / "masks"
            foreground = make_masks(files, masks, args.device)
            print(
                f"Prepared masks on {foreground['device']} in {time.monotonic() - start:.1f}s",
                flush=True,
            )
        package(
            files,
            args.output,
            ring,
            added,
            rebuild(pc, files, work, groups, wood, masks),
            args.preset,
            foreground,
        )
    print(f"Prepared {len(files)} photos in {time.monotonic() - start:.1f}s including CPU SfM")


if __name__ == "__main__":
    main()
