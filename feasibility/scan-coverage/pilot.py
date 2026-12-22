"""Offline feasibility probe. Read the README before reusing a sparse solution."""

import argparse
import base64
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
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


def geom(c, f, ring):
    # Least-squares centre of the viewing rays.
    A = np.eye(3) - f[:, :, None] * f[:, None, :]
    centre = np.linalg.solve(A.sum(0), (A @ c[:, :, None]).sum(0)).ravel()
    _, s, v = np.linalg.svd(c[ring] - c[ring].mean(axis=0), full_matrices=False)
    z = v[-1]
    if z @ (c.mean(0) - centre) < 0:
        z = -z
    x = c[0] - centre
    x -= (x @ z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    t = (c - centre) @ np.array([x, y, z]).T
    az = np.rad2deg(np.arctan2(t[:, 1], t[:, 0])) % 360
    el = np.rad2deg(np.arctan2(t[:, 2], np.linalg.norm(t[:, :2], axis=1)))
    return az, el, centre, np.array([x, y, z]).T


def readref(d):
    ps = [
        cv2.decomposeProjectionMatrix(np.loadtxt(path))
        for path in sorted((d / "buddha").glob("*_P.txt"))
    ]
    c = np.array([p[2][:3, 0] / p[2][3, 0] for p in ps])
    f = np.array([p[1][2] for p in ps])
    return geom(c, f, [i in RING for i in range(1, 68)])


def readcam(m, ids):
    ims = sorted(
        [im for im in m.images.values() if im.has_pose], key=lambda i: int(i.name.split(".")[0])
    )
    c = np.array([i.projection_center() for i in ims])
    f = np.array([i.cam_from_world().rotation.matrix()[2] for i in ims])
    return ims, geom(c, f, [int(i.name.split(".")[0]) in ids for i in ims])


def gap(az):
    return np.diff(np.r_[np.sort(az), np.min(az) + 360]).max()


def number(path):
    return int(Path(path).name.split(".")[0])


def solve(pc, d, wood):
    full, part, views, ext, size, features = (
        ("wood-full", "wood-part", "WoodenBox/Original", "*.jpg", 1000, 2500)
        if wood
        else ("warmup", "buddha-part", "buddha", "*.png", 1200, 3600)
    )
    files = sorted((d / views).glob(ext))
    if len(files) != (36 if wood else 67):
        raise ValueError(f"Check image count for {d / views}")
    db = d / full / "matrix.db"
    (d / full).mkdir(exist_ok=True)
    if not db.exists():
        fo = pc.FeatureExtractionOptions()
        fo.num_threads = 4
        fo.max_image_size = size
        fo.sift.max_num_features = features
        pc.extract_features(
            db,
            d / views,
            image_names=[p.name for p in files],
            camera_mode=pc.CameraMode.SINGLE,
            extraction_options=fo,
            device=pc.Device.cpu,
        )
        mo = pc.FeatureMatchingOptions()
        mo.num_threads = 4
        pc.match_exhaustive(db, matching_options=mo, device=pc.Device.cpu)
    for key in (part, full):
        folder = d / key
        folder.mkdir(exist_ok=True)
        subset = [p.name for p in files if key == full or number(p) not in HIDE[wood]]
        paths = sorted(folder.glob("*/images.bin"))
        if paths:
            models = [pc.Reconstruction(p.parent) for p in paths]
        else:
            op = pc.IncrementalPipelineOptions()
            op.random_seed = 23
            op.min_model_size = 5
            op.num_threads = 4
            if key == part:
                op.image_names = subset
            models = list(pc.incremental_mapping(db, d / views, folder, options=op).values())
        if not models:
            raise RuntimeError(f"No reconstruction for {key}")
        m = max(models, key=lambda m: m.num_reg_images())
        assert all(i.name in subset for i in m.images.values() if i.has_pose)
        yield "buddha-full" if key == "warmup" else key, len(subset), m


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


def check_wood(m, d, chosen, key, out):
    views = []
    info = {}
    for im in sorted(m.images.values(), key=lambda x: number(x.name)):
        if not im.has_pose:
            continue
        n = number(im.name)
        gt = cv2.imread(str(d / f"WoodenBox/GroundTruth/{n}.png"), 0)
        h, w = gt.shape
        assert (w, h) == (im.camera.width, im.camera.height)
        test = []
        for ob in im.points2D:
            if not ob.has_point3D():
                continue
            u, v = im.project_point(m.points3D[ob.point3D_id].xyz)
            x, y = int(u), int(v)
            ok = 0 <= x < w and 0 <= y < h and gt[y, x] > 127
            test.append((x, y, int(ok), int(ob.point3D_id in chosen)))
        info[n] = [
            len(test),
            sum(row[2] for row in test),
            sum(row[3] for row in test),
            sum(row[2] * row[3] for row in test),
        ]
        if len(views) < 6:
            image = cv2.imread(str(d / "WoodenBox/Original" / im.name), cv2.IMREAD_REDUCED_COLOR_4)
            card = cv2.resize(image, (420, 280))
            mask = cv2.resize(gt, (420, 280), interpolation=cv2.INTER_NEAREST)
            cs, _ = cv2.findContours(
                (mask > 127).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(card, cs, -1, (218, 210, 10), 1)
            for x, y, ok, central in test:
                cv2.circle(
                    card,
                    (round(x * 420 / w), round(y * 280 / h)),
                    5 if central else 3,
                    (50, 250, 130) if ok else (0, 185, 255),
                    -1,
                )
            cv2.rectangle(card, (0, 0), (419, 25), (21, 31, 40), -1)
            cv2.putText(
                card,
                f"{im.name}    {info[n][1]}/{info[n][0]} inside mask",
                (10, 18),
                0,
                0.49,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            views.append(card)
    if len(views) == 6:
        cv2.imwrite(
            str(out / (key + ".jpg")), np.vstack([np.hstack(views[:3]), np.hstack(views[3:])])
        )
    return info


def summarize(m, key, total, wood, d, out, rows):
    chosen = points(m)
    ids = {number(i.name) for i in m.images.values() if i.has_pose}
    ring = ids.intersection(set(range(1, 17)) if wood else RING)
    record = {
        "case": key,
        "input": total,
        "registered": len(ids),
        "low_ring": len(ring),
        "points": m.num_points3D(),
        "crop_points": len(chosen),
        "mean_error_px": round(m.compute_mean_reprojection_error(), 4),
    }
    mask = check_wood(m, d, chosen, key, out) if wood else {}
    data = {}
    angles = {}
    if mask:
        for k, v in zip(
            ("projected", "inside", "crop_projected", "crop_inside"),
            np.sum(list(mask.values()), axis=0),
            strict=True,
        ):
            record[k] = int(v)
    if len(ring) >= 3 and 1 in ring:
        ims, (az, _, centre, b) = readcam(m, ring)
        _, (auto, *_) = readcam(m, ids)
        angles = {number(i.name): float(a % 360) for i, a in zip(ims, az, strict=True)}
        ring_angles = sorted(angles[i] for i in ring)
        record["ring_gap_deg"] = round(float(gap(ring_angles)), 3)
        record["pca_all_gap_deg"] = round(float(gap(auto)), 3)
        if not wood:
            ref = readref(d)[0]
            record["reference_mae_deg"] = round(
                float(np.mean([abs((angles[n] - ref[n - 1] + 180) % 360 - 180) for n in ring])), 4
            )
            xyz = np.array([(m.points3D[k].xyz - centre) @ b for k in chosen])
            xyz -= np.median(xyz, axis=0)
            xyz /= np.percentile(np.linalg.norm(xyz, axis=1), 96)
            cloud = []
            for p, k in zip(xyz, chosen, strict=True):
                if np.linalg.norm(p) <= 1.4:
                    rgb = m.points3D[k].color
                    cloud.append(
                        [*(p * 1000).round().astype(int).tolist(), *rgb.tolist(), chosen[k]]
                    )
            data = dict(
                name=key,
                positions=[[i, round(angles[i], 1)] for i in sorted(ring)],
                gap=record["ring_gap_deg"],
                images=len(ids),
                points=cloud,
            )
    for i in range(1, 37 if wood else 68):
        rows.append(
            [
                key,
                i,
                "registered"
                if i in ids
                else "excluded"
                if key.endswith("part") and i in HIDE[wood]
                else "unregistered",
                int(i in ring),
                round(angles[i], 2) if i in angles else "",
                *mask.get(i, [""] * 4),
            ]
        )
    return record, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("outputs/pilot-53/scan-coverage"))
    parser.add_argument("--out", type=Path, default=Path("outputs/pilot-53/scan-coverage/report"))
    args = parser.parse_args()
    d, out = args.data, args.out
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(d / "deps"))
    import pycolmap as pc

    t = time.monotonic()
    records = []
    rows = [
        [
            "case",
            "image",
            "status",
            "registered_low_ring",
            "angle_deg",
            "projected",
            "inside",
            "crop_projected",
            "crop_inside",
        ]
    ]
    bundles = []
    for wood in (False, True):
        for key, total, m in solve(pc, d, wood):
            rec, data = summarize(m, key, total, wood, d, out, rows)
            records.append(rec)
            print(rec, flush=True)
            if data:
                bundles.append(data)
    with (out / "views.csv").open("w", newline="", encoding="utf8") as f:
        csv.writer(f).writerows(rows)
    with (out / "metrics.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in records for k in row)))
        w.writeheader()
        w.writerows(records)
    if len(bundles) == 2:
        thumbs = [None]
        for path in sorted((d / "buddha").glob("*.png")):
            image = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_8)
            small = cv2.resize(image, (220, 124), interpolation=cv2.INTER_AREA)
            thumbs.append(
                base64.b64encode(
                    cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])[1]
                ).decode()
            )
        template = (HERE / "viewer.html").read_text(encoding="utf-8-sig")
        payload = json.dumps(dict(views=bundles, thumbs=thumbs), separators=(",", ":"))
        (out / "index.html").write_text(template.replace("/*DATA*/null", payload), encoding="utf-8")
    print("Seconds", time.monotonic() - t)


if __name__ == "__main__":
    main()
