"""Download the input video frames, the laser-scan subsample and the ARKit mesh of each room.

Neither a whole .mov nor a whole scan is fetched. HTTP Range requests take the start of every
one-second group of pictures (its keyframe is decoded, so one frame per second) and evenly spaced
blocks of each FARO point cloud.
"""

import csv
import hashlib
import http.client
import io
import json
import struct
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import imageio_ffmpeg
import numpy as np
from rooms import BASE_URL, DATA, HERE, ROOMS, Room

SAMPLES_PER_KEY = 6  # keyframe plus what the decoder needs to emit it
BLOCKS, BLOCK_POINTS = 400, 2300
SCAN_RECORD = np.dtype(
    [(n, "<f8") for n in "xyz"]
    + [(n, "u1") for n in ("r", "g", "b", "a")]
    + [("quality", "<f8"), ("radius", "<f8")]
)


def get(url: str, start: int | None = None, stop: int | None = None) -> bytes:
    """GET a URL or the byte range [start, stop); retry dropped connections, not refusals."""
    headers = {"User-Agent": "generic"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{stop - 1}"
    for attempt in range(5):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=90
            ) as response:
                body = response.read()
            if start is None or len(body) == stop - start:
                return body
        except urllib.error.HTTPError as error:
            if error.code in (403, 429):
                raise
        except (http.client.HTTPException, OSError):
            pass
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Download failed: {url}")


def boxes(data: bytes, path: list[bytes], start: int = 0, stop: int | None = None) -> list[bytes]:
    """Payloads of all MP4 boxes found at a path of box types."""
    stop = len(data) if stop is None else stop
    found = []
    while start + 8 <= stop:
        size, kind = struct.unpack_from(">I4s", data, start)
        if size < 8:
            break
        if kind == path[0]:
            if len(path) == 1:
                found.append(data[start + 8 : start + size])
            else:
                found += boxes(data, path[1:], start + 8, start + size)
        start += size
    return found


def sample_table(moov: bytes) -> tuple[list[int], list[int], list[int], float]:
    """Byte offset and size of every video sample, keyframe indices and frame rate."""
    track = boxes(moov, [b"trak"])[0]
    media = boxes(track, [b"mdia"])[0]
    table = boxes(media, [b"minf", b"stbl"])[0]

    def numbers(name: bytes, skip: int = 4) -> list[int]:
        payload = boxes(table, [name])[0][skip:]
        return list(struct.unpack(f">{len(payload) // 4}I", payload))

    sizes = numbers(b"stsz", 12)
    keys = [k - 1 for k in numbers(b"stss", 8)]
    chunk_offsets = numbers(b"stco", 8)
    runs = np.array(numbers(b"stsc", 8)).reshape(-1, 3)
    offsets, sample = [], 0
    for chunk, offset in enumerate(chunk_offsets, start=1):
        per_chunk = runs[runs[:, 0] <= chunk][-1, 1]
        for _ in range(per_chunk):
            offsets.append(offset)
            offset += sizes[sample]
            sample += 1
    header = boxes(media, [b"mdhd"])[0]
    scale, duration = struct.unpack_from(">II", header, 12)
    return offsets, sizes, keys, len(sizes) * scale / duration


def fetch_video(room: Room) -> dict:
    """Build a sparse local .mov, decode its keyframes and delete the .mov.

    ffmpeg applies the rotation stored in the file, as a player would for any phone video.
    """
    folder = DATA / room.visit / "frames"
    url = f"{BASE_URL}/Validation/{room.video}/{room.video}.mov"
    head = get(url, 0, 64)
    position, total = 0, 0
    pieces: dict[int, bytes] = {}
    while True:
        header = head if position == 0 else get(url, position, position + 16)
        size, kind = struct.unpack_from(">I4s", header)
        if size == 1:
            size = struct.unpack_from(">Q", header, 8)[0]
        if kind == b"mdat":
            pieces[position] = header[:16]
        else:
            pieces[position] = get(url, position, position + size)
        position += size
        if kind == b"moov":
            total = position
            break
    moov = next(v for v in pieces.values() if v[4:8] == b"moov")[8:]
    offsets, sizes, keys, fps = sample_table(moov)

    def group(key: int) -> tuple[int, bytes]:
        last = min(key + SAMPLES_PER_KEY, len(sizes)) - 1
        return offsets[key], get(url, offsets[key], offsets[last] + sizes[last])

    with ThreadPoolExecutor(4) as pool:
        pieces.update(pool.map(group, keys))
    digest = hashlib.sha256()
    movie = DATA / room.visit / "sparse.mov"
    movie.parent.mkdir(parents=True, exist_ok=True)
    with movie.open("wb") as file:
        for offset, piece in sorted(pieces.items()):
            digest.update(piece)
            file.seek(offset)
            file.write(piece)
        file.truncate(total)
    folder.mkdir(exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    for index, key in enumerate(keys):
        # Without accurate seek, ffmpeg emits the keyframe at or before the requested time.
        command = [ffmpeg, "-v", "fatal", "-max_error_rate", "1", "-threads", "1",
                   "-noaccurate_seek"]
        command += ["-ss", f"{(key + 3) / fps:.4f}"]
        command += ["-i", str(movie), "-frames:v", "1"]
        command += ["-vf", "scale='if(gt(iw,ih),1036,-2)':'if(gt(iw,ih),-2,1036)'", "-q:v", "2"]
        subprocess.run(command + ["-y", str(folder / f"{index:04d}.jpg")], check=True)
    movie.unlink()
    return {
        "video_url": url,
        "video_file_bytes": total,
        "video_bytes_fetched": sum(map(len, pieces.values())),
        "video_fetched_sha256": digest.hexdigest(),
        "frames": len(list(folder.glob("*.jpg"))),
        "seconds": round(len(sizes) / fps, 1),
    }


def scan_ids(visit: str) -> list[str]:
    """FARO scan ids of a venue, from the dataset's mapping table."""
    path = DATA / "mapping.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"{BASE_URL}/laser_scanner_point_clouds/laser_scanner_point_clouds_mapping.csv"
        path.write_bytes(get(url))
    rows = csv.DictReader(io.StringIO(path.read_text()))
    return [r["laser_scanner_point_clouds_id"] for r in rows if r["visit_id"] == visit]


def fetch_scan(room: Room, scan: str) -> dict:
    """Evenly spaced blocks of one FARO cloud.

    The .ply points are already in the venue frame; the pose file only gives the scanner position.
    """
    base = f"{BASE_URL}/laser_scanner_point_clouds/{room.visit}/{scan}"
    header = get(f"{base}.ply", 0, 1024)
    start = header.index(b"end_header\n") + 11
    count = int(header.split(b"element vertex ")[1].split()[0])
    starts = np.linspace(0, count - BLOCK_POINTS, BLOCKS).astype(np.int64)

    def block(first: int) -> bytes:
        begin = start + int(first) * SCAN_RECORD.itemsize
        return get(f"{base}.ply", begin, begin + BLOCK_POINTS * SCAN_RECORD.itemsize)

    with ThreadPoolExecutor(6) as pool:
        raw = b"".join(pool.map(block, starts))
    pose_text = get(f"{base}_pose.txt")
    pose = np.loadtxt(io.BytesIO(pose_text), delimiter=",")
    points = np.frombuffer(raw, SCAN_RECORD)
    xyz = np.stack([points["x"], points["y"], points["z"]], 1)
    rgb = np.stack([points["r"], points["g"], points["b"]], 1)
    np.savez_compressed(DATA / room.visit / f"scan_{scan}.npz", xyz=xyz, rgb=rgb,
                        origin=pose[3, :3])
    return {
        "scan": scan,
        "points_in_file": count,
        "points_fetched": len(points),
        "sha256_fetched": hashlib.sha256(raw).hexdigest(),
    }


def fetch_mesh(room: Room) -> dict:
    """The dataset's own ARKit mesh of the input video (used to locate the room in the scans)."""
    path = DATA / room.visit / "mesh.ply"
    url = f"{BASE_URL}/Validation/{room.video}/{room.video}_3dod_mesh.ply"
    if not path.exists():
        path.write_bytes(get(url))
    body = path.read_bytes()
    return {"mesh_bytes": len(body), "mesh_sha256": hashlib.sha256(body).hexdigest()}


def main() -> None:
    """Fetch everything that is missing and record sizes and hashes in manifest.json."""
    manifest_path = HERE / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    def save() -> None:
        manifest_path.write_text(json.dumps(manifest, indent=1) + "\n", newline="\n")

    for room in ROOMS:
        entry = manifest.setdefault(room.visit, {})
        (DATA / room.visit).mkdir(parents=True, exist_ok=True)
        if "frames" not in entry or not (DATA / room.visit / "frames").exists():
            entry.update(fetch_video(room))
            save()
        entry.update(fetch_mesh(room))
        scans = {s["scan"]: s for s in entry.get("scans", [])}
        for scan in scan_ids(room.visit)[:3]:
            if scan not in scans or not (DATA / room.visit / f"scan_{scan}.npz").exists():
                scans[scan] = fetch_scan(room, scan)
                entry["scans"] = list(scans.values())
                save()
        print(room.visit, entry["frames"], "frames,", len(scans), "scans", flush=True)


if __name__ == "__main__":
    main()
