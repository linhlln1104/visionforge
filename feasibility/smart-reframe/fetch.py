"""Fetch the RetargetVid annotations and the 200 matching DHF1K clips into cache/.

DHF1K ships all 1000 videos in one 3.76 GB RAR on the authors' Google Drive. The archive is not
solid and the server honours HTTP Range, so only the headers up to clip 700 and the 200 annotated
members are transferred. Each member is wrapped back into a one-file RAR, unpacked by the bsdtar
that ships with Windows and checked against the CRC-32 stored in the archive.
"""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import time
import zlib
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
COMMIT = "43673dd83b279c4aedeeea22f32d03582ac45194"
RAW = f"https://raw.githubusercontent.com/bmezaris/RetargetVid/{COMMIT}"
VIDEO_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1UEFQmRdDbtVT-ePjMZVrv9oVV0ra631s&export=download&confirm=t"
)
ARCHIVE_SIZE = 4_032_563_381
CLIPS = [*range(1, 101), *range(601, 701)]
TAR = "C:/Windows/System32/tar.exe"  # bsdtar (libarchive); GNU tar cannot read RAR
END_BLOCK = bytes.fromhex("c43d7b00400700")

session = requests.Session()
session.headers["User-Agent"] = "research-fetch/1.0"


def get(url: str, start: int | None = None, length: int | None = None) -> bytes:
    """GET a whole file or one byte range; any refusal stops the run."""
    headers = {}
    if start is not None:
        headers["Range"] = f"bytes={start}-{start + length - 1}"
    for attempt in range(6):
        try:
            response = session.get(url, headers=headers, timeout=120)
        except requests.RequestException as error:
            print(f"network error, retrying: {type(error).__name__}", flush=True)
            time.sleep(10 * (attempt + 1))
            continue
        if response.status_code in (403, 429):
            raise SystemExit(f"Server refused ({response.status_code}); stopping: {url}")
        response.raise_for_status()
        if start is not None and response.status_code != 206:
            raise SystemExit("Server ignored the byte range; stopping")
        return response.content
    raise SystemExit(f"Network failed six times: {url}")


def fetch_annotations() -> None:
    """Six annotator zips, the official scorer and the authors' published 1:3 crops."""
    for i in range(1, 7):
        save(CACHE / "retarget" / "ann" / f"annotator_{i}.zip", f"annotations/annotator_{i}.zip")
    for name in ("README.md", "LICENSE.md", "retargetvid_eval.py"):
        save(CACHE / "retarget" / name, name)
    for clip in CLIPS:
        name = f"{clip:03d}_1-3.txt"
        save(CACHE / "retarget" / "smartvidcrop" / name, f"results/smartvidcrop/{name}")


def save(path: Path, repo_path: str) -> None:
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(get(f"{RAW}/{repo_path}"))


def extract(index: dict, stem: str, block: bytes) -> None:
    """Unpack one member from its header-plus-data block and verify it."""
    member = index["members"][stem]
    mini = CACHE / "drive" / "member.rar"
    mini.write_bytes(bytes.fromhex(index["lead"]) + block + END_BLOCK)
    out = CACHE / "raw"
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([TAR, "-xf", str(mini), "-C", str(out)], check=True)
    unpacked = next(out.rglob(Path(member["name"].replace("\\", "/")).name))
    data = unpacked.read_bytes()
    assert len(data) == member["size"] and zlib.crc32(data) == member["crc32"], stem
    target = CACHE / "videos" / f"{stem}.avi"
    target.parent.mkdir(parents=True, exist_ok=True)
    unpacked.replace(target)
    mini.unlink()


def fetch_videos() -> None:
    """Walk the member headers in order, unpacking the wanted clips on the way.

    Where wanted clips follow each other the archive is read in large windows; elsewhere only
    the small headers are requested. Progress is saved, so a broken connection can resume.
    """
    index_path = CACHE / "drive" / "index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text())
    else:
        lead = get(VIDEO_URL, 0, 20)  # 7-byte marker and 13-byte main header
        assert lead[:7] == b"Rar!\x1a\x07\x00"
        index = {"lead": lead.hex(), "next": 20, "members": {}}
    wanted = {f"{c:03d}" for c in CLIPS if not (CACHE / "videos" / f"{c:03d}.avi").is_file()}
    window_start, window = 0, b""

    def read(start: int, length: int, ahead: int) -> bytes:
        nonlocal window_start, window
        if not (window_start <= start and start + length <= window_start + len(window)):
            span = min(max(length, ahead), ARCHIVE_SIZE - start)
            window_start, window = start, get(VIDEO_URL, start, span)
        return window[start - window_start : start - window_start + length]

    # Members already indexed but not yet unpacked (an interrupted run).
    for stem in sorted(wanted & index["members"].keys()):
        member = index["members"][stem]
        extract(index, stem, read(member["offset"], member["length"], member["length"]))
        wanted.discard(stem)
    offset = index["next"]
    previous_wanted = True  # the archive starts with clip 001
    while wanted and offset < ARCHIVE_SIZE - 7:
        ahead = 24_000_000 if previous_wanted else 512
        head = read(offset, 512, ahead)
        crc, kind, flags, size = struct.unpack_from("<HBHH", head)
        assert zlib.crc32(head[2:size]) & 0xFFFF == crc, f"bad header at {offset}"
        packed = struct.unpack_from("<I", head, 7)[0] if flags & 0x8000 else 0
        previous_wanted = False
        if kind == 0x74:
            assert not flags & 0x100 and not flags & 0x10, "64-bit or solid member"
            unpacked, _, file_crc = struct.unpack_from("<IBI", head, 11)
            name_size = struct.unpack_from("<H", head, 26)[0]
            name = head[32 : 32 + name_size].split(b"\0")[0].decode("ascii", "replace")
            stem = Path(name.replace("\\", "/")).stem
            index["members"][stem] = {
                "offset": offset,
                "length": size + packed,
                "size": unpacked,
                "crc32": file_crc,
                "name": name,
            }
            if stem in wanted:
                extract(index, stem, read(offset, size + packed, 24_000_000))
                wanted.discard(stem)
                previous_wanted = True
            if len(index["members"]) % 25 == 0:
                print(f"at {stem}, {len(wanted)} clips to fetch", flush=True)
        offset += size + packed
        index["next"] = offset
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(json.dumps(index), newline="\n")
    assert not wanted, f"not in the archive: {sorted(wanted)[:5]}"


def write_manifest() -> None:
    """Size and SHA-256 of every clip, so a later download can be compared."""
    lines = ["clip,bytes,sha256"]
    for clip in CLIPS:
        data = (CACHE / "videos" / f"{clip:03d}.avi").read_bytes()
        lines.append(f"{clip:03d},{len(data)},{hashlib.sha256(data).hexdigest()}")
    (HERE / "clips.csv").write_text("\n".join(lines) + "\n", newline="\n")


if __name__ == "__main__":
    fetch_annotations()
    fetch_videos()
    write_manifest()
