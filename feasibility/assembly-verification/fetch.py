"""Fetch selected IndustReal v2 members from 4TU via HTTP ranges. No full archives."""
import hashlib
import io
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent / "cache"
ROOT.mkdir(exist_ok=True)
ORIGIN = "https://data.4tu.nl/file/b008dd74-020d-4ea4-a8ba-7bb60769d224/"
RGB = "cf21602e-4424-42a4-b05d-9897957082ad"
WEIGHTS = "614991bf-2f3f-42b2-ba95-f4b955112d5a"
LABELS = [
    ("ec7a4f94-7c1d-497d-b75a-4e694b7a9f7e", 7535688635, 16586000),
    ("d07789b6-83b1-429d-be0c-95edba210757", 5952711048, 13950000),
]
CLIPS = ("03_assy_0_1", "03_assy_1_3", "10_assy_0_1", "10_assy_3_2")
MODEL = "asd_best_IndustRealandSynthetic.pt"
BLOCK = 8 * 1024 * 1024


def read_span(key, start, end):
    name = ROOT / f"{key}-{start}-{end}.bin"
    if not name.exists():
        for n in range(4):
            try:
                with requests.get(ORIGIN + key, stream=True, timeout=(12, 65),
                                  headers={"Range": f"bytes={start}-{end}"}) as r:
                    if r.status_code != 206 or not r.headers.get(
                        "Content-Range", ""
                    ).startswith(f"bytes {start}-{end}/"):
                        raise ValueError(f"Unexpected range response {r.status_code}")
                    data = r.content
                    if len(data) != end - start + 1:
                        raise ValueError("Truncated range")
                    name.write_bytes(data)
                break
            except (ValueError, requests.RequestException):
                if n == 3:
                    raise
                time.sleep(2 ** n)
    return name.read_bytes()


def part(key, start, size):
    end = start + size
    with ThreadPoolExecutor(max_workers=5) as pool:
        return b"".join(pool.map(lambda i: read_span(key, i, min(end, i + BLOCK) - 1),
                                 range(start, end, BLOCK)))


def archive_index(key, size, tail_size=65536):
    start = size - tail_size
    data = part(key, start, tail_size)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        entries = z.infolist()
        for entry in entries:
            entry.header_offset += start
        return entries


def extract(key, entry, filename=None):
    path = ROOT / (filename or Path(entry.filename).name)
    if path.exists() and zlib.crc32(path.read_bytes()) == entry.CRC:
        return path
    start = entry.header_offset
    raw = part(key, start, entry.compress_size + 512)
    if raw[:4] != b"PK\x03\x04":
        raise ValueError("Missing ZIP header")
    offset = 30 + sum(struct.unpack_from("<HH", raw, 26))
    block = raw[offset:offset + entry.compress_size]
    data = zlib.decompress(block, -15) if entry.compress_type == 8 else block
    if zlib.crc32(data) != entry.CRC or len(data) != entry.file_size:
        raise ValueError("Bad ZIP member")
    path.write_bytes(data)
    print(path.name, len(data), hashlib.sha256(data).hexdigest(), flush=True)
    for pos in range(start, start + len(raw), BLOCK):
        (ROOT / f"{key}-{pos}-{min(pos + BLOCK, start + len(raw)) - 1}.bin").unlink()
    return path


def main():
    videos = archive_index(RGB, 4960644152)
    weights = archive_index(WEIGHTS, 570199598)
    extract(RGB, next(x for x in videos if x.filename == CLIPS[0] + ".mp4"))
    extract(WEIGHTS, next(x for x in weights if x.filename.endswith("/" + MODEL)))
    for clip in CLIPS[1:]:
        extract(RGB, next(x for x in videos if x.filename == clip + ".mp4"))
    for key, size, tail in LABELS:
        for entry in archive_index(key, size, tail):
            if entry.filename in {x + "/PSR_labels_with_errors.csv" for x in CLIPS}:
                extract(key, entry, entry.filename.replace("/", "_"))


if __name__ == "__main__":
    main()
