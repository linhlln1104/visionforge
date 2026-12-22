"""Read selected members of Mendeley 4wkt6thgp6 v1 without downloading whole archives."""

import hashlib
import io
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
API = "https://data.mendeley.com/public-api/datasets/4wkt6thgp6/files?folder_id=root&version=1"
PICK = {
    "GermPredRecords.zip": [
        "summary_ZM.txt",
        "zm.pbtxt",
        "eval_zm.record",
        "test_zm.record",
    ],
    "GermPredModels.zip": ["pipeline.config", "frozen_inference_graph.pb"],
}
SHA256 = {
    "summary_ZM.txt": "82e2228b0eb71001f11b4281a43b464e8c5c0b7466a1bf207c40a53352fa7aa6",
    "zm.pbtxt": "d2e42fdb69dd72a767d981a800583719cdbc8bd912b1e5944bf5f692a7a2a93d",
    "eval_zm.record": "384dc8da5fa4f33053ba747895592fa11139088b32d9e3c06a15bc9ba4b15cfe",
    "test_zm.record": "ac3fb96910f15b9c2fbcac473ddf3758c2dc982b7fbdfe9caa1edcd7cc78a0ec",
    "pipeline.config": "10fb25f6131bf692ea14dab8f638f79f41101188310aae5367a2d0db1accd5f8",
    "frozen_inference_graph.pb": "2432d730de1cd59c3dfa4cb9791f7acceb9be4aec9c68cfa3ade54097a760948",
}


def chunk(url, size, first, last):
    for attempt in range(4):
        try:
            with requests.get(
                url, headers={"Range": f"bytes={first}-{last}"}, stream=True, timeout=65
            ) as r:
                r.raise_for_status()
                if r.headers.get("Content-Range") != f"bytes {first}-{last}/{size}":
                    raise ValueError(f"Bad byte range {first} through {last}")
                data = r.content
                if len(data) == last - first + 1:
                    return data
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(1 + attempt)
    raise OSError("Failed to read complete range")


def extract(meta, names):
    url, size = meta["download_url"], meta["size"]
    directory = chunk(url, size, size - 65536, size - 1)
    with zipfile.ZipFile(io.BytesIO(directory)) as archive:
        for name in names:
            target = CACHE / name
            (info,) = (
                i
                for i in archive.infolist()
                if "/ZeaMays/" in i.filename and i.filename.endswith("/" + name)
            )
            if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == SHA256[name]:
                continue
            print("Fetching", info.filename, info.compress_size, flush=True)
            offset = info.header_offset + size - len(directory)
            end = min(size, offset + info.compress_size + 1024)
            step = 10_000_000
            with ThreadPoolExecutor(4) as pool:
                blob = b"".join(
                    pool.map(
                        lambda a, s=step, e=end: chunk(url, size, a, min(a + s, e) - 1),
                        range(offset, end, step),
                    )
                )
            n, extra = struct.unpack_from("<HH", blob, 26)
            if blob[:4] != b"PK\x03\x04" or blob[30 : 30 + n] != info.filename.encode():
                raise ValueError(f"Incorrect local header for {name}")
            start = 30 + n + extra
            raw = blob[start : start + info.compress_size]
            if info.compress_type == zipfile.ZIP_DEFLATED:
                raw = zlib.decompress(raw, -15)
            if len(raw) != info.file_size or zlib.crc32(raw) != info.CRC:
                raise ValueError(f"Failed CRC for {name}")
            digest = hashlib.sha256(raw).hexdigest()
            if digest != SHA256[name]:
                raise ValueError(f"Unexpected file contents for {name}")
            print(name, len(raw), digest, flush=True)
            target.write_bytes(raw)


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    response = requests.get(API, timeout=30)
    response.raise_for_status()
    lookup = {r["filename"]: r["content_details"] for r in response.json()}
    for key, names in PICK.items():
        extract(lookup[key], names)
