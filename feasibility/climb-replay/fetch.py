"""Fetch only three 25 fps recordings and their annotations from The Way Up."""

import io
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

DATA = Path(__file__).resolve().parents[2] / "outputs/pilot-53/climb-replay"
CLIPS = {"p3": "orange", "p8": "orange", "p9": "green"}
URL = "https://zenodo.org/records/15196867/files/dataset.zip"
SIZE = 20_889_661_515


def get(start, stop):
    for i in range(4):
        try:
            with requests.get(
                URL, headers={"Range": f"bytes={start}-{stop - 1}"}, stream=True, timeout=(10, 45)
            ) as r:
                if (
                    r.status_code != 206
                    or r.headers.get("Content-Range") != f"bytes {start}-{stop - 1}/{SIZE}"
                ):
                    raise RuntimeError("Partial download unavailable. Check the source.")
                if len(r.content) == stop - start:
                    return r.content
        except (requests.RequestException, RuntimeError):
            if i == 3:
                raise
            time.sleep(2**i)
    raise RuntimeError("Truncated range")


def main():
    offset = SIZE - 262144
    directory = zipfile.ZipFile(io.BytesIO(get(offset, SIZE)))

    def extract(name):
        entry = directory.getinfo(name)
        file = DATA / name
        if file.exists() and zlib.crc32(file.read_bytes()) == entry.CRC:
            return
        start = offset + entry.header_offset
        raw = get(start, start + entry.compress_size + 512)
        assert raw[:4] == b"PK\x03\x04"
        pos = 30 + sum(struct.unpack_from("<HH", raw, 26))
        payload = raw[pos : pos + entry.compress_size]
        if entry.compress_type == zipfile.ZIP_DEFLATED:
            payload = zlib.decompress(payload, -15)
        if len(payload) != entry.file_size or zlib.crc32(payload) != entry.CRC:
            raise ValueError(f"Bad checksum for {name}")
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_bytes(payload)
        print(name, len(payload), f"{entry.CRC:08x}", flush=True)

    names = [
        f"{person}/{route}{suffix}"
        for person, route in CLIPS.items()
        for suffix in (".mp4", "_routeAnnotation.json", "_holdUsage.csv")
    ]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(extract, names))


if __name__ == "__main__":
    main()
