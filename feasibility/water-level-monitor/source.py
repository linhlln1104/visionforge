"""Download selected entries only from Zenodo 10812125. Check each ZIP CRC32."""

import io
import struct
import time
import zipfile
import zlib
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)
URL = "https://zenodo.org/records/10812125/files/SAM_water_level_Dataset.zip"
SIZE = 2605753333
TAIL_START = SIZE - 600000


def get_range(a, b):
    for i in range(3):
        try:
            with requests.get(
                URL, headers={"Range": f"bytes={a}-{b - 1}"}, timeout=35, stream=True
            ) as r:
                r.raise_for_status()
                if r.headers.get("content-range") != f"bytes {a}-{b - 1}/{SIZE}":
                    raise ValueError("unexpected range")
                return r.content
        except requests.RequestException:
            if i == 2:
                raise
            time.sleep(2**i)


def entries():
    tail = CACHE / "tail"
    if not tail.is_file():
        tail.write_bytes(get_range(TAIL_START, SIZE))
    with zipfile.ZipFile(io.BytesIO(tail.read_bytes())) as z:
        return [i for i in z.infolist() if not i.is_dir()]


def fetch(info):
    dest = CACHE / Path(info.filename).name
    if not dest.is_file() or zlib.crc32(dest.read_bytes()) != info.CRC:
        a = TAIL_START + info.header_offset
        data = get_range(a, a + 30 + len(info.filename) + info.compress_size + 100)
        n, m = struct.unpack_from("<HH", data, 26)
        offset = 30 + n + m
        raw = zlib.decompress(data[offset : offset + info.compress_size], wbits=-15)
        if zlib.crc32(raw) != info.CRC:
            raise ValueError(f"CRC mismatch in {dest}")
        dest.write_bytes(raw)
    return dest


def labels(names_only=False):
    """Only manual ground truth in column M. Ignore the simulated results."""
    import xml.etree.ElementTree as ET

    with zipfile.ZipFile(fetch(entries()[0])) as book:
        strings = [c.findtext("{*}t") for c in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        rows = ET.fromstring(book.read("xl/worksheets/sheet1.xml")).find("{*}sheetData")
        for row in rows[2:]:
            cells = {c.get("r")[0]: c.findtext("{*}v") for c in row}
            name = strings[int(cells["B"])]
            yield name, None if names_only else float(cells["M"])


# Calibration days precede all evaluation days. Select by time only for evaluation.
TRAIN = [
    "P23052700112410.jpg",
    "P23052711112510.jpg",
    "P23053108111910.jpg",
    "P23060107111810.jpg",
    "P23060209262510.jpg",
    "P23060300262310.jpg",
    "P23060510112010.jpg",
]
REFERENCE = "P23052711562410.jpg"


def test_names():
    dates = {}
    for name, _ in labels(names_only=True):
        if name[1:7] >= "230606":
            dates.setdefault(name[1:7], []).append(name)
    selected = set()
    for day, names in dates.items():
        for hour in ("00", "12"):
            available = sorted(n for n in names if n[7:9] == hour)
            if available:
                selected.add(available[0])
        if day == "230610":
            selected.update(n for n in names if "10" <= n[7:9] < "14")
    return sorted(selected)


def download():
    from concurrent.futures import ThreadPoolExecutor

    paths = {Path(i.filename).name: i for i in entries()}
    with ThreadPoolExecutor(3) as pool:
        for f in pool.map(fetch, (paths[n] for n in [REFERENCE, *TRAIN, *test_names()])):
            print(f.name, flush=True)


if __name__ == "__main__":
    download()
