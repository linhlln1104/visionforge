"""Fetch SKIPP'D files from Stanford and verify the publisher's file sizes and checksums."""

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import requests

CACHE = Path(__file__).resolve().parent / "cache"


def chunk(url, size, offset):
    end = min(offset + 8 * 1024 * 1024, size) - 1
    header = {"Range": f"bytes={offset}-{end}"}
    for attempt in range(4):
        try:
            with requests.get(url, headers=header, stream=True, timeout=60) as response:
                response.raise_for_status()
                expected = f"bytes {offset}-{end}/{size}"
                if response.headers.get("Content-Range") != expected:
                    raise ValueError(f"Unexpected range from {url}")
                data = response.content
                if len(data) != end - offset + 1:
                    raise ValueError("Incomplete data")
                return data
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def fetch(dataset, names):
    meta = requests.get(f"https://purl.stanford.edu/{dataset}.json", timeout=45)
    meta.raise_for_status()
    files = {
        item["filename"]: item
        for group in meta.json()["structural"]["contains"]
        for item in group["structural"]["contains"]
    }
    CACHE.mkdir(exist_ok=True)
    for name in names:
        target = CACHE / name
        spec = files[name]
        expected = next(x["digest"] for x in spec["hasMessageDigests"] if x["type"] == "sha1")
        if target.exists():
            with target.open("rb") as file:
                if hashlib.file_digest(file, "sha1").hexdigest() == expected:
                    print(f"Verified {name}")
                    continue
        temp = target.with_suffix(".part")
        url = f"https://stacks.stanford.edu/file/{dataset}/{name}"
        print(f"Downloading {url} ({spec['size']} bytes)", flush=True)
        start = temp.stat().st_size if temp.exists() else 0
        ranges = range(start, spec["size"], 8 * 1024 * 1024)
        with temp.open("ab") as out, ThreadPoolExecutor(6) as pool:
            for block in pool.map(partial(chunk, url, spec["size"]), ranges):
                out.write(block)
        with temp.open("rb") as file:
            if (
                temp.stat().st_size != spec["size"]
                or hashlib.file_digest(file, "sha1").hexdigest() != expected
            ):
                raise ValueError(f"{name} does not match Stanford metadata.")
        temp.replace(target)
        print(f"Verified {name}", flush=True)


if __name__ == "__main__":
    fetch("sm043zf7254", ["2017_pv_raw.csv", "2017_11_images_raw.tar", "2017_12_images_raw.tar"])
    fetch("dj417rh1007", ["times_test.npy"])
