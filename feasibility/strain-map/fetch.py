"""Fetch only the two tensile tests and their reference measurements."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import md5
from pathlib import Path

import requests

CACHE = Path(__file__).resolve().parents[2] / "outputs/pilot-53/strain-map"
FILES = {
    "timeSeries.zip": "ad3e4c724d860eb35d43198e8fe29493",
    "experiments-summary.ods": "3999de4209cda176fc87eba01e527978",
    "1e-1mac01.zip": "564568d824112f3daa87689414e3aea4",
    "1e-1mac02.zip": "60b22b2eb7ad576fc5593c3256c59668",
}


def fetch(name):
    path = CACHE / name
    check = FILES[name]
    if path.exists() and md5(path.read_bytes(), usedforsecurity=False).hexdigest() == check:
        return
    tmp = path.with_suffix(".part")
    url = f"https://zenodo.org/api/records/1312836/files/{name}/content"
    with requests.get(url, stream=True, timeout=120) as response, tmp.open("wb") as out:
        response.raise_for_status()
        digest = md5(usedforsecurity=False)
        for data in response.iter_content(1024 * 1024):
            digest.update(data)
            out.write(data)
    if digest.hexdigest() != check:
        raise ValueError(f"Checksum mismatch for {name}")
    tmp.replace(path)
    print(name, path.stat().st_size, flush=True)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, FILES))
