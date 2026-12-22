"""Download the footage of round 3 into cache/, check it, and cut the parts the demos see.

``python get.py`` repeats everything; files already present with the right hash are kept.
``sources.csv`` lists each file (downloads and cut parts) with size, SHA-256, URL and licence, and
``mixkit_licences.csv`` the licence each Mixkit page states.
"""

# ruff: noqa: I001 - clips comes first: it adds the pilot's folder to the path
from __future__ import annotations

import csv
import re
import subprocess
import time
import urllib.request
from pathlib import Path

import imageio_ffmpeg
from clips import HERE, Clip, Original, clips, originals
from fetch import AGENT, download, sha256

CACHE = HERE / "cache"
FIELDS = ("file", "bytes", "sha256", "url", "licence", "page")


def read(path: Path, key: str) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as handle:
        return {row[key]: row for row in csv.DictReader(handle)}


def write(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def mixkit_licences(items: dict[str, Original]) -> dict[str, str]:
    """Page -> licence name in the page's own copyright notice."""
    path = HERE / "mixkit_licences.csv"
    known = {page: row["licence"] for page, row in read(path, "page").items()}
    for item in items.values():
        if "mixkit.co" not in item.page or item.page in known:
            continue
        with urllib.request.urlopen(urllib.request.Request(item.page, headers=AGENT),
                                    timeout=60) as response:
            found = re.search(r'"copyrightNotice":"([^"]+)"', response.read().decode())
        name = found[1] if found else "not stated"
        known[item.page] = "Mixkit Stock Video Free License" if name == "Free" else name
        time.sleep(0.5)
    write(path, ("page", "licence"), [{"page": p, "licence": known[p]} for p in sorted(known)])
    return known


def cut(clip: Clip, original: Original) -> None:
    """Write the part of ``original`` that ``clip`` describes (same frame rate, no sound)."""
    target = CACHE / clip.file
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    seek = ["-ss", str(clip.seconds[0]), "-t", str(clip.seconds[1])] if clip.seconds else []
    crop = ["-vf", "crop=iw/2:ih:iw/2:0"] if clip.right_half else []
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", *seek,
                    "-i", str(CACHE / original.file), *crop, "-an", "-c:v", "libx264",
                    "-crf", "12", "-pix_fmt", "yuv420p", "-threads", "4", str(target)], check=True)


def main() -> None:
    items = originals()
    listed = read(HERE / "sources.csv", "file")
    licences = mixkit_licences(items)
    rows = []

    def add(file: str, item: Original, url: str, expected: str | None) -> None:
        found = sha256(CACHE / file)
        expected = expected or listed.get(file, {}).get("sha256")
        if expected and found != expected:
            (CACHE / file).unlink()  # so that the next run fetches it again
            raise SystemExit(f"{file}: SHA-256 {found}, expected {expected}")
        rows.append({"file": file, "bytes": (CACHE / file).stat().st_size, "sha256": found,
                     "url": url, "licence": licences.get(item.page, item.licence),
                     "page": item.page})

    for item in items.values():
        download(item.url, CACHE / item.file)
        add(item.file, item, item.url, item.sha256)
    for demo in ("fall-detection", "ppe-compliance"):
        for clip in clips(demo).values():
            item = items[clip.original]
            if clip.file != item.file:
                cut(clip, item)
                add(clip.file, item, f"cut from {item.file}", None)
    write(HERE / "sources.csv", FIELDS, sorted(rows, key=lambda r: r["file"]))
    print(f"{len(rows)} files, {sum(int(r['bytes']) for r in rows) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
