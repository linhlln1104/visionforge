"""Download the source videos and the two VLMs into cache/, each pinned and hash-checked.

``python fetch.py videos fresh models`` (no argument: all three; ``fresh`` is the test footage of
round 2). Files already present with the right hash are kept; partial files are resumed.
``sources.csv`` lists every file with its size and SHA-256.
"""

from __future__ import annotations

import csv
import hashlib
import sys
import time
import urllib.request
from pathlib import Path

from fresh import clips

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
AGENT = {"User-Agent": "generic-client"}
CAVIAR_URL = "https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/"
CAVIAR = (
    "Browse1 Browse2 Browse3 Browse4 Browse_WhileWaiting1 Browse_WhileWaiting2 Fight_Chase "
    "Fight_OneManDown Fight_RunAway1 Fight_RunAway2 LeftBag LeftBag_AtChair LeftBag_BehindChair "
    "LeftBag_PickedUp LeftBox Meet_Crowd Meet_Split_3rdGuy Meet_WalkSplit Meet_WalkTogether1 "
    "Meet_WalkTogether2 Rest_FallOnFloor Rest_InChair Rest_SlumpOnFloor Rest_WiggleOnFloor "
    "Walk1 Walk2 Walk3"
).split()
EXTRA = {
    "extra/mixkit23236.mp4": "https://assets.mixkit.co/videos/23236/23236-720.mp4",
    "extra/aikido_full.webm": "https://upload.wikimedia.org/wikipedia/commons/0/0f/"
                              "Ueshiba_Mitsuteru_%28Nippon_Budokan%2C_2017%29.webm",
}
MODELS = {
    "qwen3vl-2b": ("Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203"),
    "qwen3vl-4b": ("Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17"),
}
COMMON = ("chat_template.json config.json generation_config.json merges.txt "
          "preprocessor_config.json tokenizer.json tokenizer_config.json "
          "video_preprocessor_config.json vocab.json").split()
WEIGHTS = {
    "qwen3vl-2b": {"model.safetensors":
                   "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"},
    "qwen3vl-4b": {
        "model-00001-of-00002.safetensors":
        "30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9",
        "model-00002-of-00002.safetensors":
        "046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6",
        "model.safetensors.index.json": None,
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, path: Path, tries: int = 20) -> None:
    """Fetch ``url`` to ``path``, resuming a ``.part`` file after a broken connection."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for attempt in range(tries):
        have = part.stat().st_size if part.exists() else 0
        headers = dict(AGENT, Range=f"bytes={have}-") if have else AGENT
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers),
                                        timeout=60) as response:
                resumed = response.status == 206
                total = (have if resumed else 0) + int(response.headers["Content-Length"])
                with part.open("ab" if resumed else "wb") as handle:
                    while block := response.read(1 << 20):
                        handle.write(block)
            if part.stat().st_size >= total:
                part.rename(path)
                return
        except urllib.error.HTTPError as error:
            if error.code in (403, 429):
                raise  # not ours to work around
            print(f"  {path.name}: {error}", flush=True)
        except OSError as error:
            print(f"  {path.name}: {error}", flush=True)
        time.sleep(min(60, 3 * (attempt + 1)))  # the network here drops for minutes
    raise SystemExit(f"could not download {url}")


def videos() -> list[tuple[Path, str, str | None]]:
    items = [(CACHE / "caviar" / f"{name}.mpg", f"{CAVIAR_URL}{name}/{name}.mpg", None)
             for name in CAVIAR]
    return items + [(CACHE / name, url, None) for name, url in EXTRA.items()]


def fresh() -> list[tuple[Path, str, str | None]]:
    return [(CACHE / file, url, None)
            for demo in ("fall-detection", "ppe-compliance", "helmet-check", "abandoned-object")
            for file, url in clips(demo).values()]


def models() -> list[tuple[Path, str, str | None]]:
    items = []
    for folder, (repo, revision) in MODELS.items():
        base = f"https://huggingface.co/{repo}/resolve/{revision}/"
        for name in [*COMMON, *WEIGHTS[folder]]:
            items.append((CACHE / "models" / folder / name, base + name,
                          WEIGHTS[folder].get(name)))
    return items


def main() -> None:
    wanted = sys.argv[1:] or ["videos", "fresh", "models"]
    listed = {}
    sources = HERE / "sources.csv"
    if sources.exists():
        with sources.open(encoding="utf-8", newline="") as handle:
            listed = {row["file"]: row for row in csv.DictReader(handle)}
    for group in wanted:
        for path, url, expected in {"videos": videos, "fresh": fresh,
                                     "models": models}[group]():
            download(url, path)
            name = path.relative_to(CACHE).as_posix()
            found = sha256(path)
            expected = expected or (listed.get(name) or {}).get("sha256")
            if expected and found != expected:
                raise SystemExit(f"{name}: SHA-256 {found}, expected {expected}")
            listed[name] = {"file": name, "bytes": path.stat().st_size, "sha256": found, "url": url}
            print(f"ok {name}", flush=True)
    with sources.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, ["file", "bytes", "sha256", "url"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(listed[name] for name in sorted(listed))


if __name__ == "__main__":
    main()
