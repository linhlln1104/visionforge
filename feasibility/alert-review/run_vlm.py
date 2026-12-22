"""Ask a Qwen3-VL model about every alert, one answer per input variant and wording.

``python run_vlm.py 2b`` (or ``4b``), in the environment of cache/env. Answers are appended to
``answers_<size>.csv`` as they come, so a broken run resumes. Takes the machine's heavy-model
lock and releases it at the end. ``--device cpu --limit 5`` times a few alerts on the CPU
(into ``timing_cpu_<size>.csv``). ``--dry-run`` only counts what is left to ask.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from collections import Counter
from pathlib import Path

import torch
from collect import CLAIMS
from PIL import Image
from prompts import PICTURES, TEMPLATES, parse, question
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, set_seed

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
FIELDS = ("id", "variant", "wording", "verdict", "p_real", "p_false", "p_unsure", "seconds",
          "answer")
# free VRAM (MiB) wanted before loading, with room for the image tokens
NEEDED = {"2b": 6500, "4b": 11500}
FIRST_WORDS = {"real": ("real", "Real"), "false": ("false", "False"),
               "unsure": ("uns", "Uns", "unsure", "Unsure")}


def read_done(path: Path) -> set[tuple[str, str, str]]:
    """The questions already answered. A row cut off by a killed run is removed first."""
    if not path.exists():
        return set()
    saved = path.read_bytes()
    if not saved.endswith(b"\n"):
        path.write_bytes(saved[: saved.rfind(b"\n") + 1])
    with path.open(encoding="utf-8", newline="") as handle:
        return {(r["id"], r["variant"], r["wording"]) for r in csv.DictReader(handle)}


def first_token_ids(tokenizer) -> dict[str, list[int]]:
    """The tokens an answer can start with, per verdict."""
    return {verdict: sorted({tokenizer.encode(word, add_special_tokens=False)[0]
                             for word in words})
            for verdict, words in FIRST_WORDS.items()}


def ask(model, processor, ids: dict, images: list[Image.Image], text: str) -> dict:
    """Greedy answer plus the first token's probability of each verdict (normalised)."""
    content = [{"type": "image", "image": image} for image in images]
    messages = [{"role": "user", "content": [*content, {"type": "text", "text": text}]}]
    started = time.perf_counter()
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=40, do_sample=False, temperature=None,
                             top_p=None, top_k=None, output_logits=True,
                             return_dict_in_generate=True)
    answer = processor.batch_decode(out.sequences[:, inputs["input_ids"].shape[1]:],
                                    skip_special_tokens=True)[0]
    seconds = time.perf_counter() - started
    probabilities = out.logits[0][0].float().softmax(-1)
    mass = {k: float(probabilities[v].sum()) for k, v in ids.items()}
    total = sum(mass.values()) or 1.0
    return {"verdict": parse(answer), "answer": " ".join(answer.split()),
            "seconds": round(seconds, 3),
            **{f"p_{k}": round(v / total, 4) for k, v in mass.items()}}


def run(args: argparse.Namespace) -> None:
    with (HERE / "alerts.csv").open(encoding="utf-8", newline="") as handle:
        alerts = list(csv.DictReader(handle))
    name = f"timing_cpu_{args.size}" if args.device == "cpu" else f"answers_{args.size}"
    path = HERE / f"{name}.csv"
    done = read_done(path)
    wordings = ["base"] if args.device == "cpu" else list(TEMPLATES)
    variants = args.variants or (["full", "crop", "frames"] if args.device == "cpu"
                                 else list(PICTURES))
    if args.limit:
        alerts = alerts[:: max(1, len(alerts) // args.limit)][: args.limit]
    jobs = [(a, v, w) for a in alerts for v in variants for w in wordings
            if (a["id"], v, w) not in done]
    if args.dry_run or not jobs:
        left = Counter(v for _, v, _ in jobs)
        print(f"{len(done)} saved, {len(jobs)} to ask: {dict(left)}")
        return
    set_seed(0)
    folder = CACHE / "models" / f"qwen3vl-{args.size}"
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
    started = time.perf_counter()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        folder, dtype=dtype, local_files_only=True, attn_implementation="sdpa")
    model = model.to(args.device).eval()
    print(f"loaded in {time.perf_counter() - started:.0f} s; {len(jobs)} questions", flush=True)
    ids = first_token_ids(processor.tokenizer)
    new = not path.exists() or not path.stat().st_size
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS, lineterminator="\n")
        if new:
            writer.writeheader()
        for number, (entry, variant, wording) in enumerate(jobs, 1):
            pictures = CACHE / "pictures" / entry["id"]
            images = [Image.open(pictures / f"{n}.png").convert("RGB")
                      for n in PICTURES[variant]]
            text = question(variant, wording, CLAIMS[entry["kind"]])
            writer.writerow({"id": entry["id"], "variant": variant, "wording": wording,
                             **ask(model, processor, ids, images, text)})
            handle.flush()
            if number % 100 == 0:
                print(f"{number}/{len(jobs)}", flush=True)
    if args.device != "cpu":
        print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=["2b", "4b"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--variants", nargs="+", choices=list(PICTURES),
                        help="run only these inputs, to hold the lock for a shorter time")
    parser.add_argument("--limit", type=int, default=0, help="only this many alerts")
    parser.add_argument("--lock", type=Path, help="directory used as the heavy-model lock")
    parser.add_argument("--dry-run", action="store_true",
                        help="count the questions still unanswered; loads no model, takes no lock")
    args = parser.parse_args()
    if args.dry_run:
        run(args)
        return
    if args.lock:
        while True:
            try:
                os.mkdir(args.lock)
                break
            except FileExistsError:
                time.sleep(20)
        (args.lock / "owner.txt").write_text("alert-review\n", encoding="utf-8")
    try:
        if args.device != "cpu":
            free = torch.cuda.mem_get_info()[0] / 2**20
            if free < NEEDED[args.size]:
                raise SystemExit(f"only {free:.0f} MiB VRAM free, want {NEEDED[args.size]}")
            print(f"free VRAM {free:.0f} MiB", flush=True)
        run(args)
    finally:
        if args.lock:
            (args.lock / "owner.txt").unlink(missing_ok=True)
            args.lock.rmdir()


if __name__ == "__main__":
    main()
