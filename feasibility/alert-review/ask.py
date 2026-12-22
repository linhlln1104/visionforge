"""Round 2: put the questions of questions.py to a Qwen3-VL model, one row per question.

``python ask.py 4b dev`` or ``... fresh`` in cache/env; ``--variants`` and ``--styles`` narrow the
run. The answer is read from the next-token probabilities of the option letters, normalised over the
letters; ``letter_mass`` is what the letters got together (low = the model wanted to say something
else). Rows are appended to answers2_<size>_<set>.csv, so a broken run resumes.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import torch
from PIL import Image
from questions import DESCRIBE, LETTERS, ONLY, ORDERS, PICTURES, STYLES, intro, options, question
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, set_seed

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
FIELDS = ("id", "variant", "style", "order", "choice", "probabilities", "letter_mass", "seconds",
          "description")
NEEDED_MIB = {"2b": 6500, "4b": 11500}


class Model:
    """A loaded model with the two calls needed here: write a sentence, choose a letter."""

    def __init__(self, size: str, device: str) -> None:
        folder = CACHE / "models" / f"qwen3vl-{size}"
        self.processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            folder, dtype=torch.float32 if device == "cpu" else torch.bfloat16,
            local_files_only=True, attn_implementation="sdpa").to(device).eval()
        encode = self.processor.tokenizer.encode
        self.letters = [encode(letter, add_special_tokens=False)[0] for letter in LETTERS]

    def _inputs(self, messages: list[dict]) -> dict:
        return self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt",
            processor_kwargs={"device": self.model.device}).to(self.model.device)

    def sentence(self, messages: list[dict]) -> str:
        inputs = self._inputs(messages)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=60, do_sample=False,
                                      temperature=None, top_p=None, top_k=None)
        text = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                           skip_special_tokens=True)[0]
        return " ".join(text.split())

    def choose(self, messages: list[dict], count: int) -> tuple[list[float], float]:
        with torch.inference_mode():
            logits = self.model(**self._inputs(messages), logits_to_keep=1).logits[0, -1].float()
        mass = logits.softmax(-1)[self.letters[:count]]
        total = float(mass.sum())
        return [float(p) / total for p in mass], total


def turn(role: str, text: str, images: list[Image.Image] | None = None) -> dict:
    pictures = [{"type": "image", "image": image} for image in images or []]
    return {"role": role, "content": [*pictures, {"type": "text", "text": text}]}


def ask(model: Model, kind: str, variant: str, style: str,
        images: list[Image.Image]) -> list[dict]:
    """Both option orders of one question; the description is written once and reused."""
    rows, described = [], ""
    for order in ORDERS:
        started = time.perf_counter()
        text = question(kind, variant, order)
        if style == "describe":
            history = [turn("user", f"{intro(kind, variant)}\n{DESCRIBE[kind]}", images)]
            described = described or model.sentence(history)
            messages = [*history, turn("assistant", described), turn("user", text)]
        else:
            messages = [turn("user", f"{intro(kind, variant)}\n\n{text}", images)]
        shown = options(kind, order)
        probabilities, mass = model.choose(messages, len(shown))
        best = max(range(len(shown)), key=probabilities.__getitem__)
        rows.append({"variant": variant, "style": style, "order": order,
                     "choice": shown[best][0],
                     "probabilities": " ".join(f"{p:.4f}" for p in probabilities),
                     "letter_mass": round(mass, 4),
                     "seconds": round(time.perf_counter() - started, 3),
                     "description": described if style == "describe" else ""})
    return rows


def run(args: argparse.Namespace) -> None:
    suffix = "_fresh" if args.set == "fresh" else ""
    with (HERE / f"alerts{suffix}.csv").open(encoding="utf-8", newline="") as handle:
        alerts = list(csv.DictReader(handle))
    if args.limit:
        alerts = alerts[:: max(1, len(alerts) // args.limit)][: args.limit]
    prefix = "timing2_cpu" if args.device == "cpu" else "answers2"
    path = HERE / f"{prefix}_{args.size}_{args.set}.csv"
    done = set()
    if path.exists():
        with path.open(encoding="utf-8", newline="") as handle:
            done = {(r["id"], r["variant"], r["style"]) for r in csv.DictReader(handle)}
    jobs = [(a, v, s) for v in args.variants for s in args.styles for a in alerts
            if a["kind"] in ONLY.get(v, (a["kind"],)) and (a["id"], v, s) not in done]
    if not jobs:
        print("nothing left to ask")
        return
    set_seed(0)
    if args.device != "cpu":
        torch.set_num_threads(2)  # the pictures are prepared on the GPU; leave the CPU alone
    started = time.perf_counter()
    model = Model(args.size, args.device)
    print(f"loaded in {time.perf_counter() - started:.0f} s; {len(jobs)} jobs", flush=True)
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS, lineterminator="\n")
        if new:
            writer.writeheader()
        for number, (entry, variant, style) in enumerate(jobs, 1):
            folder = CACHE / "pictures" / entry["id"]
            images = [Image.open(folder / f"{n}.png").convert("RGB") for n in PICTURES[variant]]
            rows = ask(model, entry["kind"], variant, style, images)
            writer.writerows({"id": entry["id"], **row} for row in rows)
            handle.flush()
            if number % 100 == 0:
                print(f"{number}/{len(jobs)}  {time.perf_counter() - started:.0f} s", flush=True)
    if args.device != "cpu":
        print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=["2b", "4b"])
    parser.add_argument("set", choices=["dev", "fresh"])
    parser.add_argument("--variants", nargs="+", choices=list(PICTURES), default=list(PICTURES))
    parser.add_argument("--styles", nargs="+", choices=STYLES, default=list(STYLES))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=0, help="only this many alerts")
    parser.add_argument("--lock", type=Path, help="directory used as the heavy-model lock")
    args = parser.parse_args()
    if args.lock:
        os.mkdir(args.lock)  # fails if another pilot holds it
        (args.lock / "owner.txt").write_bytes(b"alert-review\n")
    try:
        if args.device != "cpu":
            free = torch.cuda.mem_get_info()[0] / 2**20
            if free < NEEDED_MIB[args.size]:
                raise SystemExit(f"only {free:.0f} MiB VRAM free, want {NEEDED_MIB[args.size]}")
            print(f"free VRAM {free:.0f} MiB", flush=True)
        run(args)
    finally:
        if args.lock:
            (args.lock / "owner.txt").unlink(missing_ok=True)
            args.lock.rmdir()


if __name__ == "__main__":
    main()
