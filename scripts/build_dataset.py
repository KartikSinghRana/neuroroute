"""Build the fixed-seed, stratified benchmark pool + quick subset + train/val/test splits.

Writes:
  data/processed/questions.jsonl   one record per question (full pool, ~1050)
  data/processed/quick_ids.json    200-question stratified subset of the same pool
  data/processed/splits.json       {"train": [...], "val": [...], "test": [...]} stratified by source
  data/raw/images/<qid>.png        ScienceQA images
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from neuroroute.config import DATA, load_config  # noqa: E402  (sets HF_HOME before datasets import)

from datasets import load_dataset  # noqa: E402

LET = "ABCDEFGHIJ"
TARGETS = {"gsm8k": 250, "mmlu": 250, "arc_challenge": 150, "arc_easy": 100, "squad": 150,
           "scienceqa": 150}
IMG_DIR = DATA / "raw" / "images"


def fmt_mcq(question: str, options: list[str], context: str | None = None) -> str:
    parts = []
    if context:
        parts.append(f"Context: {context.strip()}")
    parts.append(f"Question: {question.strip()}")
    parts.append("Options:")
    parts += [f"{LET[i]}. {o}" for i, o in enumerate(options)]
    return "\n".join(parts)


def gsm8k(rng: random.Random, n: int) -> list[dict]:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    idx = rng.sample(range(len(ds)), n)
    out = []
    for i in idx:
        r = ds[i]
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        out.append({"qid": f"gsm8k-{i}", "source": "gsm8k", "kind": "numeric",
                    "question": r["question"].strip(), "gold": gold})
    return out


def mmlu(rng: random.Random, n: int) -> list[dict]:
    ds = load_dataset("cais/mmlu", "all", split="test")
    by_subj: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(ds["subject"]):
        by_subj[s].append(i)
    for v in by_subj.values():
        rng.shuffle(v)
    subjects = sorted(by_subj)
    picked: list[int] = []
    k = 0
    while len(picked) < n:  # round-robin over subjects => stratified
        s = subjects[k % len(subjects)]
        pos = k // len(subjects)
        if pos < len(by_subj[s]):
            picked.append(by_subj[s][pos])
        k += 1
    out = []
    for i in picked:
        r = ds[i]
        out.append({"qid": f"mmlu-{i}", "source": "mmlu", "kind": "mcq",
                    "question": fmt_mcq(r["question"], r["choices"]), "options": r["choices"],
                    "gold": LET[r["answer"]], "subject": r["subject"]})
    return out


def arc(rng: random.Random, n: int, name: str, src: str) -> list[dict]:
    ds = load_dataset("allenai/ai2_arc", name, split="test")
    idx = rng.sample(range(len(ds)), n)
    out = []
    for i in idx:
        r = ds[i]
        labels, texts = r["choices"]["label"], r["choices"]["text"]
        if r["answerKey"] not in labels:
            continue
        out.append({"qid": f"{src}-{i}", "source": src, "kind": "mcq",
                    "question": fmt_mcq(r["question"], texts), "options": texts,
                    "gold": LET[labels.index(r["answerKey"])]})
    return out


def squad(rng: random.Random, n: int) -> list[dict]:
    ds = load_dataset("rajpurkar/squad", split="validation")
    idx = rng.sample(range(len(ds)), n)
    out = []
    for i in idx:
        r = ds[i]
        out.append({"qid": f"squad-{i}", "source": "squad", "kind": "f1",
                    "question": r["question"].strip(), "gold": list(dict.fromkeys(r["answers"]["text"])),
                    "squad_title": r["title"]})
    return out


def scienceqa(rng: random.Random, n: int) -> list[dict]:
    ds = load_dataset("derek-thomas/ScienceQA", split="test")
    has_img = [i for i, im in enumerate(ds["image"]) if im is not None]
    idx = rng.sample(has_img, min(n, len(has_img)))
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for i in idx:
        r = ds[i]
        qid = f"scienceqa-{i}"
        path = IMG_DIR / f"{qid}.png"
        r["image"].convert("RGB").save(path)
        hint = (r.get("hint") or "").strip() or None
        out.append({"qid": qid, "source": "scienceqa", "kind": "mcq",
                    "question": fmt_mcq(r["question"], r["choices"], hint), "options": r["choices"],
                    "gold": LET[r["answer"]], "image": str(path.relative_to(DATA.parent).as_posix())})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config()["dataset"]
    seed = a.seed if a.seed is not None else cfg["seed"]
    builders = {
        "gsm8k": lambda r: gsm8k(r, TARGETS["gsm8k"]),
        "mmlu": lambda r: mmlu(r, TARGETS["mmlu"]),
        "arc_challenge": lambda r: arc(r, TARGETS["arc_challenge"], "ARC-Challenge", "arc_challenge"),
        "arc_easy": lambda r: arc(r, TARGETS["arc_easy"], "ARC-Easy", "arc_easy"),
        "squad": lambda r: squad(r, TARGETS["squad"]),
        "scienceqa": lambda r: scienceqa(r, TARGETS["scienceqa"]),
    }
    pool: list[dict] = []
    for name, fn in builders.items():
        try:
            items = fn(random.Random(f"{seed}-{name}"))
            print(f"{name}: {len(items)}", flush=True)
            pool += items
        except Exception as e:  # skip, log, continue
            print(f"WARNING: {name} failed to load: {type(e).__name__}: {e}", flush=True)

    out_dir = DATA / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "questions.jsonl", "w", encoding="utf-8") as f:
        for q in pool:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    rng = random.Random(seed)
    by_src: dict[str, list[str]] = defaultdict(list)
    for q in pool:
        by_src[q["source"]].append(q["qid"])
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    quick: list[str] = []
    total = len(pool)
    fr = cfg["splits"]
    for src, ids in sorted(by_src.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        n_tr, n_va = round(len(ids) * fr["train"]), round(len(ids) * fr["val"])
        splits["train"] += ids[:n_tr]
        splits["val"] += ids[n_tr:n_tr + n_va]
        splits["test"] += ids[n_tr + n_va:]
        # quick subset: proportional per source, and stratified across splits too
        k = round(cfg["quick_n"] * len(ids) / total)
        parts = [ids[:n_tr], ids[n_tr:n_tr + n_va], ids[n_tr + n_va:]]
        for p, frac in zip(parts, (fr["train"], fr["val"], fr["test"])):
            quick += p[:max(1, round(k * frac))]
    (out_dir / "splits.json").write_text(json.dumps(splits, indent=1), encoding="utf-8")
    (out_dir / "quick_ids.json").write_text(json.dumps(quick, indent=1), encoding="utf-8")
    print(f"pool={total} train={len(splits['train'])} val={len(splits['val'])} "
          f"test={len(splits['test'])} quick={len(quick)}")


if __name__ == "__main__":
    main()
