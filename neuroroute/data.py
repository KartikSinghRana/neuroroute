"""Benchmark data access: questions, splits, cached embeddings, and the sweep cache."""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Iterator

import numpy as np

from neuroroute.config import DATA, ROOT, RUNS
from neuroroute.query import Query

PROCESSED = DATA / "processed"
SWEEP_PATH = RUNS / "sweep.jsonl"


@lru_cache(maxsize=1)
def questions() -> dict[str, dict[str, Any]]:
    with open(PROCESSED / "questions.jsonl", encoding="utf-8") as f:
        return {q["qid"]: q for q in (json.loads(line) for line in f)}


@lru_cache(maxsize=1)
def splits() -> dict[str, list[str]]:
    return json.loads((PROCESSED / "splits.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def split_of() -> dict[str, str]:
    return {qid: s for s, ids in splits().items() for qid in ids}


@lru_cache(maxsize=1)
def quick_ids() -> list[str]:
    return json.loads((PROCESSED / "quick_ids.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def question_embeddings() -> dict[str, np.ndarray]:
    z = np.load(DATA / "index" / "questions.npz")
    return {str(q): e for q, e in zip(z["qids"], z["emb"])}


def to_query(q: dict[str, Any]) -> Query:
    emb = question_embeddings().get(q["qid"])
    img = str(ROOT / q["image"]) if q.get("image") else None
    return Query(text=q["question"], image_path=img, qid=q["qid"],
                 embedding=None if emb is None else emb.tolist())


def iter_sweep(path=SWEEP_PATH) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue  # partially-written last line after a crash


def load_sweep(path=SWEEP_PATH) -> dict[tuple[str, str], dict[str, Any]]:
    """Latest row per (qid, config_id); successful rows win over error rows."""
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for r in iter_sweep(path):
        k = (r["qid"], r["config_id"])
        if k in rows and rows[k].get("error") is None and r.get("error") is not None:
            continue
        rows[k] = r
    return rows
