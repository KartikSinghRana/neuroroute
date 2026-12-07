"""Retrieval node: cosine similarity over a NumPy embedding matrix (data/index/)."""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import numpy as np

from neuroroute.config import DATA

INDEX_DIR = DATA / "index"
QUERY_PREFIX = "search_query: "
DOC_PREFIX = "search_document: "


@lru_cache(maxsize=1)
def load_index() -> tuple[np.ndarray, list[dict[str, Any]]]:
    emb = np.load(INDEX_DIR / "emb.npy")
    with open(INDEX_DIR / "passages.jsonl", encoding="utf-8") as f:
        passages = [json.loads(line) for line in f]
    return emb, passages


def normalise(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def search(query_emb: list[float] | np.ndarray, k: int = 4) -> list[dict[str, Any]]:
    """Top-k passages: [{id, title, text, score}]."""
    emb, passages = load_index()
    q = normalise(np.asarray(query_emb, dtype=np.float32))
    scores = emb @ q
    top = np.argsort(-scores)[:k]
    return [{**passages[i], "score": float(scores[i])} for i in top]
