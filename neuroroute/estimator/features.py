"""Complexity Estimator input features: question embedding + cheap handcrafted features.

Never uses dataset name or source.
"""
from __future__ import annotations

import math
import re

import numpy as np

from neuroroute.query import Query

QWORDS = ["what", "which", "who", "when", "where", "why", "how many", "how much", "how"]
MATH_KW = re.compile(
    r"\b(total|sum|how many|how much|percent|percentage|each|per|times|twice|half|cost|costs|"
    r"price|average|profit|remaining|left|more than|less than|ratio|rate|minutes|hours|dollars)\b|\$",
    re.IGNORECASE)
NUM = re.compile(r"\d+(?:[.,]\d+)?")

HANDCRAFTED = (["log_chars", "log_words", "n_digits", "n_numbers", "has_options", "n_options",
                "has_image", "has_audio", "math_kw", "n_math_kw"]
               + [f"qw_{w.replace(' ', '_')}" for w in QWORDS] + ["qw_other"])


def handcrafted(q: Query) -> np.ndarray:
    text = q.text
    stem = text.split("\nOptions:")[0]
    low = stem.lower()
    f = {
        "log_chars": math.log1p(len(text)),
        "log_words": math.log1p(len(text.split())),
        "n_digits": min(sum(ch.isdigit() for ch in stem), 60) / 10,
        "n_numbers": min(len(NUM.findall(stem)), 20) / 4,
        "has_options": float(q.is_mcq),
        "n_options": float(len(q.options)),
        "has_image": float(bool(q.image_path)),
        "has_audio": float(bool(q.audio_path)),
        "math_kw": float(bool(MATH_KW.search(stem))),
        "n_math_kw": min(len(MATH_KW.findall(stem)), 10) / 3,
    }
    # question word: first one found in the final sentence of the stem
    last = re.split(r"(?<=[.!?])\s+", stem.strip())[-1].lower() if stem.strip() else ""
    hit = None
    for w in QWORDS:
        if re.search(rf"\b{w}\b", last) or re.search(rf"\b{w}\b", low[:40]):
            hit = w
            break
    for w in QWORDS:
        f[f"qw_{w.replace(' ', '_')}"] = float(hit == w)
    f["qw_other"] = float(hit is None)
    return np.array([f[k] for k in HANDCRAFTED], dtype=np.float64)


def featurize(q: Query) -> np.ndarray:
    """[handcrafted | embedding]. Requires q.embedding."""
    if q.embedding is None:
        raise ValueError("query embedding missing")
    e = np.asarray(q.embedding, dtype=np.float64)
    e = e / max(np.linalg.norm(e), 1e-12)
    return np.concatenate([handcrafted(q), e])
