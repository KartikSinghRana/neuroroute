"""Cost model: latency (ms), GPU energy (J) and GFLOPs for a (config, token counts) pair.

Per ladder model: latency_ms = a + b*prompt_tokens + c*output_tokens (same form for energy), fit by
scripts/calibrate_cost.py on a sequential single-stream pass (or provisionally from sweep durations).
Node overheads (embedding, retrieval search, calculator, ASR, estimator) are measured separately.
"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import numpy as np

from neuroroute.config import ARTIFACTS, load_config

COST_PATH = ARTIFACTS / "costmodel.json"


@lru_cache(maxsize=1)
def load() -> dict[str, Any]:
    return json.loads(COST_PATH.read_text(encoding="utf-8"))


def reload() -> dict[str, Any]:
    load.cache_clear()
    return load()


def fit_linear(prompt: np.ndarray, output: np.ndarray, y: np.ndarray) -> list[float]:
    """Non-negative least squares-ish fit of y = a + b*prompt + c*output (clip negatives)."""
    X = np.column_stack([np.ones_like(prompt, dtype=float), prompt, output])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    if (coef < 0).any():  # refit without the negative terms
        keep = coef >= 0
        coef2, *_ = np.linalg.lstsq(X[:, keep], y, rcond=None)
        coef = np.zeros(3)
        coef[keep] = np.clip(coef2, 0, None)
    return [float(c) for c in coef]


def _lin(coef: list[float] | None, p: int, o: int) -> float | None:
    if coef is None:
        return None
    return coef[0] + coef[1] * p + coef[2] * o


def config_cost(config_id: str, prompt_tokens: int, output_tokens: int,
                cm: dict[str, Any] | None = None) -> dict[str, float | None]:
    """Estimated {latency_ms, energy_j, gflops} for one executed config."""
    cm = cm or load()
    cfg = load_config()
    spec = cfg["configs"][config_id]
    m = spec["model"]
    lat = _lin(cm["models"][m]["latency"], prompt_tokens, output_tokens)
    en = _lin(cm["models"][m].get("energy"), prompt_tokens, output_tokens) \
        if cm.get("energy_available") else None
    ov = cm.get("overhead_ms", {})
    oe = cm.get("overhead_j", {})
    for node in spec["graph"]:
        if node == "retrieve":
            lat += ov.get("embed", 0) + ov.get("retrieve", 0)
            if en is not None:
                en += oe.get("embed", 0)
        elif node == "calculator":
            lat += ov.get("calculator", 0)
    gflops = 2 * cfg["ladder"][m]["params_b"] * (prompt_tokens + output_tokens)
    return {"latency_ms": lat, "energy_j": en, "gflops": gflops}


def row_cost(row: dict[str, Any], cm: dict[str, Any] | None = None) -> dict[str, float | None]:
    t = row.get("tokens") or {}
    return config_cost(row["config_id"], int(t.get("prompt", 0)), int(t.get("output", 0)), cm)


def verify_cost(cm: dict[str, Any] | None = None) -> dict[str, float | None]:
    """Cost of one verifier call (medium model, ~prompt-sized input, 1-3 output tokens)."""
    cm = cm or load()
    lat = cm.get("overhead_ms", {}).get("verify", 0.0)
    en = cm.get("overhead_j", {}).get("verify") if cm.get("energy_available") else None
    tokens = cm.get("verify_tokens", 250)
    gflops = 2 * load_config()["ladder"]["medium"]["params_b"] * tokens
    return {"latency_ms": lat, "energy_j": en, "gflops": gflops}


def router_overhead(cm: dict[str, Any] | None = None) -> dict[str, float | None]:
    """Cost the router pays once per query (embedding + estimator inference)."""
    cm = cm or load()
    ov = cm.get("overhead_ms", {})
    lat = ov.get("embed", 0) + ov.get("estimator", 0)
    en = cm.get("overhead_j", {}).get("embed", 0) if cm.get("energy_available") else None
    return {"latency_ms": lat, "energy_j": en, "gflops": 0.0}
