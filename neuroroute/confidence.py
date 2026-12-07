"""Confidence Check features from token logprobs, plus per-config calibrators.

Features come from the tokens of the final `ANSWER:` / `EXPR:` span, the whole output, the MCQ
letter distribution (top_logprobs), tool success and retrieval similarity.
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from neuroroute.backends.ollama import ChatResult, TokenLP

FEATURES = [
    "ans_lp_mean", "ans_lp_min", "ans_lp_first", "ans_entropy",
    "mcq_p", "mcq_margin", "out_lp_mean", "out_len_log", "truncated", "format_ok",
    "calc_ok", "retr_top1",
]
LP_FLOOR = -15.0
_MARK_RE = re.compile(r"\b(ans(?:wer)?|expr(?:ession)?)\s*[*_]*\s*[:：]", re.IGNORECASE)
LETTERS = "ABCDEFGHIJ"


def _entropy(t: TokenLP) -> float:
    """Entropy proxy from top-k logprobs; leftover mass treated as one extra bucket."""
    ps = [math.exp(lp) for _, lp in t.top] or [math.exp(t.logprob)]
    rest = max(0.0, 1.0 - sum(ps))
    return -sum(p * math.log(p) for p in ps + [rest] if p > 1e-12)


def answer_span(tokens: list[TokenLP]) -> list[TokenLP]:
    """Tokens after the last ANSWER:/EXPR: marker up to the end of that line."""
    if not tokens:
        return []
    text = ""
    starts = []
    for t in tokens:
        starts.append(len(text))
        text += t.token
    marks = list(_MARK_RE.finditer(text))
    if not marks:
        return []
    begin = marks[-1].end()
    nl = text.find("\n", begin)
    end = nl if nl != -1 else len(text)
    span = [t for t, s in zip(tokens, starts) if s + len(t.token) > begin and s < end]
    return [t for t in span if t.token.strip() and t.token.strip() not in "*`"] or span


def _letter_probs(t: TokenLP, n_options: int) -> dict[str, float]:
    probs: dict[str, float] = {}
    valid = LETTERS[:n_options]
    for tok, lp in t.top + [(t.token, t.logprob)]:
        k = tok.strip().strip("(").upper()
        if len(k) == 1 and k in valid:
            probs[k] = max(probs.get(k, 0.0), math.exp(lp))
    return probs


def features(res: ChatResult | None, *, format_ok: bool, is_mcq: bool, n_options: int = 4,
             calc_ok: bool | None = None, retr_top1: float | None = None,
             chosen_letter: str | None = None) -> dict[str, float]:
    f = dict.fromkeys(FEATURES, 0.0)
    f["format_ok"] = float(format_ok)
    f["calc_ok"] = float(bool(calc_ok)) if calc_ok is not None else 1.0
    f["retr_top1"] = float(retr_top1) if retr_top1 is not None else 0.0
    if res is None or not res.logprobs:
        f.update(ans_lp_mean=LP_FLOOR, ans_lp_min=LP_FLOOR, ans_lp_first=LP_FLOOR,
                 out_lp_mean=LP_FLOOR, ans_entropy=2.0)
        if res is not None:
            f["out_len_log"] = math.log1p(res.eval_count)
            f["truncated"] = float(res.truncated)
        return f
    toks = res.logprobs
    f["out_lp_mean"] = max(LP_FLOOR, float(np.mean([t.logprob for t in toks])))
    f["out_len_log"] = math.log1p(res.eval_count or len(toks))
    f["truncated"] = float(res.truncated)
    span = answer_span(toks) if format_ok else []
    if span:
        lps = [max(LP_FLOOR, t.logprob) for t in span]
        f["ans_lp_mean"] = float(np.mean(lps))
        f["ans_lp_min"] = float(min(lps))
        f["ans_lp_first"] = lps[0]
        f["ans_entropy"] = float(np.mean([_entropy(t) for t in span]))
        if is_mcq:
            # first span token that is a letter
            for t in span:
                probs = _letter_probs(t, n_options)
                if probs:
                    ch = chosen_letter if chosen_letter in probs else max(probs, key=probs.get)
                    p = probs[ch]
                    others = sorted((v for k, v in probs.items() if k != ch), reverse=True)
                    f["mcq_p"] = p
                    f["mcq_margin"] = p - (others[0] if others else 0.0)
                    break
    else:
        f.update(ans_lp_mean=LP_FLOOR, ans_lp_min=LP_FLOOR, ans_lp_first=LP_FLOOR, ans_entropy=2.0)
    return f


def vector(feat: dict[str, Any]) -> np.ndarray:
    return np.array([float(feat.get(k, 0.0)) for k in FEATURES], dtype=np.float64)
