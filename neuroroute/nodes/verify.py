"""Verifier node (P1): a second model judges an answer; score = P("yes") from logprobs.

Used only when calibrated confidence is borderline: q in [tau_accept - 0.1, tau_accept).
"""
from __future__ import annotations

import math

from neuroroute.backends.ollama import OllamaClient
from neuroroute.config import model_tag

PROMPT = ("Question:\n{question}\n\nProposed answer: {answer}\n\n"
          "Is this answer correct? Answer yes or no.")


async def verify(client: OllamaClient, question: str, answer: str, ladder_id: str = "medium",
                 image_b64: str | None = None) -> dict:
    user = {"role": "user", "content": PROMPT.format(question=question, answer=answer)}
    if image_b64:
        user["images"] = [image_b64]
    res = await client.chat(model_tag(ladder_id), [user], think=False,
                            options={"temperature": 0, "seed": 7, "num_predict": 3,
                                     "num_ctx": 4096}, top_logprobs=10)
    p_yes = p_no = 0.0
    if res.logprobs:
        first = res.logprobs[0]
        for tok, lp in first.top + [(first.token, first.logprob)]:
            t = tok.strip().lower()
            if t == "yes":
                p_yes = max(p_yes, math.exp(lp))
            elif t == "no":
                p_no = max(p_no, math.exp(lp))
    score = p_yes / (p_yes + p_no) if p_yes + p_no > 0 else 0.5
    return {"p_yes": score, "raw": res.content, "latency_ms": res.wall_ms,
            "energy_j": res.energy_j, "error": res.error}
