"""Execution: run one config's computation graph on a Query.

The sweep and the live engine both call `execute()`, so offline simulation and live behaviour share
one code path. Returns a JSON-serialisable result dict.
"""
from __future__ import annotations

import time
from typing import Any, Awaitable, Callable

from neuroroute import confidence
from neuroroute.backends.ollama import OllamaClient, TokenCallback, encode_image
from neuroroute.config import load_config
from neuroroute.nodes import calculator, llm, retrieve
from neuroroute.query import Query
from neuroroute.scoring import extract_answer, extract_expr, extract_letter

Emit = Callable[[str, dict[str, Any]], Awaitable[None]] | None


async def ensure_embedding(client: OllamaClient, q: Query) -> list[float]:
    if q.embedding is None:
        q.embedding = (await client.embed([retrieve.QUERY_PREFIX + q.text]))[0]
    return q.embedding


async def execute(client: OllamaClient, config_id: str, q: Query, *, emit: Emit = None,
                  on_token: TokenCallback | None = None, meter_energy: bool = True,
                  node_suffix: str = "") -> dict[str, Any]:
    spec = load_config()["configs"][config_id]
    out: dict[str, Any] = {"config_id": config_id, "nodes": {}, "error": None}

    async def node_event(node: str, status: str, data: dict[str, Any] | None = None) -> None:
        if emit:
            await emit("Execution", {"node": node + node_suffix, "status": status, **(data or {})})

    passages: list[dict[str, Any]] | None = None
    retr_top1 = None
    if "retrieve" in spec["graph"]:
        await node_event("retrieve", "start")
        t0 = time.perf_counter()
        await ensure_embedding(client, q)
        passages = retrieve.search(q.embedding, k=spec.get("k", 4))
        ms = (time.perf_counter() - t0) * 1000
        retr_top1 = passages[0]["score"] if passages else 0.0
        out["retrieval"] = {"ids": [p["id"] for p in passages],
                            "scores": [round(p["score"], 4) for p in passages],
                            "titles": [p.get("title", "") for p in passages]}
        out["nodes"]["retrieve"] = {"ms": ms}
        await node_event("retrieve", "done", {"ms": ms, "top": [
            {"title": p.get("title", ""), "score": round(p["score"], 3), "text": p["text"][:200]}
            for p in passages]})

    think = bool(spec.get("think", False))
    prompt = spec.get("prompt", "answer")
    img = encode_image(q.image_path) if q.image_path else None
    msgs = llm.build_messages(q.text, is_mcq=q.is_mcq, prompt=prompt, think=think,
                              passages=passages, image_b64=img)
    await node_event("llm", "start", {"model": spec["model"]})
    res = await llm.run(client, spec["model"], msgs, think=think, on_token=on_token,
                        meter_energy=meter_energy)
    out["raw"] = res.content
    out["thinking_chars"] = len(res.thinking)
    out["tokens"] = {"prompt": res.prompt_eval_count, "output": res.eval_count}
    out["ollama_ms"] = {"prompt_eval": round(res.prompt_eval_ms, 1), "eval": round(res.eval_ms, 1),
                        "load": round(res.load_ms, 1), "total": round(res.total_ms, 1)}
    out["nodes"]["llm"] = {"ms": res.wall_ms, "energy_j": res.energy_j,
                           "model": spec["model"], "tokens": out["tokens"]}
    out["truncated"] = res.truncated
    if res.error:
        out["error"] = res.error
        await node_event("llm", "error", {"error": res.error})
    else:
        await node_event("llm", "done", {"ms": res.wall_ms, "tokens": out["tokens"],
                                         "energy_j": res.energy_j})

    calc_ok = None
    if prompt == "expr":
        await node_event("calculator", "start")
        t0 = time.perf_counter()
        expr = extract_expr(res.content)
        value, calc_ok, cerr = calculator.run(expr)
        ms = (time.perf_counter() - t0) * 1000
        out["expr"], out["calc_error"] = expr, cerr
        out["nodes"]["calculator"] = {"ms": ms}
        answer = value
        await node_event("calculator", "done", {"ms": ms, "expr": expr, "value": value,
                                                "error": cerr})
    else:
        answer = extract_answer(res.content)
    letter = None
    if answer is not None and q.is_mcq:
        letter = extract_letter(answer, q.n_options)
        answer = letter
    format_ok = answer is not None and not res.error
    out["answer"] = answer
    out["format_ok"] = format_ok
    out["calc_ok"] = calc_ok
    out["features"] = confidence.features(
        None if res.error else res, format_ok=format_ok, is_mcq=q.is_mcq, n_options=q.n_options,
        calc_ok=calc_ok, retr_top1=retr_top1, chosen_letter=letter)
    out["latency_ms"] = sum(n["ms"] for n in out["nodes"].values())
    out["energy_j"] = res.energy_j
    return out
