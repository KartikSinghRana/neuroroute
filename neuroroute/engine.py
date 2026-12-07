"""NeuroRoute engine: orchestrates the six stages and emits trace events.

Input -> Complexity Estimator -> Model/Tool Graph Generation -> Execution -> Confidence Check
-> Escalation/Termination. Each event is {"stage", "t_ms", "data"}; the same events feed the SSE
stream, logs and scripts/live_check.py.
"""
from __future__ import annotations

import time
from typing import Any, Awaitable, Callable

from neuroroute import costmodel, planner, policy
from neuroroute.backends.ollama import OllamaClient
from neuroroute.config import load_config
from neuroroute.estimator.runtime import Router
from neuroroute.executor import ensure_embedding, execute
from neuroroute.query import Query, normalise_text
from neuroroute.telemetry import POWER_OK

STAGES = ["Input", "Complexity Estimator", "Model/Tool Graph Generation", "Execution",
          "Confidence Check", "Escalation/Termination"]
Sink = Callable[[dict[str, Any]], Awaitable[None]]
BASELINE = "G_medium_think"


def policy_params(name: str) -> policy.PolicyParams:
    cfg = load_config()["policy"]
    op = cfg.get("operating_points", {}).get(name) or {"tau_route": 0.6, "tau_accept": 0.6}
    return policy.PolicyParams(tau_route=op["tau_route"], tau_accept=op["tau_accept"],
                               max_escalations=cfg["max_escalations"],
                               use_verifier=bool(op.get("use_verifier",
                                                        cfg.get("verifier_enabled", False))))


class Engine:
    def __init__(self, client: OllamaClient | None = None, router: Router | None = None):
        self.client = client or OllamaClient(timeout_s=600)
        self.router = router or Router()

    async def run(self, text: str, *, image_path: str | None = None, audio_path: str | None = None,
                  mode: str = "adaptive", policy_name: str = "balanced",
                  sink: Sink | None = None, qid: str | None = None,
                  embedding: list[float] | None = None) -> dict[str, Any]:
        t_start = time.perf_counter()

        async def emit(stage: str, data: dict[str, Any]) -> None:
            if sink:
                await sink({"stage": stage, "t_ms": round((time.perf_counter() - t_start) * 1000, 1),
                            "data": data})

        # 1. Input
        q = Query(text=normalise_text(text or ""), image_path=image_path, audio_path=audio_path,
                  qid=qid, embedding=embedding)
        await emit("Input", {"status": "start", "modalities": q.modalities})
        asr_ms = 0.0
        if audio_path:
            from neuroroute.nodes import asr
            t0 = time.perf_counter()
            tr = asr.transcribe(audio_path)
            asr_ms = (time.perf_counter() - t0) * 1000
            q.transcript = tr
            q.text = normalise_text(f"{q.text}\n{tr}" if q.text else tr)
        if not q.text:
            raise ValueError("empty input: provide text or audio")
        await emit("Input", {"status": "done", "text": q.text, "modalities": q.modalities,
                             "transcript": q.transcript, "asr_ms": round(asr_ms, 1),
                             "is_mcq": q.is_mcq})

        # 2. Complexity Estimator
        t0 = time.perf_counter()
        await ensure_embedding(self.client, q)
        p = self.router.estimate(q)
        est_ms = (time.perf_counter() - t0) * 1000
        pp = policy_params(policy_name)
        if mode.startswith("fixed:"):
            pp.use_confidence = False
        cost = self.router.route_cost
        await emit("Complexity Estimator", {"p": p, "complexity": 1 - p["A_nano"],
                                            "tau_route": pp.tau_route, "ms": round(est_ms, 1),
                                            "route_cost_ms": cost})

        # 3. Model/Tool Graph Generation
        if mode.startswith("fixed:"):
            first = mode.split(":", 1)[1]
            reason = "fixed pipeline (no routing)"
        else:
            first = policy.first_config(p, cost, pp)
            reason = (f"cheapest config with p >= tau_route={pp.tau_route:.2f}"
                      if p[first] >= pp.tau_route else "no config clears tau_route: highest p")
        graph = planner.build_graph(first, q.modalities)
        await emit("Model/Tool Graph Generation", {"config": first, "graph": graph,
                                                   "reason": reason, "policy": policy_name})

        executed: list[dict[str, Any]] = []
        tried: list[str] = []
        c: str | None = first
        last_node = graph["nodes"][-1]["id"]
        while c is not None:
            step = len(tried)
            suffix = f"#{step}" if step else ""

            # 4. Execution
            async def node_emit(stage: str, data: dict[str, Any]) -> None:
                await emit(stage, {**data, "config": c, "step": step})

            async def on_token(kind: str, tok: str) -> None:
                await emit("Execution", {"token": tok, "kind": kind, "config": c, "step": step})

            await emit("Execution", {"status": "start", "config": c, "step": step})
            res = await execute(self.client, c, q, emit=node_emit, on_token=on_token,
                                node_suffix=suffix)
            est_cost = costmodel.row_cost(res)
            res["est_cost"] = est_cost
            tried.append(c)
            await emit("Execution", {"status": "done", "config": c, "step": step,
                                     "answer": res.get("answer"), "error": res.get("error"),
                                     "latency_ms": round(res["latency_ms"], 1),
                                     "energy_j": res.get("energy_j"), "tokens": res.get("tokens"),
                                     "gflops": est_cost["gflops"]})

            # 5. Confidence Check
            qv = self.router.calibrate(c, res["features"])
            res["q"] = qv
            executed.append(res)
            await emit("Confidence Check", {"config": c, "q": qv, "tau_accept": pp.tau_accept,
                                            "features": res["features"], "step": step})

            # 5b. Verifier (borderline confidence only)
            if not mode.startswith("fixed:") and policy.borderline(qv, pp):
                from neuroroute.backends.ollama import encode_image
                from neuroroute.nodes.verify import verify
                vnode = f"verify{suffix}"
                graph["nodes"].append({"id": vnode, "type": "verify", "config": c,
                                       "params": {"model": "medium"}})
                graph["edges"].append([last_node, vnode, "verify"])
                await emit("Confidence Check", {"config": c, "step": step, "verifier": "start",
                                                "node": vnode, "from": last_node})
                v = await verify(self.client, q.text, str(res.get("answer")),
                                 image_b64=encode_image(q.image_path) if q.image_path else None)
                res["verifier"] = v
                res["latency_ms"] += v["latency_ms"]
                if res.get("energy_j") is not None and v.get("energy_j") is not None:
                    res["energy_j"] += v["energy_j"]
                await emit("Confidence Check", {"config": c, "step": step, "verifier": "done",
                                                "node": vnode, "p_yes": v["p_yes"],
                                                "ms": v["latency_ms"]})
                if v["p_yes"] >= pp.verify_accept:
                    res["q"] = max(qv, pp.tau_accept)
                    await emit("Escalation/Termination", {
                        "decision": "terminate", "config": c,
                        "reason": f"verifier P(yes)={v['p_yes']:.2f} accepted borderline q={qv:.2f}"})
                    break

            # 6. Escalation/Termination
            if policy.accept(qv, pp) or mode.startswith("fixed:"):
                await emit("Escalation/Termination", {"decision": "terminate", "config": c,
                                                      "reason": "fixed pipeline" if pp.use_confidence
                                                      is False else f"q={qv:.2f} >= tau_accept"})
                break
            nxt = policy.next_config(p, cost, tried, pp)
            if nxt is None:
                await emit("Escalation/Termination", {"decision": "terminate", "config": c,
                                                      "reason": "escalation budget exhausted"})
                break
            sub = planner.extend_graph(graph, nxt, q.modalities, len(tried), last_node)
            link = [last_node, sub["nodes"][0]["id"]]
            last_node = sub["nodes"][-1]["id"]
            await emit("Escalation/Termination", {"decision": "escalate", "from": c, "to": nxt,
                                                  "reason": f"q={qv:.2f} < tau_accept={pp.tau_accept:.2f}",
                                                  "subgraph": sub, "link": link})
            c = nxt

        i = policy.final_index([r["q"] for r in executed])
        best = executed[i]
        total_wall = (time.perf_counter() - t_start) * 1000
        lat = sum(r["latency_ms"] for r in executed) + est_ms + asr_ms
        en = (sum(r["energy_j"] or 0 for r in executed) if POWER_OK else None)
        toks = sum((r.get("tokens") or {}).get("output", 0) for r in executed)
        gfl = sum(r["est_cost"]["gflops"] for r in executed)
        # fixed-G reference: cost model at this prompt size and G's mean train output length
        mt = self.router.mean_tokens.get(BASELINE, {})
        ptoks = (executed[0].get("tokens") or {}).get("prompt", 0)
        g_ref = costmodel.config_cost(BASELINE, ptoks, int(mt.get("output", 0)))
        final = {
            "answer": best.get("answer"), "answered_by": best["config_id"], "q": best["q"],
            "raw": best.get("raw"), "path": tried, "escalations": len(tried) - 1,
            "graph": graph, "p": p, "complexity": 1 - p["A_nano"],
            "cost": {"latency_ms": lat, "wall_ms": total_wall, "energy_j": en,
                     "output_tokens": toks, "gflops": gfl, "estimator_ms": est_ms, "asr_ms": asr_ms},
            "fixed_ref": {"config": BASELINE, **g_ref,
                          "note": "cost-model estimate at this prompt size with G's mean output length"},
            "per_config": [{k: r.get(k) for k in ("config_id", "answer", "q", "latency_ms",
                                                   "energy_j", "tokens", "error", "expr",
                                                   "retrieval")} for r in executed],
            "policy": policy_name, "mode": mode,
        }
        if g_ref["latency_ms"]:
            final["savings_vs_fixed"] = {
                "latency_pct": 100 * (1 - lat / g_ref["latency_ms"]),
                "energy_pct": (100 * (1 - en / g_ref["energy_j"])
                               if en is not None and g_ref.get("energy_j") else None),
                "gflops_pct": 100 * (1 - gfl / g_ref["gflops"]) if g_ref["gflops"] else None,
            }
        await emit("final", final)
        return final
