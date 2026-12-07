"""Model/Tool Graph Generation: config choice + DAG construction.

choose_config(): the cheapest config (by the cost model) with p[c] >= tau_route, else argmax p.
build_graph():   the computation DAG for a config, with perception nodes added from modalities.
"""
from __future__ import annotations

from typing import Any

from neuroroute.config import load_config


def choose_config(p: dict[str, float], cost: dict[str, float], tau_route: float,
                  exclude: set[str] | None = None) -> str:
    exclude = exclude or set()
    cands = [c for c in p if c not in exclude]
    ok = [c for c in cands if p[c] >= tau_route]
    if ok:
        return min(ok, key=lambda c: (cost[c], -p[c]))
    return max(cands, key=lambda c: (p[c], -cost[c]))


def build_graph(config_id: str, modalities: list[str], suffix: str = "") -> dict[str, Any]:
    """DAG JSON {"nodes":[{id,type,params}], "edges":[[from,to]]} for one config."""
    cfg = load_config()
    spec = cfg["configs"][config_id]
    tag = cfg["ladder"][spec["model"]]["tag"]
    nodes: list[dict[str, Any]] = []
    edges: list[list[str]] = []

    def add(node_id: str, typ: str, params: dict[str, Any]) -> str:
        nid = node_id + suffix
        nodes.append({"id": nid, "type": typ, "params": params, "config": config_id})
        if nodes[:-1]:
            edges.append([nodes[-2]["id"], nid])
        return nid

    if not suffix:
        add("input", "input", {"modalities": modalities})
        if "audio" in modalities:
            add("asr", "asr", {"model": cfg["asr"]["model"], "device": cfg["asr"]["device"]})
    if "retrieve" in spec["graph"]:
        add("retrieve", "retrieve", {"k": spec.get("k", 4), "embedder": cfg["embedder"]})
    llm_params = {"model": spec["model"], "tag": tag, "think": bool(spec.get("think", False)),
                  "prompt": spec.get("prompt", "answer"),
                  "image": "image" in modalities,
                  "num_predict": cfg["gen"]["think" if spec.get("think") else "default"]["num_predict"]}
    add("llm", "llm", llm_params)
    if "calculator" in spec["graph"]:
        add("calculator", "calculator", {"evaluator": "ast-whitelist"})
    return {"nodes": nodes, "edges": edges}


def extend_graph(graph: dict[str, Any], config_id: str, modalities: list[str], step: int,
                 from_node: str) -> dict[str, Any]:
    """Append an escalation sub-graph; the linking edge is flagged as an escalation."""
    sub = build_graph(config_id, modalities, suffix=f"#{step}")
    graph["nodes"] += sub["nodes"]
    graph["edges"].append([from_node, sub["nodes"][0]["id"], "escalate"])
    graph["edges"] += sub["edges"]
    return sub
