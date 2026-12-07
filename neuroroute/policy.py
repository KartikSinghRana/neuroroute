"""Escalation/Termination policy: pure decision functions shared by the live engine and the
offline simulator (scripts/evaluate.py), so both behave identically.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from neuroroute.planner import choose_config

STRONGEST = "G_medium_think"
CASCADE_CHAIN = ["A_nano", "B_small", "E_medium", "G_medium_think"]


@dataclass
class PolicyParams:
    tau_route: float = 0.6
    tau_accept: float = 0.6
    max_escalations: int = 2
    use_estimator: bool = True      # False => cascade-only ablation (FrugalGPT-style chain)
    use_confidence: bool = True     # False => estimator-only ablation (no escalation)


def first_config(p: dict[str, float], cost: dict[str, float], pp: PolicyParams) -> str:
    if not pp.use_estimator:
        return CASCADE_CHAIN[0]
    return choose_config(p, cost, pp.tau_route)


def accept(q: float, pp: PolicyParams) -> bool:
    return (not pp.use_confidence) or q >= pp.tau_accept


def next_config(p: dict[str, float], cost: dict[str, float], tried: list[str],
                pp: PolicyParams) -> str | None:
    """Next config to escalate to, or None to terminate."""
    if not pp.use_estimator:
        for c in CASCADE_CHAIN:
            if c not in tried:
                return c
        return None
    if len(tried) - 1 >= pp.max_escalations:
        return None
    cur = tried[-1]
    pricier = [c for c in p if c not in tried and cost[c] > cost[cur]]
    ok = [c for c in pricier if p[c] >= pp.tau_route]
    if ok:
        return min(ok, key=lambda c: cost[c])
    return STRONGEST if STRONGEST not in tried else None


def final_index(qs: list[float]) -> int:
    """Highest-q executed answer; ties go to the later one."""
    best = 0
    for i, q in enumerate(qs):
        if q >= qs[best]:
            best = i
    return best


def simulate(p: dict[str, float], cost: dict[str, float],
             outcome: Callable[[str], tuple[float, bool, dict[str, float]]],
             pp: PolicyParams) -> dict:
    """Exact offline replay. `outcome(c)` -> (calibrated q, correct, cost dict of that execution)."""
    tried: list[str] = []
    qs: list[float] = []
    corr: list[bool] = []
    total = {"latency_ms": 0.0, "energy_j": 0.0, "gflops": 0.0}
    c: str | None = first_config(p, cost, pp)
    while c is not None:
        q, ok, cst = outcome(c)
        tried.append(c)
        qs.append(q)
        corr.append(ok)
        for k in total:
            v = cst.get(k)
            total[k] = None if (v is None or total[k] is None) else total[k] + v
        if accept(q, pp):
            break
        c = next_config(p, cost, tried, pp)
    i = final_index(qs)
    return {"path": tried, "answered_by": tried[i], "correct": corr[i], "q": qs[i],
            "escalations": len(tried) - 1, **total}
