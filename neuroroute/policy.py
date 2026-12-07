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
    use_verifier: bool = False      # verify borderline answers with a second model
    verify_band: float = 0.1
    verify_accept: float = 0.5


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


def borderline(q: float, pp: PolicyParams) -> bool:
    """Run the verifier only when q is just below tau_accept."""
    return pp.use_verifier and pp.use_confidence and pp.tau_accept - pp.verify_band <= q < pp.tau_accept


def final_index(qs: list[float]) -> int:
    """Highest-q executed answer; ties go to the later one."""
    best = 0
    for i, q in enumerate(qs):
        if q >= qs[best]:
            best = i
    return best


def simulate(p: dict[str, float], cost: dict[str, float],
             outcome: Callable[[str], tuple[float, bool, dict[str, float]]],
             pp: PolicyParams,
             verify: Callable[[str], tuple[float, dict[str, float]]] | None = None) -> dict:
    """Exact offline replay. `outcome(c)` -> (calibrated q, correct, cost dict of that execution);
    `verify(c)` -> (P(yes) from the verifier, cost dict of the verifier call)."""
    tried: list[str] = []
    qs: list[float] = []
    corr: list[bool] = []
    total: dict[str, float | None] = {"latency_ms": 0.0, "energy_j": 0.0, "gflops": 0.0}
    verified = 0

    def add(cst: dict[str, float]) -> None:
        for k in total:
            v = cst.get(k)
            total[k] = None if (v is None or total[k] is None) else total[k] + v

    c: str | None = first_config(p, cost, pp)
    while c is not None:
        q, ok, cst = outcome(c)
        tried.append(c)
        qs.append(q)
        corr.append(ok)
        add(cst)
        if accept(q, pp):
            break
        if verify is not None and borderline(q, pp):
            p_yes, vcost = verify(c)
            verified += 1
            add(vcost)
            if p_yes >= pp.verify_accept:
                qs[-1] = max(q, pp.tau_accept)  # verified answer is accepted as final
                break
        c = next_config(p, cost, tried, pp)
    i = final_index(qs)
    return {"path": tried, "answered_by": tried[i], "correct": corr[i], "q": qs[i],
            "escalations": len(tried) - 1, "verified": verified, **total}
