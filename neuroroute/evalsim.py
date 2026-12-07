"""Per-question replay table for the offline simulator: p[c], calibrated q[c], correct[c], cost[c]."""
from __future__ import annotations

import json

import numpy as np

from neuroroute import costmodel, data
from neuroroute.config import RUNS, config_ids
from neuroroute.estimator.features import featurize
from neuroroute.estimator.runtime import Router


def load_verify() -> dict[tuple[str, str], float]:
    """(qid, config) -> verifier P(yes) from runs/verify.jsonl (empty if not run)."""
    path = RUNS / "verify.jsonl"
    out: dict[tuple[str, str], float] = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("error") is None:
                    out[(r["qid"], r["config_id"])] = float(r["p_yes"])
    return out


def build_table(split: str, rows: dict, router: Router, cm: dict,
                vmap: dict[tuple[str, str], float] | None = None) -> list[dict]:
    configs = config_ids()
    vmap = vmap or {}
    qs = data.questions()
    ids = [q for q in data.splits()[split]
           if all((q, c) in rows and rows[(q, c)].get("error") is None for c in configs)]
    if not ids:
        return []
    X = np.stack([featurize(data.to_query(qs[q])) for q in ids])
    P = router.estimate_matrix(X)
    table = []
    for i, qid in enumerate(ids):
        rs = {c: rows[(qid, c)] for c in configs}
        table.append({
            "qid": qid, "source": qs[qid]["source"],
            "p": {c: float(P[c][i]) for c in configs},
            "q": {c: router.calibrate(c, rs[c]["features"]) for c in configs},
            "correct": {c: bool(rs[c]["correct"]) for c in configs},
            "cost": {c: costmodel.row_cost(rs[c], cm) for c in configs},
            # no parseable answer => nothing to verify => verifier rejects
            "verify": {c: vmap.get((qid, c), 0.0) for c in configs},
        })
    return table
