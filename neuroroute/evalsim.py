"""Per-question replay table for the offline simulator: p[c], calibrated q[c], correct[c], cost[c]."""
from __future__ import annotations

import numpy as np

from neuroroute import costmodel, data
from neuroroute.config import config_ids
from neuroroute.estimator.features import featurize
from neuroroute.estimator.runtime import Router


def build_table(split: str, rows: dict, router: Router, cm: dict) -> list[dict]:
    configs = config_ids()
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
        })
    return table
