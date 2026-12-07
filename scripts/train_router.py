"""Train the Complexity Estimator (per-config success probability) and the per-config confidence
calibrators from the sweep cache. Hyper-parameters / model family chosen on validation only.

Writes artifacts/estimator.joblib, artifacts/calibrators.joblib, results/router_train.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
from sklearn.metrics import brier_score_loss  # noqa: E402

from neuroroute import confidence, data  # noqa: E402
from neuroroute.config import RESULTS, config_ids  # noqa: E402
from neuroroute.estimator import model as M  # noqa: E402
from neuroroute.estimator.features import featurize  # noqa: E402


def build_matrices(rows: dict, qids: list[str], configs: list[str]):
    """X (questions x features), Y (questions x configs, nan if missing)."""
    qs = data.questions()
    keep = [q for q in qids if all((q, c) in rows and rows[(q, c)].get("error") is None
                                   for c in configs)]
    X = np.stack([featurize(data.to_query(qs[q])) for q in keep]) if keep else np.zeros((0, 1))
    Y = np.array([[float(rows[(q, c)]["correct"]) for c in configs] for q in keep])
    return keep, X, Y


def main() -> None:
    rows = data.load_sweep()
    configs = config_ids()
    sp = data.splits()
    tr_ids, Xtr, Ytr = build_matrices(rows, sp["train"], configs)
    va_ids, Xva, Yva = build_matrices(rows, sp["val"], configs)
    print(f"estimator data: train={len(tr_ids)} val={len(va_ids)} features={Xtr.shape[1]}")

    # --- Complexity Estimator: LR (C tuned on val) vs LightGBM, pick family by mean val Brier
    fam: dict[str, dict] = {"lr": {}, "lgbm": {}}
    for j, c in enumerate(configs):
        lr, b_lr = M.tune_lr(Xtr, Ytr[:, j], Xva, Yva[:, j])
        fam["lr"][c] = (lr, b_lr)
        gb = M.fit_lgbm(Xtr, Ytr[:, j])
        fam["lgbm"][c] = (gb, brier_score_loss(Yva[:, j], gb.predict(Xva)))
    mean_b = {k: float(np.mean([v[1] for v in d.values()])) for k, d in fam.items()}
    chosen = min(mean_b, key=mean_b.get)
    est = {c: fam[chosen][c][0] for c in configs}
    est_report = {"family_val_brier": mean_b, "chosen": chosen, "per_config": {}}
    for j, c in enumerate(configs):
        p = est[c].predict(Xva)
        est_report["per_config"][c] = {
            "val_brier": float(brier_score_loss(Yva[:, j], p)), "val_auc": M.auc(Yva[:, j], p),
            "C": est[c].C, "kind": est[c].kind, "train_pos_rate": float(Ytr[:, j].mean())}
    # routing cost per config = mean cost-model latency on train rows (used to order configs)
    from neuroroute.costmodel import row_cost
    route_cost, mean_tokens = {}, {}
    for c in configs:
        rs = [rows[(q, c)] for q in tr_ids]
        route_cost[c] = float(np.mean([row_cost(r)["latency_ms"] for r in rs]))
        mean_tokens[c] = {"prompt": float(np.mean([r["tokens"]["prompt"] for r in rs])),
                          "output": float(np.mean([r["tokens"]["output"] for r in rs]))}
    M.save({"configs": configs, "models": est, "family": chosen, "route_cost": route_cost,
            "mean_tokens": mean_tokens}, M.ESTIMATOR_PATH)
    print("route cost (ms):", {c: round(v) for c, v in route_cost.items()})
    print(f"estimator family: {chosen} (val Brier {mean_b})")

    # --- Confidence calibrators: per-config LR on confidence features
    cal, cal_report = {}, {}
    for c in configs:
        def fx(ids):
            ok = [q for q in ids if (q, c) in rows and rows[(q, c)].get("error") is None]
            X = np.stack([confidence.vector(rows[(q, c)]["features"]) for q in ok]) if ok \
                else np.zeros((0, len(confidence.FEATURES)))
            y = np.array([float(rows[(q, c)]["correct"]) for q in ok])
            return X, y
        Xc, yc = fx(sp["train"])
        Xv, yv = fx(sp["val"])
        m, b = M.tune_lr(Xc, yc, Xv, yv)
        cal[c] = m
        pv = m.predict(Xv) if len(Xv) else np.array([])
        cal_report[c] = {"val_brier": b, "val_auc": M.auc(yv, pv) if len(yv) else None,
                         "val_ece": M.ece(yv, pv) if len(yv) else None, "C": m.C, "kind": m.kind}
    M.save({"configs": configs, "models": cal, "features": confidence.FEATURES}, M.CALIBRATOR_PATH)

    RESULTS.mkdir(exist_ok=True)
    rep = {"n_train": len(tr_ids), "n_val": len(va_ids), "estimator": est_report,
           "calibrators": cal_report}
    (RESULTS / "router_train.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    for c in configs:
        e, k = est_report["per_config"][c], cal_report[c]
        print(f"{c:16s} est AUC={e['val_auc'] if e['val_auc'] is None else round(e['val_auc'], 3)}"
              f"  cal AUC={k['val_auc'] if k['val_auc'] is None else round(k['val_auc'], 3)}"
              f"  cal ECE={k['val_ece'] if k['val_ece'] is None else round(k['val_ece'], 3)}")


if __name__ == "__main__":
    main()
