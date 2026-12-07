"""Offline-exact evaluation of routing policies from the sweep cache.

Every config's outcome, calibrated confidence and cost is known for every question, so any policy
can be replayed exactly. Thresholds are selected on VALIDATION; TEST is used only for reporting.

Outputs (results/): metrics.json, baselines.csv, ablations.csv, per_source.csv, escalations.json,
policy_grid_val.json, pareto.png, pareto_energy.png (if energy), reliability.png, routing_mix.png.
Also writes the chosen operating points into config/neuroroute.yaml.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

from neuroroute import costmodel, data, plots  # noqa: E402
from neuroroute.config import RESULTS, config_ids, load_config, save_config  # noqa: E402
from neuroroute.estimator import model as M  # noqa: E402
from neuroroute.estimator.runtime import Router  # noqa: E402
from neuroroute.evalsim import build_table, load_verify  # noqa: E402
from neuroroute.policy import PolicyParams, simulate  # noqa: E402

GRID = [round(0.30 + 0.05 * i, 2) for i in range(14)]  # 0.30 .. 0.95
KEYS = ("latency_ms", "energy_j", "gflops")
HEADLINE_REF = "G_medium_think"
EMEDIUM = "E_medium"


def agg(results: list[dict], overhead: dict | None = None) -> dict:
    n = len(results)
    out = {"n": n, "accuracy": sum(r["correct"] for r in results) / n if n else 0.0}
    for k in KEYS:
        vals = [r.get(k) for r in results]
        if any(v is None for v in vals):
            out[k] = None
        else:
            extra = (overhead or {}).get(k) or 0.0
            out[k] = float(np.mean(vals)) + extra
    return out


VCOST: dict = {}


def run_policy(table: list[dict], pp: PolicyParams, route_cost: dict, overhead: dict):
    res = []
    for t in table:
        def outcome(c, t=t):
            return t["q"][c], t["correct"][c], t["cost"][c]

        def verify(c, t=t):
            return t["verify"][c], VCOST
        r = simulate(t["p"], route_cost, outcome, pp, verify if pp.use_verifier else None)
        r["qid"], r["source"] = t["qid"], t["source"]
        res.append(r)
    return agg(res, overhead), res


def fixed(table: list[dict], c: str) -> dict:
    return agg([{"correct": t["correct"][c], **t["cost"][c]} for t in table])


def oracle(table: list[dict]) -> dict:
    res = []
    for t in table:
        ok = [c for c in t["cost"] if t["correct"][c]]
        cheapest = min(t["cost"], key=lambda c: t["cost"][c]["latency_ms"])
        c = min(ok, key=lambda c: t["cost"][c]["latency_ms"]) if ok else cheapest
        res.append({"correct": bool(ok), **t["cost"][c]})
    return agg(res)


def random_router(table: list[dict], target_ms: float) -> dict:
    """Cost-matched random router: pi_c ∝ exp(-lam * cost_c), lam solved so E[cost] = target."""
    configs = list(table[0]["cost"])
    fx = {c: fixed(table, c) for c in configs}
    lat = np.array([fx[c]["latency_ms"] for c in configs])

    def pi(lam):
        z = -lam * (lat - lat.min()) / lat.std()
        w = np.exp(z - z.max())
        return w / w.sum()
    lo, hi = -50.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if (pi(mid) * lat).sum() > target_ms:
            lo = mid
        else:
            hi = mid
    w = pi((lo + hi) / 2)
    out = {"n": len(table), "mixture": {c: round(float(x), 4) for c, x in zip(configs, w)}}
    out["accuracy"] = float(sum(wi * fx[c]["accuracy"] for wi, c in zip(w, configs)))
    for k in KEYS:
        vals = [fx[c][k] for c in configs]
        out[k] = None if any(v is None for v in vals) else float(sum(wi * v for wi, v in zip(w, vals)))
    return out


def pareto_front(points: list[dict]) -> list[dict]:
    pts = sorted(points, key=lambda p: (p["latency_ms"], -p["accuracy"]))
    front, best = [], -1.0
    for p in pts:
        if p["accuracy"] > best + 1e-12:
            front.append(p)
            best = p["accuracy"]
    return front


def select(points: list[dict], criterion: str, acc_floor: float | None = None) -> tuple[dict, bool]:
    """Pick an operating point on validation. Returns (point, criterion_met)."""
    if criterion in ("eco", "balanced"):
        ok = [p for p in points if p["accuracy"] >= acc_floor - 1e-9]
        if ok:
            return min(ok, key=lambda p: (p["latency_ms"], -p["accuracy"])), True
    best = max(points, key=lambda p: (p["accuracy"], -p["latency_ms"]))
    return best, criterion == "max-acc"


def grid_points(table, route_cost, overhead, mode: str, verifier_options=(False,)) -> list[dict]:
    """Policy grid. mode: full (verifier per `verifier_options`) | full_noverify | full_verify |
    estimator_only | cascade."""
    pts = []
    if mode == "full":
        combos = [(r, a, v) for r in GRID for a in GRID for v in verifier_options]
    elif mode == "full_noverify":
        combos = [(r, a, False) for r in GRID for a in GRID]
    elif mode == "full_verify":
        combos = [(r, a, True) for r in GRID for a in GRID]
    elif mode == "estimator_only":
        combos = [(r, 1.0, False) for r in GRID]
    else:  # cascade
        combos = [(0.5, a, False) for a in GRID]
    for tr, ta, v in combos:
        pt = {"tau_route": tr, "tau_accept": ta, "mode": mode, "use_verifier": v}
        a, _ = run_policy(table, params_of(pt), route_cost, overhead)
        pts.append({**a, **pt})
    return pts


def params_of(pt: dict) -> PolicyParams:
    m = pt["mode"]
    return PolicyParams(tau_route=pt["tau_route"], tau_accept=pt["tau_accept"],
                        max_escalations=load_config()["policy"]["max_escalations"],
                        use_estimator=m != "cascade", use_confidence=m != "estimator_only",
                        use_verifier=bool(pt.get("use_verifier", False)))


def pct(x):
    return None if x is None else round(100 * x, 1)


def main() -> None:
    cfg = load_config()
    configs = config_ids()
    rows = data.load_sweep()
    router = Router()
    cm = costmodel.load()
    overhead = costmodel.router_overhead(cm)
    route_cost = router.route_cost
    vmap = load_verify()
    VCOST.update(costmodel.verify_cost(cm))
    vopts = (False, True) if vmap else (False,)
    val = build_table("val", rows, router, cm, vmap)
    test = build_table("test", rows, router, cm, vmap)
    n_split = {s: len(v) for s, v in data.splits().items()}
    preliminary = len(test) < 0.9 * n_split["test"]
    print(f"val={len(val)}/{n_split['val']} test={len(test)}/{n_split['test']} "
          f"preliminary={preliminary}")

    # ---- validation: baselines and policy grids
    fixed_val = {c: fixed(val, c) for c in configs}
    best_fixed_val = max(v["accuracy"] for v in fixed_val.values())
    abl_modes = ["estimator_only", "cascade", "full_noverify"] + (["full_verify"] if vmap else [])
    grids = {m: grid_points(val, route_cost, overhead, m, vopts) for m in ["full"] + abl_modes}
    ops = {}
    crit = {"eco": fixed_val[EMEDIUM]["accuracy"], "balanced": best_fixed_val - 0.01,
            "max-acc": None}
    for name, floor in crit.items():
        pt, met = select(grids["full"], name, floor)
        ops[name] = {"tau_route": pt["tau_route"], "tau_accept": pt["tau_accept"],
                     "use_verifier": pt["use_verifier"],
                     "criterion_met_on_val": met, "val": {k: pt[k] for k in ("accuracy", *KEYS)}}
    abl_pts = {}
    for m in abl_modes:
        pt, met = select(grids[m], "balanced", crit["balanced"])
        abl_pts[m] = (pt, met)

    # ---- test: report
    fixed_test = {c: fixed(test, c) for c in configs}
    op_test, op_res = {}, {}
    for name, op in ops.items():
        a, res = run_policy(test, params_of({**op, "mode": "full"}), route_cost, overhead)
        a["verified_rate"] = float(np.mean([r["verified"] > 0 for r in res]))
        op_test[name], op_res[name] = a, res
    abl_test = {}
    for m, (pt, met) in abl_pts.items():
        a, res = run_policy(test, params_of(pt), route_cost, overhead)
        abl_test[m] = {**a, "tau_route": pt["tau_route"] if m != "cascade" else None,
                       "tau_accept": pt["tau_accept"] if m != "estimator_only" else None,
                       "criterion_met_on_val": met,
                       "escalation_rate": float(np.mean([r["escalations"] > 0 for r in res]))}
    bal = op_test["balanced"]
    rnd = random_router(test, bal["latency_ms"])
    orc = oracle(test)
    test_grids = {m: grid_points(test, route_cost, overhead, m, vopts)
                  for m in ("full", "estimator_only", "cascade")}

    ref = fixed_test[HEADLINE_REF]
    z = bal["latency_ms"] / ref["latency_ms"]
    w = (bal["energy_j"] / ref["energy_j"]) if bal.get("energy_j") and ref.get("energy_j") else None
    headline = (f"At the balanced point NeuroRoute reaches {100 * bal['accuracy']:.1f}% accuracy "
                f"(fixed {HEADLINE_REF}: {100 * ref['accuracy']:.1f}%) using {100 * z:.1f}% of its "
                f"latency and " + (f"{100 * w:.1f}% of its energy." if w is not None
                                   else "N/A of its energy (energy not measured)."))
    # second, stricter comparison: the best fixed config (chosen on validation, reported on test)
    best_c = max(fixed_val, key=lambda c: (fixed_val[c]["accuracy"], -fixed_val[c]["latency_ms"]))
    bref = fixed_test[best_c]
    mx = op_test["max-acc"]
    headline_best = (
        f"Against the strongest fixed pipeline ({best_c}, chosen on validation: "
        f"{100 * bref['accuracy']:.1f}% on test), NeuroRoute balanced reaches "
        f"{100 * bal['accuracy']:.1f}% at {100 * bal['latency_ms'] / bref['latency_ms']:.0f}% of its "
        f"latency, and max-acc reaches {100 * mx['accuracy']:.1f}% at "
        f"{100 * mx['latency_ms'] / bref['latency_ms']:.0f}% of its latency.")
    if preliminary:
        headline = "PRELIMINARY (quick subset): " + headline
    print(headline)
    print(headline_best)

    # estimator / calibrator quality on test
    est_q, cal_q = {}, {}
    for c in configs:
        y = np.array([t["correct"][c] for t in test], dtype=float)
        p = np.array([t["p"][c] for t in test])
        qq = np.array([t["q"][c] for t in test])
        est_q[c] = {"auc": M.auc(y, p), "brier": float(np.mean((p - y) ** 2))}
        cal_q[c] = {"auc": M.auc(y, qq), "ece": M.ece(y, qq), "brier": float(np.mean((qq - y) ** 2))}

    # escalation analysis (balanced, test)
    res_b = op_res["balanced"]
    esc = [r for r in res_b if r["escalations"] > 0]
    escal = {
        "policy": "balanced", "n": len(res_b), "escalation_rate": len(esc) / len(res_b),
        "acc_escalated": float(np.mean([r["correct"] for r in esc])) if esc else None,
        "acc_not_escalated": float(np.mean([r["correct"] for r in res_b if not r["escalations"]])),
        "first_config_counts": dict(Counter(r["path"][0] for r in res_b)),
        "answered_by_counts": dict(Counter(r["answered_by"] for r in res_b)),
        "path_counts": dict(Counter(" > ".join(r["path"]) for r in res_b).most_common(15)),
        "examples": [{"qid": r["qid"], "source": r["source"], "path": r["path"],
                      "answered_by": r["answered_by"], "correct": r["correct"],
                      "question": data.questions()[r["qid"]]["question"][:300]}
                     for r in esc[:40]],
    }

    # ---- write results
    RESULTS.mkdir(exist_ok=True)
    metrics = {
        "preliminary": preliminary, "n": {"val": len(val), "test": len(test), "splits": n_split},
        "cost_model": cm.get("source"), "energy_available": bool(cm.get("energy_available")),
        "router_overhead": overhead,
        "baselines": fixed_test, "baselines_val": fixed_val, "oracle": orc,
        "random_router": rnd,
        "operating_points": {k: {**ops[k], "test": op_test[k]} for k in ops},
        "ablations": abl_test, "estimator_test": est_q, "calibrators_test": cal_q,
        "headline": headline, "headline_best_fixed": headline_best, "best_fixed_val": best_c,
        "headline_numbers": {"acc": bal["accuracy"], "ref_acc": ref["accuracy"],
                             "latency_frac": z, "energy_frac": w, "ref": HEADLINE_REF},
        "pareto_test": {m: pareto_front(p) for m, p in test_grids.items()},
        "escalation_summary": {k: escal[k] for k in ("escalation_rate", "acc_escalated",
                                                     "acc_not_escalated", "answered_by_counts")},
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (RESULTS / "escalations.json").write_text(json.dumps(escal, indent=2, ensure_ascii=False),
                                              encoding="utf-8")
    (RESULTS / "policy_grid_val.json").write_text(json.dumps(grids, indent=1), encoding="utf-8")

    def wcsv(name, header, rws):
        with open(RESULTS / name, "w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(header)
            wr.writerows(rws)

    def fmt(v, d=1):
        return "" if v is None else round(v, d)
    hdr = ["policy", "accuracy_pct", "latency_ms", "energy_j", "gflops"]
    brow = [[c, pct(v["accuracy"]), fmt(v["latency_ms"]), fmt(v["energy_j"]), fmt(v["gflops"])]
            for c, v in fixed_test.items()]
    brow.append(["random (cost-matched to balanced)", pct(rnd["accuracy"]), fmt(rnd["latency_ms"]),
                 fmt(rnd["energy_j"]), fmt(rnd["gflops"])])
    brow.append(["oracle (cheapest correct)", pct(orc["accuracy"]), fmt(orc["latency_ms"]),
                 fmt(orc["energy_j"]), fmt(orc["gflops"])])
    for k, v in op_test.items():
        brow.append([f"NeuroRoute {k}", pct(v["accuracy"]), fmt(v["latency_ms"]),
                     fmt(v["energy_j"]), fmt(v["gflops"])])
    wcsv("baselines.csv", hdr, brow)
    names = {"estimator_only": "(1) estimator only", "cascade": "(2) cascade only (FrugalGPT-style)",
             "full_noverify": "(3) full NeuroRoute (estimator + confidence escalation)",
             "full_verify": "(4) full NeuroRoute + borderline verifier"}
    wcsv("ablations.csv", ["variant", "accuracy_pct", "latency_ms", "energy_j", "escalation_rate_pct",
                           "tau_route", "tau_accept", "criterion_met_on_val"],
         [[names[m], pct(v["accuracy"]), fmt(v["latency_ms"]), fmt(v["energy_j"]),
           pct(v["escalation_rate"]), v["tau_route"], v["tau_accept"], v["criterion_met_on_val"]]
          for m, v in abl_test.items()])
    srcs = sorted({t["source"] for t in test})
    ps_rows = []
    for s in srcs:
        sub = [t for t in test if t["source"] == s]
        rb = [r for r in res_b if r["source"] == s]
        row = [s, len(sub)] + [pct(fixed(sub, c)["accuracy"]) for c in configs]
        row += [pct(np.mean([r["correct"] for r in rb])), fmt(np.mean([r["latency_ms"] for r in rb]))]
        row += [fmt(fixed(sub, HEADLINE_REF)["latency_ms"])]
        ps_rows.append(row)
    wcsv("per_source.csv", ["source", "n"] + [f"{c}_acc" for c in configs] +
         ["neuroroute_balanced_acc", "neuroroute_balanced_latency_ms", f"{HEADLINE_REF}_latency_ms"],
         ps_rows)

    # ---- plots
    plots.pareto(metrics, test_grids, RESULTS / "pareto.png", key="latency_ms")
    if metrics["energy_available"]:
        plots.pareto(metrics, test_grids, RESULTS / "pareto_energy.png", key="energy_j")
    rel_q = [(t["q"][c], t["correct"][c]) for t in test for c in configs]
    rel_p = [(t["p"][c], t["correct"][c]) for t in test for c in configs]
    plots.reliability(rel_q, rel_p, RESULTS / "reliability.png")
    mix = defaultdict(Counter)
    for r in res_b:
        mix[r["source"]][r["answered_by"]] += 1
    plots.routing_mix(mix, configs, RESULTS / "routing_mix.png")

    # ---- save operating points (selected on validation) into the config
    cfg["policy"]["operating_points"] = {k: {"tau_route": v["tau_route"],
                                             "tau_accept": v["tau_accept"],
                                             "use_verifier": v["use_verifier"]}
                                         for k, v in ops.items()}
    save_config(cfg)
    for k, v in op_test.items():
        print(f"{k:9s} tau=({ops[k]['tau_route']}, {ops[k]['tau_accept']}) test acc "
              f"{100 * v['accuracy']:.1f}% lat {v['latency_ms']:.0f} ms")
    for c, v in fixed_test.items():
        print(f"  fixed {c:16s} acc {100 * v['accuracy']:.1f}% lat {v['latency_ms']:.0f} ms")
    print(f"  oracle acc {100 * orc['accuracy']:.1f}% | random acc {100 * rnd['accuracy']:.1f}%")


if __name__ == "__main__":
    main()
