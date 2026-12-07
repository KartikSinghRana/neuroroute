"""Sanity check: run the REAL engine end-to-end on N test questions and compare with the offline
simulator's prediction for the same questions (accuracy, chosen first config, path, cost).

Writes results/live_check.json.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

from neuroroute import costmodel, data  # noqa: E402
from neuroroute.config import RESULTS  # noqa: E402
from neuroroute.engine import Engine, policy_params  # noqa: E402
from neuroroute.policy import simulate  # noqa: E402
from neuroroute.scoring import grade  # noqa: E402
from neuroroute.evalsim import build_table  # noqa: E402


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=40)
    ap.add_argument("--policy", default="balanced")
    a = ap.parse_args()
    eng = Engine()
    rows = data.load_sweep()
    cm = costmodel.load()
    table = {t["qid"]: t for t in build_table("test", rows, eng.router, cm)}
    qids = sorted(table)
    random.Random(7).shuffle(qids)
    qids = qids[:a.n]
    qs = data.questions()
    pp = policy_params(a.policy)
    overhead = costmodel.router_overhead(cm)
    out = []
    for i, qid in enumerate(qids):
        q = qs[qid]
        qq = data.to_query(q)
        fin = await eng.run(qq.text, image_path=qq.image_path, policy_name=a.policy, qid=qid)
        ok = grade(q["kind"], fin.get("answer"), q["gold"], len(q.get("options") or []) or 10)
        t = table[qid]
        sim = simulate(t["p"], eng.router.route_cost,
                       lambda c, t=t: (t["q"][c], t["correct"][c], t["cost"][c]), pp)
        out.append({"qid": qid, "source": q["source"], "live_correct": bool(ok),
                    "live_path": fin["path"], "live_latency_ms": fin["cost"]["latency_ms"],
                    "live_energy_j": fin["cost"]["energy_j"], "sim_correct": sim["correct"],
                    "sim_path": sim["path"],
                    "sim_latency_ms": sim["latency_ms"] + (overhead["latency_ms"] or 0)})
        print(f"{i + 1}/{len(qids)} {qid}: live {fin['path']} ok={ok} | sim {sim['path']} "
              f"ok={sim['correct']}", flush=True)
    await eng.client.aclose()
    res = {
        "n": len(out), "policy": a.policy,
        "live": {"accuracy": float(np.mean([o["live_correct"] for o in out])),
                 "latency_ms": float(np.mean([o["live_latency_ms"] for o in out]))},
        "sim": {"accuracy": float(np.mean([o["sim_correct"] for o in out])),
                "latency_ms": float(np.mean([o["sim_latency_ms"] for o in out]))},
        "agree_first_config": float(np.mean([o["live_path"][0] == o["sim_path"][0] for o in out])),
        "agree_path": float(np.mean([o["live_path"] == o["sim_path"] for o in out])),
        "note": "live = real engine on the GPU (sampling at temperature 0 / seed 7; think mode "
                "samples at T=0.6 so outputs can differ); sim = offline replay from the sweep cache",
        "rows": out,
    }
    (RESULTS / "live_check.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
