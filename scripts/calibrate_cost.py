"""Fit the cost model (artifacts/costmodel.json).

Default: a SEQUENTIAL single-stream pass (~N queries per config, GPU otherwise idle) measuring real
wall latency and NVML-integrated GPU board energy, then per model
    latency_ms = a + b*prompt_tokens + c*output_tokens     (same form for energy_j)
plus separately measured node overheads (embedding, retrieval search, calculator, estimator, ASR).

--provisional: fit latency from Ollama durations recorded in the (concurrent) sweep; energy = N/A.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

from neuroroute import data, telemetry  # noqa: E402
from neuroroute.backends.ollama import OllamaClient  # noqa: E402
from neuroroute.config import RESULTS, ROOT, load_config  # noqa: E402
from neuroroute.costmodel import COST_PATH, fit_linear  # noqa: E402
from neuroroute.executor import execute  # noqa: E402
from neuroroute.nodes import calculator, retrieve  # noqa: E402


def provisional() -> dict:
    cfg = load_config()
    rows = [r for r in data.load_sweep().values() if r.get("error") is None and r.get("tokens")]
    by_m: dict[str, list] = defaultdict(list)
    for r in rows:
        m = cfg["configs"][r["config_id"]]["model"]
        o = r["ollama_ms"]
        by_m[m].append((r["tokens"]["prompt"], r["tokens"]["output"], o["prompt_eval"], o["eval"]))
    models = {}
    for m, v in by_m.items():
        a = np.array(v, dtype=float)
        a = a[(a[:, 0] > 0) & (a[:, 1] > 0)]
        # robust per-token rates (least squares is unstable under concurrent batching)
        b = float(np.median(a[:, 2] / a[:, 0]))
        c = float(np.median(a[:, 3] / a[:, 1]))
        models[m] = {"latency": [0.0, b, c], "energy": None, "n": len(a)}
    retr = [r["nodes"]["retrieve"]["ms"] for r in rows if "retrieve" in r.get("nodes", {})]
    vpath = ROOT / "runs" / "verify.jsonl"
    vlat = [json.loads(line)["latency_ms"] for line in open(vpath, encoding="utf-8")] \
        if vpath.exists() else []
    return {"source": "provisional (Ollama durations from concurrent sweep)",
            "energy_available": False, "models": models,
            "overhead_ms": {"embed": 15.0, "retrieve": float(np.median(retr)) if retr else 5.0,
                            "calculator": 0.1, "estimator": 2.0,
                            "verify": float(np.median(vlat)) if vlat else 150.0},
            "overhead_j": {}}


async def calibrated(n_per_config: int) -> dict:
    cfg = load_config()
    client = OllamaClient(timeout_s=900)
    qs = data.questions()
    rng = random.Random(7)
    pool = sorted(data.splits()["train"])
    rng.shuffle(pool)
    by_m: dict[str, list] = defaultdict(list)
    per_config = {}
    # warm-up: make sure every model is resident (load cost excluded from fits)
    for lid in cfg["ladder"]:
        await client.chat(cfg["ladder"][lid]["tag"], [{"role": "user", "content": "hi"}],
                          options={"num_predict": 1}, meter_energy=False)
    await client.embed(["warm up"])
    for c in cfg["configs"]:
        m = cfg["configs"][c]["model"]
        lats = []
        for qid in pool[:n_per_config]:
            r = await execute(client, c, data.to_query(qs[qid]), meter_energy=True)
            if r.get("error"):
                continue
            llm = r["nodes"]["llm"]
            by_m[m].append((r["tokens"]["prompt"], r["tokens"]["output"], llm["ms"],
                            llm["energy_j"]))
            lats.append(r["latency_ms"])
        per_config[c] = {"n": len(lats), "median_wall_ms": statistics.median(lats) if lats else None}
        print(f"{c}: n={len(lats)} median wall {per_config[c]['median_wall_ms']:.0f} ms", flush=True)
    energy_ok = telemetry.POWER_OK
    models = {}
    for m, v in by_m.items():
        a = np.array([x[:3] for x in v], dtype=float)
        e = np.array([x[3] if x[3] is not None else np.nan for x in v], dtype=float)
        models[m] = {"latency": fit_linear(a[:, 0], a[:, 1], a[:, 2]), "n": len(v),
                     "energy": fit_linear(a[:, 0], a[:, 1], e) if energy_ok and not np.isnan(e).any()
                     else None}
        pred = models[m]["latency"][0] + models[m]["latency"][1] * a[:, 0] + \
            models[m]["latency"][2] * a[:, 1]
        models[m]["latency_mape"] = float(np.mean(np.abs(pred - a[:, 2]) / a[:, 2]))

    # node overheads
    texts = [retrieve.QUERY_PREFIX + qs[q]["question"] for q in pool[:25]]
    t, ej = [], []
    for tx in texts:
        with telemetry.EnergyMeter() as em:
            t0 = time.perf_counter()
            emb = (await client.embed([tx]))[0]
            t.append((time.perf_counter() - t0) * 1000)
        ej.append(em.joules or 0.0)
    s = []
    for _ in range(50):
        t0 = time.perf_counter()
        retrieve.search(emb, 4)
        s.append((time.perf_counter() - t0) * 1000)
    calc = []
    for _ in range(200):
        t0 = time.perf_counter()
        calculator.run("(1234 + 5678) * 3 / 7 - 2**5")
        calc.append((time.perf_counter() - t0) * 1000)
    est_ms = 2.0
    try:
        from neuroroute.estimator.runtime import Router
        router = Router()
        q = data.to_query(qs[pool[0]])
        t0 = time.perf_counter()
        for _ in range(20):
            router.estimate(q)
        est_ms = (time.perf_counter() - t0) * 1000 / 20
    except Exception as ex:  # estimator not trained yet
        print("estimator timing skipped:", ex)
    from neuroroute.nodes.verify import verify
    vl, ve, vt = [], [], []
    for qid in pool[:25]:
        q = qs[qid]
        with telemetry.EnergyMeter() as em:
            v = await verify(client, q["question"], "B" if q.get("options") else "42")
        vl.append(v["latency_ms"])
        ve.append(em.joules or 0.0)
        vt.append(len(q["question"]) / 4 + 30)
    overhead = {"embed": statistics.median(t), "retrieve": statistics.median(s),
                "calculator": statistics.median(calc), "estimator": est_ms,
                "verify": statistics.median(vl)}
    sample = ROOT / "web" / "samples" / "question.wav"
    if sample.exists():
        from neuroroute.nodes import asr
        asr.transcribe(str(sample))  # load model
        t0 = time.perf_counter()
        asr.transcribe(str(sample))
        overhead["asr"] = (time.perf_counter() - t0) * 1000
    await client.aclose()
    return {"source": "calibrated (sequential single-stream pass, GPU otherwise idle)",
            "energy_available": energy_ok, "energy_note": "NVML board power integrated at 10 Hz "
            "during each call (includes idle board power)", "models": models,
            "overhead_ms": overhead,
            "overhead_j": {"embed": statistics.median(ej), "verify": statistics.median(ve)}
            if energy_ok else {},
            "verify_tokens": statistics.median(vt),
            "per_config": per_config, "n_per_config": n_per_config}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provisional", action="store_true")
    ap.add_argument("-n", type=int, default=25)
    a = ap.parse_args()
    cm = provisional() if a.provisional else asyncio.run(calibrated(a.n))
    COST_PATH.parent.mkdir(parents=True, exist_ok=True)
    COST_PATH.write_text(json.dumps(cm, indent=2), encoding="utf-8")
    (RESULTS / "costmodel.json").write_text(json.dumps(cm, indent=2), encoding="utf-8")
    print(json.dumps({m: v["latency"] for m, v in cm["models"].items()}, indent=1))
    print("overheads:", cm["overhead_ms"], "| energy:", cm["energy_available"])


if __name__ == "__main__":
    main()
