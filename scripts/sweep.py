"""Run EVERY config on EVERY question; append one JSONL row per (qid, config_id) to runs/sweep.jsonl.

Resumable (skips pairs that already have a successful row), async with bounded concurrency,
error rows recorded instead of crashing. Progress/ETA printed to stdout (logs/sweep.log via launch_bg).

    uv run python scripts/sweep.py [--quick] [--configs A_nano B_small] [--limit 5] [--fg]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from neuroroute import data  # noqa: E402
from neuroroute.backends.ollama import OllamaClient  # noqa: E402
from neuroroute.config import RUNS, config_ids, load_config  # noqa: E402
from neuroroute.executor import execute  # noqa: E402
from neuroroute.scoring import grade  # noqa: E402


async def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None, help="first N questions (smoke test)")
    ap.add_argument("--concurrency", type=int, default=int(cfg["ollama_env"]["OLLAMA_NUM_PARALLEL"]))
    ap.add_argument("--out", default=str(data.SWEEP_PATH))
    a = ap.parse_args()

    qs = data.questions()
    if a.quick:
        qids = data.quick_ids()
    else:  # quick subset first, so preliminary results are available as early as possible
        quick = data.quick_ids()
        qids = quick + [q for q in qs if q not in set(quick)]
    if a.limit:
        qids = qids[:a.limit]
    configs = a.configs or config_ids()
    out_path = Path(a.out)
    RUNS.mkdir(exist_ok=True)
    done = {k for k, r in data.load_sweep(out_path).items() if r.get("error") is None}
    # interleave configs so several ladder models are busy at once
    todo = [(qid, c) for qid in qids for c in configs if (qid, c) not in done]
    total = len(todo)
    print(f"[sweep] questions={len(qids)} configs={len(configs)} todo={total} "
          f"(cached {len(qids) * len(configs) - total}) concurrency={a.concurrency}", flush=True)
    if not total:
        return

    client = OllamaClient(timeout_s=900, retries=3)
    sem = asyncio.Semaphore(a.concurrency)
    lock = asyncio.Lock()
    split_of = data.split_of()
    stats = {"n": 0, "err": 0, "correct": 0}
    t_start = time.time()
    fout = open(out_path, "a", encoding="utf-8")

    async def one(qid: str, c: str) -> None:
        q = qs[qid]
        async with sem:
            t0 = time.time()
            try:
                res = await execute(client, c, data.to_query(q))
            except Exception as e:  # never crash the sweep
                res = {"config_id": c, "error": f"{type(e).__name__}: {e}", "answer": None,
                       "format_ok": False}
            correct = bool(res.get("error") is None and
                           grade(q["kind"], res.get("answer"), q["gold"],
                                 len(q.get("options") or []) or 10))
            row = {"qid": qid, "source": q["source"], "split": split_of.get(qid),
                   "kind": q["kind"], "correct": correct, "gold": q["gold"], **res,
                   "ts": round(t0, 2)}
        async with lock:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            stats["n"] += 1
            stats["err"] += row.get("error") is not None
            stats["correct"] += correct
            n = stats["n"]
            if n % 25 == 0 or n == total or row.get("error"):
                el = time.time() - t_start
                rate = n / el * 60
                eta = (total - n) / max(rate, 1e-9)
                print(f"[sweep] {n}/{total} ({100 * n / total:.1f}%) {rate:.1f} rows/min "
                      f"ETA {eta:.0f} min | errors {stats['err']} | acc {stats['correct'] / n:.3f}"
                      + (f" | last error {qid}/{c}: {str(row['error'])[:120]}"
                         if row.get("error") else ""), flush=True)

    await asyncio.gather(*(one(qid, c) for qid, c in todo))
    fout.close()
    await client.aclose()
    print(f"[sweep] finished {stats['n']} rows in {(time.time() - t_start) / 60:.1f} min, "
          f"errors={stats['err']}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
