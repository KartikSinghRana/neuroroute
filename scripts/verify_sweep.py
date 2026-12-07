"""Run the verifier node (medium model, P("yes")) on every parsed sweep answer.

Appends {qid, config_id, p_yes, latency_ms, prompt_tokens, error} rows to runs/verify.jsonl
(resumable), so the offline simulator can replay policies that use the verifier exactly.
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
from neuroroute.backends.ollama import OllamaClient, encode_image  # noqa: E402
from neuroroute.config import ROOT, RUNS  # noqa: E402
from neuroroute.nodes.verify import verify  # noqa: E402

VERIFY_PATH = RUNS / "verify.jsonl"


def load_verify() -> dict[tuple[str, str], dict]:
    out = {}
    if VERIFY_PATH.exists():
        with open(VERIFY_PATH, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("error") is None:
                    out[(r["qid"], r["config_id"])] = r
    return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=4)
    a = ap.parse_args()
    rows = data.load_sweep()
    done = load_verify()
    qs = data.questions()
    todo = [r for k, r in rows.items() if r.get("error") is None and r.get("answer") is not None
            and k not in done]
    print(f"[verify] todo={len(todo)} cached={len(done)}", flush=True)
    cl = OllamaClient(timeout_s=300)
    sem = asyncio.Semaphore(a.concurrency)
    lock = asyncio.Lock()
    f = open(VERIFY_PATH, "a", encoding="utf-8")
    n = 0
    t0 = time.time()

    async def one(r):
        nonlocal n
        q = qs[r["qid"]]
        img = encode_image(ROOT / q["image"]) if q.get("image") else None
        async with sem:
            v = await verify(cl, q["question"], str(r["answer"]), image_b64=img)
        row = {"qid": r["qid"], "config_id": r["config_id"], "p_yes": v["p_yes"],
               "latency_ms": v["latency_ms"], "error": v["error"]}
        async with lock:
            f.write(json.dumps(row) + "\n")
            f.flush()
            n += 1
            if n % 200 == 0 or n == len(todo):
                print(f"[verify] {n}/{len(todo)} {n / (time.time() - t0) * 60:.0f}/min", flush=True)

    await asyncio.gather(*(one(r) for r in todo))
    f.close()
    await cl.aclose()


if __name__ == "__main__":
    asyncio.run(main())
