"""Phase 0 environment probe: verify every capability NeuroRoute relies on.

For each ladder model: chat, logprobs/top_logprobs (and on which tokens), think on/off separation,
image input. Then: embedder, all models resident at 100% GPU, NVML power. Writes results/env_probe.json.
"""
from __future__ import annotations

import asyncio
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw  # noqa: E402

from neuroroute.backends.ollama import OllamaClient  # noqa: E402
from neuroroute.config import RESULTS, load_config  # noqa: E402
from neuroroute import telemetry  # noqa: E402


def make_test_image() -> str:
    img = Image.new("RGB", (256, 256), "white")
    d = ImageDraw.Draw(img)
    d.ellipse((48, 48, 208, 208), fill=(220, 20, 20))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    import base64
    return base64.b64encode(buf.getvalue()).decode()


async def probe_model(cl: OllamaClient, tag: str, img_b64: str) -> dict:
    out: dict = {"tag": tag}
    q = [{"role": "user", "content": "What is 17 + 25? End with a final line 'ANSWER: <number>'."}]
    r = await cl.chat(tag, q, think=False, options={"temperature": 0, "seed": 7, "num_predict": 256})
    out["chat_ok"] = r.error is None and "42" in r.content
    out["chat_error"] = r.error
    out["nothink_content"] = r.content[-200:]
    out["nothink_thinking_len"] = len(r.thinking)
    out["logprobs_n"] = len(r.logprobs)
    out["eval_count"] = r.eval_count
    out["top_logprobs_n"] = len(r.logprobs[0].top) if r.logprobs else 0
    out["logprob_sample"] = [(t.token, round(t.logprob, 3)) for t in r.logprobs[-6:]]
    out["load_ms"] = r.load_ms
    out["energy_j"] = r.energy_j

    r2 = await cl.chat(tag, q, think=True,
                       options={"temperature": 0.6, "top_p": 0.95, "seed": 7, "num_predict": 2048})
    out["think_error"] = r2.error
    out["think_thinking_len"] = len(r2.thinking)
    out["think_content"] = r2.content[-200:]
    out["think_separable"] = bool(r2.thinking) and "ANSWER" in r2.content
    out["think_logprobs_n"] = len(r2.logprobs)
    out["think_eval_count"] = r2.eval_count
    # are logprobs only for content tokens, or for thinking tokens too?
    out["think_logprobs_cover"] = (
        "content+thinking" if len(r2.logprobs) >= 0.9 * r2.eval_count else "content-only"
    )

    msgs = [{"role": "user", "content": "What color is the shape in this image? Answer with one word.",
             "images": [img_b64]}]
    r3 = await cl.chat(tag, msgs, think=False, options={"temperature": 0, "num_predict": 64})
    out["image_error"] = r3.error
    out["image_answer"] = r3.content.strip()[:100]
    out["image_ok"] = r3.error is None and "red" in r3.content.lower()
    return out


async def main() -> None:
    cfg = load_config()
    cl = OllamaClient(timeout_s=600)
    img = make_test_image()
    report: dict = {"models": {}}
    for lid, m in cfg["ladder"].items():
        print(f"probing {lid} = {m['tag']} ...", flush=True)
        report["models"][lid] = await probe_model(cl, m["tag"], img)
        print(json.dumps(report["models"][lid], indent=1, ensure_ascii=False), flush=True)
    try:
        e = await cl.embed(["search_query: hello world"])
        report["embedder"] = {"ok": True, "dim": len(e[0])}
    except Exception as ex:
        report["embedder"] = {"ok": False, "error": str(ex)}
    ps = telemetry.ollama_ps(cl.host)
    report["ollama_ps"] = ps
    report["all_resident_100pct_gpu"] = (
        len(ps) >= len(cfg["ladder"]) + 1 and all(p["gpu_pct"] >= 99.9 for p in ps))
    report["gpu"] = telemetry.gpu_snapshot()
    report["nvml_power_ok"] = telemetry.POWER_OK
    report["ollama_env"] = cfg["ollama_env"]
    think_models = {s["model"] for s in cfg["configs"].values() if s.get("think")}
    ok = all(m["chat_ok"] and m["logprobs_n"] > 0 and m["image_ok"]
             and (m["think_separable"] or lid not in think_models)
             for lid, m in report["models"].items())
    report["think_required_for"] = sorted(think_models)
    report["main_ladder_ok"] = ok
    await cl.aclose()
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "env_probe.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                            encoding="utf-8")
    print("\n=== SUMMARY")
    print("main ladder ok:", ok, "| embedder:", report["embedder"], "| power:", telemetry.POWER_OK)
    print("ollama ps:", ps)
    print("all resident 100% GPU:", report["all_resident_100pct_gpu"])
    print("gpu:", report["gpu"])


if __name__ == "__main__":
    asyncio.run(main())
