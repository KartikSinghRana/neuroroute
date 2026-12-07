"""NeuroRoute server: SSE routing API, benchmarks, telemetry, OpenAI-compatible endpoint, web UI.

Run: uv run uvicorn server.app:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import asyncio
import base64
import csv
import json
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from neuroroute import telemetry
from neuroroute.config import ARTIFACTS, RESULTS, ROOT, RUNS, config_ids, load_config
from neuroroute.engine import Engine

WEB = ROOT / "web"
UPLOADS = RUNS / "uploads"
REQUEST_TIMEOUT_S = 240
STATE: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    UPLOADS.mkdir(parents=True, exist_ok=True)
    STATE["engine"] = Engine()
    STATE["lock"] = asyncio.Lock()  # one routed query on the GPU at a time keeps costs honest
    STATE["warmup"] = asyncio.create_task(_warmup(STATE["engine"]))
    yield
    await STATE["engine"].client.aclose()


async def _warmup(engine: Engine) -> None:
    """Load the embedder and every ladder model so the first demo query has no cold start."""
    cfg = load_config()
    try:
        await engine.client.embed(["warm up"])
        for m in cfg["ladder"].values():
            await engine.client.chat(m["tag"], [{"role": "user", "content": "hi"}],
                                     options={"num_predict": 1, "num_ctx": 4096},
                                     logprobs=False, meter_energy=False)
        from neuroroute.nodes import asr
        await asyncio.to_thread(asr._model)  # load Whisper on CPU
    except Exception as e:  # warm-up is best effort; requests still work without it
        print(f"warm-up failed: {e}", flush=True)


app = FastAPI(title="NeuroRoute", lifespan=lifespan)


def _sse(ev: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(ev, ensure_ascii=False, default=str)}\n\n".encode("utf-8")


async def _save_upload(f: UploadFile | None, default_ext: str) -> str | None:
    if f is None or not f.filename:
        return None
    ext = Path(f.filename).suffix.lower() or default_ext
    if ext not in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".wav", ".mp3", ".m4a",
                   ".ogg", ".webm", ".flac"}:
        raise HTTPException(400, f"unsupported file type {ext}")
    path = UPLOADS / f"{uuid.uuid4().hex}{ext}"
    path.write_bytes(await f.read())
    return str(path)


def _sample_path(name: str | None) -> str | None:
    if not name:
        return None
    p = (WEB / "samples" / Path(name).name).resolve()
    return str(p) if p.exists() and p.parent == (WEB / "samples").resolve() else None


@app.post("/api/route")
async def route(text: str = Form(""), mode: str = Form("adaptive"), policy: str = Form("balanced"),
                compare_to: str = Form("G_medium_think"),
                image: UploadFile | None = File(None), audio: UploadFile | None = File(None),
                sample_image: str | None = Form(None), sample_audio: str | None = Form(None)):
    if policy not in ("eco", "balanced", "max-acc"):
        raise HTTPException(400, "policy must be eco | balanced | max-acc")
    valid_modes = {"adaptive", "compare"} | {f"fixed:{c}" for c in config_ids()}
    if mode not in valid_modes:
        raise HTTPException(400, f"mode must be one of {sorted(valid_modes)}")
    if compare_to not in config_ids():
        raise HTTPException(400, "unknown compare_to config")
    img = await _save_upload(image, ".png") or _sample_path(sample_image)
    aud = await _save_upload(audio, ".wav") or _sample_path(sample_audio)
    if not text.strip() and not aud:
        raise HTTPException(400, "provide text or audio")

    queue: asyncio.Queue = asyncio.Queue()
    engine: Engine = STATE["engine"]

    async def run_all() -> None:
        lanes = [("adaptive", "adaptive")] if mode != "compare" else \
            [("adaptive", "adaptive"), ("fixed", f"fixed:{compare_to}")]
        if mode.startswith("fixed:"):
            lanes = [("fixed", mode)]
        try:
            async with STATE["lock"]:
                for lane, m in lanes:
                    async def sink(ev, lane=lane):
                        await queue.put({**ev, "lane": lane})
                    await asyncio.wait_for(
                        engine.run(text, image_path=img, audio_path=aud, mode=m, policy_name=policy,
                                   sink=sink), timeout=REQUEST_TIMEOUT_S)
        except asyncio.TimeoutError:
            await queue.put({"stage": "error", "data": {"error": f"timed out after "
                                                                 f"{REQUEST_TIMEOUT_S}s"}})
        except Exception as e:  # surface every failure to the UI
            await queue.put({"stage": "error", "data": {"error": f"{type(e).__name__}: {e}"}})
        finally:
            await queue.put(None)

    async def stream():
        task = asyncio.create_task(run_all())
        try:
            yield _sse({"stage": "accepted", "data": {"mode": mode, "policy": policy}})
            while True:
                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=15)
                except asyncio.TimeoutError:
                    yield b": keep-alive\n\n"
                    continue
                if ev is None:
                    yield _sse({"stage": "done", "data": {}})
                    break
                yield _sse(ev)
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _csv(name: str) -> list[dict]:
    p = RESULTS / name
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@app.get("/api/benchmarks")
async def benchmarks():
    imgs = [f"/results/{p.name}" for p in sorted(RESULTS.glob("*.png"))]
    return {"metrics": _json(RESULTS / "metrics.json"), "baselines": _csv("baselines.csv"),
            "ablations": _csv("ablations.csv"), "per_source": _csv("per_source.csv"),
            "router_train": _json(RESULTS / "router_train.json"),
            "live_check": _json(RESULTS / "live_check.json"), "images": imgs}


@app.get("/api/telemetry")
async def tele():
    host = load_config()["ollama_host"]
    ps = await asyncio.to_thread(telemetry.ollama_ps, host)
    return {"gpu": telemetry.gpu_snapshot(), "ollama": ps, "power_supported": telemetry.POWER_OK,
            "t": time.time()}


@app.get("/api/config")
async def get_config():
    cfg = load_config()
    eng: Engine = STATE["engine"]
    cm = _json(ARTIFACTS / "costmodel.json") or {}
    per_cfg = (_json(RESULTS / "metrics.json") or {}).get("baselines", {})
    return {"ladder": cfg["ladder"], "configs": cfg["configs"], "route_cost_ms": eng.router.route_cost,
            "operating_points": cfg["policy"]["operating_points"], "cost_model": cm,
            "measured": per_cfg, "embedder": cfg["embedder"], "asr": cfg["asr"]}


# ---------- OpenAI-compatible endpoint (drop-in: model="neuroroute-auto")
@app.post("/v1/chat/completions")
async def chat_completions(req: Request):
    body = await req.json()
    msgs = body.get("messages") or []
    user = next((m for m in reversed(msgs) if m.get("role") == "user"), None)
    if user is None:
        raise HTTPException(400, "no user message")
    content = user.get("content")
    text, img = "", None
    if isinstance(content, str):
        text = content
    else:
        for part in content or []:
            if part.get("type") == "text":
                text += part.get("text", "")
            elif part.get("type") == "image_url":
                url = (part.get("image_url") or {}).get("url", "")
                if url.startswith("data:") and "," in url:
                    p = UPLOADS / f"{uuid.uuid4().hex}.png"
                    p.write_bytes(base64.b64decode(url.split(",", 1)[1]))
                    img = str(p)
    model = body.get("model", "neuroroute-auto")
    policy = {"neuroroute-eco": "eco", "neuroroute-max": "max-acc"}.get(model, "balanced")
    async with STATE["lock"]:
        try:
            final = await asyncio.wait_for(STATE["engine"].run(text, image_path=img,
                                                               policy_name=policy),
                                           timeout=REQUEST_TIMEOUT_S)
        except asyncio.TimeoutError:
            raise HTTPException(504, "routing timed out")
    answer = final.get("answer") or ""
    usage_out = final["cost"]["output_tokens"]
    return JSONResponse({
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}", "object": "chat.completion",
        "created": int(time.time()), "model": model,
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": str(answer)}}],
        "usage": {"prompt_tokens": 0, "completion_tokens": usage_out, "total_tokens": usage_out},
        "neuroroute": {k: final[k] for k in ("answered_by", "q", "path", "escalations", "cost",
                                             "complexity", "savings_vs_fixed") if k in final},
    })


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": m, "object": "model", "owned_by": "neuroroute"}
                                       for m in ("neuroroute-auto", "neuroroute-eco",
                                                 "neuroroute-max")]}


@app.get("/")
async def index():
    return FileResponse(WEB / "index.html")


app.mount("/results", StaticFiles(directory=str(RESULTS)), name="results")
app.mount("/docs-img", StaticFiles(directory=str(ROOT / "docs" / "img")), name="docs-img")
app.mount("/", StaticFiles(directory=str(WEB)), name="web")
