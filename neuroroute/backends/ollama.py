"""Async Ollama client for the native /api/chat and /api/embed endpoints.

Supports streaming and non-streaming chat, token logprobs (+top_logprobs), the `think` toggle,
image inputs (base64), per-call GPU energy metering, and retries with exponential backoff.
"""
from __future__ import annotations

import asyncio
import base64
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx

from neuroroute.config import load_config
from neuroroute.telemetry import EnergyMeter

TokenCallback = Callable[[str, str], Awaitable[None] | None]  # (kind: "content"|"thinking", text)


@dataclass
class TokenLP:
    """One generated token with its logprob and top alternatives."""

    token: str
    logprob: float
    top: list[tuple[str, float]] = field(default_factory=list)


@dataclass
class ChatResult:
    content: str = ""
    thinking: str = ""
    logprobs: list[TokenLP] = field(default_factory=list)
    prompt_eval_count: int = 0
    eval_count: int = 0
    prompt_eval_ms: float = 0.0
    eval_ms: float = 0.0
    load_ms: float = 0.0
    total_ms: float = 0.0
    wall_ms: float = 0.0
    energy_j: float | None = None
    done_reason: str = ""
    error: str | None = None

    @property
    def truncated(self) -> bool:
        return self.done_reason in ("length", "repeat_limit")


def encode_image(path: str | Path) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def _parse_logprobs(items: list[dict[str, Any]] | None) -> list[TokenLP]:
    out: list[TokenLP] = []
    for it in items or []:
        top = [(t.get("token", ""), float(t.get("logprob", -99.0))) for t in it.get("top_logprobs") or []]
        out.append(TokenLP(it.get("token", ""), float(it.get("logprob", -99.0)), top))
    return out


class OllamaClient:
    """Thin async wrapper. One shared httpx.AsyncClient per instance."""

    def __init__(self, host: str | None = None, timeout_s: float = 300.0, retries: int = 3):
        cfg = load_config()
        self.host = (host or cfg["ollama_host"]).rstrip("/")
        self.timeout = httpx.Timeout(timeout_s, connect=10.0)
        self.retries = retries
        self._client: httpx.AsyncClient | None = None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.host, timeout=self.timeout,
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()

    async def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        think: bool = False,
        options: dict[str, Any] | None = None,
        logprobs: bool = True,
        top_logprobs: int = 5,
        on_token: TokenCallback | None = None,
        meter_energy: bool = True,
    ) -> ChatResult:
        """Chat call with retries. Streams if `on_token` is given, else non-streaming."""
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "think": think,
            "stream": on_token is not None,
            "options": options or {},
            "keep_alive": -1,
        }
        if logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = top_logprobs
        last_err = ""
        for attempt in range(self.retries + 1):
            try:
                return await self._chat_once(body, on_token, meter_energy)
            except (httpx.HTTPError, json.JSONDecodeError, RuntimeError) as e:
                if "repeat limit" in str(e):
                    # deterministic degenerate generation: a model failure, not an infra error
                    return ChatResult(done_reason="repeat_limit")
                last_err = f"{type(e).__name__}: {e}"
                if attempt < self.retries:
                    await asyncio.sleep(2 ** attempt * 1.5)
        return ChatResult(error=last_err)

    async def _chat_once(self, body: dict[str, Any], on_token: TokenCallback | None,
                         meter_energy: bool) -> ChatResult:
        res = ChatResult()
        meter = EnergyMeter() if meter_energy else None
        t0 = time.perf_counter()
        if meter:
            meter.__enter__()
        try:
            if on_token is None:
                r = await self.client.post("/api/chat", json=body)
                if r.status_code >= 400:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
                data = r.json()
                msg = data.get("message", {})
                res.content = msg.get("content", "") or ""
                res.thinking = msg.get("thinking", "") or ""
                res.logprobs = _parse_logprobs(data.get("logprobs"))
                final = data
            else:
                content, thinking, lps = [], [], []
                final = {}
                async with self.client.stream("POST", "/api/chat", json=body) as r:
                    if r.status_code >= 400:
                        txt = (await r.aread()).decode("utf-8", "replace")
                        raise RuntimeError(f"HTTP {r.status_code}: {txt[:300]}")
                    async for line in r.aiter_lines():
                        if not line.strip():
                            continue
                        chunk = json.loads(line)
                        if chunk.get("error"):
                            raise RuntimeError(chunk["error"])
                        msg = chunk.get("message", {})
                        if msg.get("thinking"):
                            thinking.append(msg["thinking"])
                            cb = on_token("thinking", msg["thinking"])
                            if asyncio.iscoroutine(cb):
                                await cb
                        if msg.get("content"):
                            content.append(msg["content"])
                            cb = on_token("content", msg["content"])
                            if asyncio.iscoroutine(cb):
                                await cb
                        lps.extend(chunk.get("logprobs") or [])
                        if chunk.get("done"):
                            final = chunk
                res.content, res.thinking = "".join(content), "".join(thinking)
                res.logprobs = _parse_logprobs(lps)
        finally:
            if meter:
                meter.__exit__(None, None, None)
        if final.get("error"):
            raise RuntimeError(final["error"])
        res.wall_ms = (time.perf_counter() - t0) * 1000
        res.energy_j = meter.joules if meter else None
        res.prompt_eval_count = int(final.get("prompt_eval_count", 0) or 0)
        res.eval_count = int(final.get("eval_count", 0) or 0)
        res.prompt_eval_ms = (final.get("prompt_eval_duration", 0) or 0) / 1e6
        res.eval_ms = (final.get("eval_duration", 0) or 0) / 1e6
        res.load_ms = (final.get("load_duration", 0) or 0) / 1e6
        res.total_ms = (final.get("total_duration", 0) or 0) / 1e6
        res.done_reason = final.get("done_reason", "") or ""
        return res

    async def embed(self, texts: list[str], model: str | None = None,
                    batch: int = 64) -> list[list[float]]:
        """Embed texts with /api/embed (batched, with retries)."""
        model = model or load_config()["embedder"]
        out: list[list[float]] = []
        for i in range(0, len(texts), batch):
            chunk = texts[i:i + batch]
            for attempt in range(self.retries + 1):
                try:
                    r = await self.client.post("/api/embed", json={
                        "model": model, "input": chunk, "keep_alive": -1, "truncate": True})
                    r.raise_for_status()
                    out.extend(r.json()["embeddings"])
                    break
                except httpx.HTTPError:
                    if attempt == self.retries:
                        raise
                    await asyncio.sleep(2 ** attempt)
        return out
