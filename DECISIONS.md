# Decisions log

One line per decision: what + why.

## Phase 0 — environment
- Repo root = `d:\SpectoV` (where CLAUDE.md lives) instead of a nested `neuroroute/` folder — simpler paths; package dir is `neuroroute/`.
- Ollama was not installed → installed Ollama for Windows **v0.40.21** via winget (user-level) to `D:\Ollama` — C: had only 12.6 GB free.
- `OLLAMA_MODELS=D:/ollama_models` and `HF_HOME=data/hf_cache` (on D:) — keep ~12 GB of weights and HF datasets off the nearly-full C: drive.
- `uv` 0.13.13 installed with `pip install --user uv`; invoked as `python -m uv` (its Scripts dir is not on PATH). Project Python = 3.12 (managed by uv).
- The Ollama installer adds a tray app that autostarts at login with default env vars; `start_ollama.py` kills it and starts `ollama serve` detached with our env. `run.bat` restarts Ollama via `start_ollama.py` if the server is down or the ladder models are missing.

### Phase 0 probe result (results/env_probe.json)
- **Active ladder = main Qwen3.5 ladder** (`qwen3.5:0.8b / 4b / 9b`): chat, logprobs + top-5 logprobs, image input OK on all three; think on/off cleanly separable on 4b and 9b (thinking returned in `message.thinking`). Fallback ladder not needed.
- `qwen3.5:0.8b` with think=on loops until the token cap (empty content) — irrelevant, think is only used by `G_medium_think` (9b). Probe criterion requires think only for models that use it.
- In think mode Ollama returns logprobs for thinking **and** content tokens (n_logprobs ≈ eval_count); confidence features use the `ANSWER:` span, so this is fine.
- All 3 ladder models + `nomic-embed-text` resident at **100 % GPU** with `OLLAMA_NUM_PARALLEL=4`, `KV q8_0`, flash attention; VRAM ≈ 15.3 / 16.3 GB including ~2.8 GB used by desktop apps.
- `num_ctx = 4096` for think too (spec said 8192): a different num_ctx per request forces Ollama to reload the 9b (~11 s `load_duration`) on every think/non-think switch. Largest prompt+output (RAG ≈ 1.1k + 512, think ≈ 0.7k + 2048) fits in 4096.
- NVML power readable on native Windows → energy is measured (board power integrated at 10 Hz).

## Phase 1 — core engine + sweep
- `OLLAMA_NUM_PARALLEL` 4 → **2**: with 4 slots per model the three resident runners plus ~2.8 GB of desktop apps pushed VRAM to 15.3/16.3 GB and throughput collapsed (WDDM sysmem fallback suspected). With 2 slots all 4 models stay at 100 % GPU.
- Sweep concurrency = **6** (2 slots × 3 ladder models) instead of `NUM_PARALLEL`: with concurrency = slots, long think calls occupy every slot while the nano/small models sit idle. Latency distortion doesn't matter because cost comes from the sequential calibration pass.
- The full sweep was launched straight after the smoke test, with **quick-subset questions ordered first** (one process, one resumable cache), instead of a separate quick run followed by a full run. The quick rows finish just as early and the GPU never idles.
- The user chose to run the full sweep **with desktop apps open** (Wallpaper Engine, Brave, Discord, Steam…). Sleep/hibernate on AC were already "never" (powercfg values 0), so nothing needs restoring after the hackathon.
- Strict format grading: an LLM reply with no `ANSWER:` line counts as wrong (`format_ok=false`), even if it states the right option elsewhere. This is realistic and the confidence features see it.
- Provisional cost model (Phase 2) = median per-token Ollama prompt/eval rates per model from the concurrent sweep; energy shown as N/A until the sequential calibration (Phase 4). Least squares on concurrent durations was unstable (collapsed to a constant).
- Prompts depend only on the detected input format (MCQ vs open), never on the dataset; MCQ = a contiguous `A.`/`B.` option run in the text.
- Retrieval and estimator share one `nomic-embed-text` query embedding (`search_query:` prefix) per question.
- `num_ctx` is fixed at 4096 for every call (no per-call reloads).
- Ollama's "token repeat limit reached" abort (degenerate repetition, deterministic at T=0) is recorded as a **model failure** (`done_reason=repeat_limit`, counts as truncated/wrong), not an infrastructure error. Retrying cannot change it, and it is a real failure mode of a config.

## Phase 3 — server + UI
- ASR decodes audio with PyAV's current API (16 kHz mono float32) and passes the array to faster-whisper; faster-whisper 1.2.1's own decoder passes `metadata_errors`, which PyAV 19 removed. Whisper is preloaded at server start (warm ≈ 2.6 s per 12 s clip on CPU int8).
- The server serialises routed queries with one asyncio lock (single GPU), so per-query costs shown in the UI are not inflated by other requests.
- The "vs fixed G_medium_think" figure on the cost card is a cost-model estimate (this prompt size × G's mean train output length) and is labelled as such. Compare mode runs the fixed pipeline for real for a measured side-by-side.
- Demo samples are generated offline: `web/samples/shapes.png` (PIL) and `question.wav` (pyttsx3 / Windows SAPI).
