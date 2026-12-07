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
