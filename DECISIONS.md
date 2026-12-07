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

## Phase 4 — final numbers
- Cost calibration (`calibrate_cost.py`, 25 queries/config, sequential, 23:00–23:40) ran with the NeuroRoute server stopped and the GPU at 2 % utilisation, but **Brave, Spotify, Steam and Wallpaper Engine were still open** (user said continue). Fits: per output token nano 5.5 ms / 0.59 J, small 7.3 ms / 1.38 J, medium 10.0 ms / 2.36 J; latency MAPE 20 % / 6 % / 4 %.
- Energy = NVML board power integrated over the call, **including idle draw**. Reported as-is, not idle-subtracted.
- Estimator family = L2 logistic regression (val Brier 0.134 vs LightGBM 0.139).
- Operating points chosen on validation by the spec's criteria: eco (0.65, 0.30, verifier on), balanced (0.70, 0.30, verifier on), max-acc (0.70, 0.90, verifier off).
- **Honest findings kept in the report**: (a) at the balanced point the estimator-only ablation scores 86.3 % vs 84.8 % for full NeuroRoute on test (4 of 263 questions, within noise). Confidence escalation pays off in the higher-accuracy regime: the full test frontier reaches 90.5 % at 1.9 s vs estimator-only's best 87.5 %. (b) The spec's max-acc rule (highest val accuracy) picked a point worth +1 val question at 4.6× the cost (87.5 % at 5.1 s on test). The criterion was **not** changed after seeing test.
- Second headline added: comparison against the strongest fixed config **chosen on validation** (F_medium_rag), because fixed G_medium_think is weak here (it hits its 2,048-token budget often).
- Presets re-chosen against the final router's *real* behaviour: preset 1 = test-split arc_easy-1021 (→ A_nano); preset 3 = test-split gsm8k-289 under max-acc (live: E_medium → F_medium_rag → G_medium_think, correct); the audio sample is now a word problem that the router answers correctly (the earlier muffin question was answered wrongly by B_small). The plain "capital of France" fact routes to D_small_rag, not A_nano: short open questions resemble SQuAD to the estimator.
- UI bug fixed: presets now set their own policy (default balanced) instead of inheriting max-acc from preset 3.
- Phase 5: commit the runtime retrieval index (`data/index/emb.npy` + `passages.jsonl`, ~8 MB; SQuAD v1.1 validation contexts, CC BY-SA 4.0, plus data/docs chunks) so RAG works from a fresh clone without downloading SQuAD; `questions.npz` (training-only) stays ignored.
- Phase 5: the README Brief → Evidence table and the "Reading the results honestly" notes are generated by `scripts/make_report.py` from `results/` (no hand-typed numbers).
- Phase 5 fresh-clone test (8 Dec 02:4x IST): `git clone` → `uv sync` (5 s) → pytest 28 passed → `run.bat` server up and browser opened; all 6 presets ran end to end in headless Chromium against the clone (paths A_nano; C_small_calc; E→F→G; F_medium_rag; D_small_rag; ASR→B_small). Sleep/hibernate on AC were already "never" before the sweep, so there is nothing to restore.
