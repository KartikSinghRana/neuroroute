# NeuroRoute — module-level architecture

NeuroRoute designs a computation path per input. The pipeline has six stages, and the same stage
names are used in code, trace events, the UI and this document:

```
Input → Complexity Estimator → Model/Tool Graph Generation → Execution → Confidence Check → Escalation/Termination
```

## Data flow for one query (`neuroroute/engine.py`)

| stage | what happens | module |
|---|---|---|
| **Input** | normalise text, detect modalities (text / image / audio), detect multiple choice, run ASR if audio is present (transcript becomes the text) | `query.py`, `nodes/asr.py` |
| **Complexity Estimator** | embed the exact text the model will see (`nomic-embed-text`), add cheap handcrafted features, predict `p[c] = P(correct)` for **every** config; complexity = `1 − p[A_nano]` | `estimator/features.py`, `estimator/runtime.py` |
| **Model/Tool Graph Generation** | cheapest config (by the cost model) with `p[c] ≥ τ_route`, else the argmax; emit the DAG `{"nodes":[…], "edges":[…]}` with perception nodes added from the modalities | `planner.py` |
| **Execution** | run DAG nodes in order: `asr → retrieve → llm → calculator`; record per-node latency, tokens, GPU energy (NVML 10 Hz) | `executor.py`, `nodes/*`, `backends/ollama.py`, `telemetry.py` |
| **Confidence Check** | logprob features of the `ANSWER:`/`EXPR:` span (mean/min/first logprob, top-5 entropy, MCQ letter prob + margin), whole-output stats, tool/retrieval flags → per-config logistic calibrator → `q = P(correct)` | `confidence.py`, `estimator/model.py` |
| **Escalation/Termination** | `q ≥ τ_accept` → stop. Else escalate to the cheapest untried, pricier config with `p ≥ τ_route` (fallback `G_medium_think`), max 2 escalations. Final answer = highest-`q` executed answer | `policy.py` |

Every stage emits `{"stage", "t_ms", "data"}` trace events through one `sink`. The server streams
them over SSE, and `live_check.py` consumes the same engine.

## The action space (`config/neuroroute.yaml`)

| config | graph | what it buys |
|---|---|---|
| `A_nano` | llm(qwen3.5:0.8b) | cheapest |
| `B_small` | llm(qwen3.5:4b) | default worker |
| `C_small_calc` | llm(4b, EXPR prompt) → calculator | external tool for arithmetic |
| `D_small_rag` | retrieve(k=4) → llm(4b) | retrieval |
| `E_medium` | llm(qwen3.5:9b) | bigger model |
| `F_medium_rag` | retrieve(k=4) → llm(9b) | bigger model + retrieval |
| `G_medium_think` | llm(9b, think, 2048-token budget) | more compute / reasoning budget |

All three ladder models are natively multimodal, so image inputs attach to whichever LLM node is chosen.

## Learning the router from data (offline)

1. `scripts/build_dataset.py`: 1050 fixed-seed questions from GSM8K, MMLU, ARC-C/E, SQuAD
   (closed-book) and ScienceQA-IMG, with 60/15/25 train/val/test splits stratified by source.
2. `scripts/build_index.py`: retrieval corpus (SQuAD contexts + `data/docs/`) and question embeddings.
3. `scripts/sweep.py`: **every config on every question** (7 × 1050 real GPU runs), resumable
   JSONL cache `runs/sweep.jsonl`. This uses the same `executor.execute()` as the live engine.
4. `scripts/calibrate_cost.py`: sequential single-stream pass that fits
   `latency = a + b·prompt_tokens + c·output_tokens` (and energy) per model, plus node overheads.
5. `scripts/train_router.py`: per-config estimator (L2 logistic regression vs LightGBM, chosen by
   validation Brier) and per-config confidence calibrators.
6. `scripts/evaluate.py`: exact offline replay of any policy (`policy.simulate`): baselines, oracle,
   cost-matched random router, ablations, a τ grid on **validation** → operating points → **test**.

Because the simulator and the live engine call the same `policy` functions on the same features,
the offline numbers are what the live system does (checked by `scripts/live_check.py`).

## Serving

- `server/app.py` (FastAPI, 127.0.0.1): `POST /api/route` (SSE), `GET /api/benchmarks`,
  `GET /api/telemetry` (NVML + Ollama `/api/ps`), `GET /api/config`, and an OpenAI-compatible
  `POST /v1/chat/completions` (`model: "neuroroute-auto" | "neuroroute-eco" | "neuroroute-max"`).
- `web/` single page, no build step (Tailwind, Cytoscape.js, Chart.js from CDNs).
- One GPU, one routed query at a time (an asyncio lock), so per-query costs stay honest.

## Safety and robustness

- The calculator uses an AST whitelist (`nodes/calculator.py`), never `eval`/`exec`.
- Ollama calls retry with backoff, and errors become recorded rows instead of crashes.
- Every UI request has a timeout and a visible error state.
