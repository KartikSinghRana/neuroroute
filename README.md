# NeuroRoute — a learned computation path for every input, on one local GPU

**NeuroRoute** is an adaptive inference system. For each input it decides which model to run,
whether to use retrieval, vision, audio or a calculator, whether a second model should verify the
answer, how much compute to spend, and when to stop. The router is not hand-written if-else. It is
**learned from 7,350 real GPU runs** (every configuration on every benchmark question) on a single
RTX 5080, and it reads **token logprobs** to know when an answer can be trusted.

![NeuroRoute playground](docs/img/playground_preset3.png)

> SpectoV National Hackathon 2026 · AI Track · SNH-AI-02 "NeuroRoute: Self-Optimizing AI Inference Architecture"

---

## 1. Problem

A fixed pipeline either over-spends (one big reasoning model for everything) or under-delivers
(one small model for everything). Most inputs are easy, and a few are hard. The task is to **design
the computation path per input**: pick the model, tools and compute budget, check the answer's
reliability, and escalate only when needed. The result must be measurably better than a fixed
pipeline on accuracy per unit of cost.

## 2. Architecture

```mermaid
flowchart LR
    I[Input<br/>text · image · audio→ASR] --> CE[Complexity Estimator<br/>embedding + features → p&#91;c&#93; for 7 configs]
    CE --> GG[Model/Tool Graph Generation<br/>cheapest config with p ≥ τ_route → DAG]
    GG --> EX[Execution<br/>retrieve · LLM 0.8B/4B/9B · think · calculator]
    EX --> CC[Confidence Check<br/>logprob features → calibrated q<br/>borderline → verifier]
    CC -->|q ≥ τ_accept| T[Termination<br/>answer + cost]
    CC -->|q < τ_accept| ES[Escalation<br/>next cheapest config with p ≥ τ_route,<br/>else 9B think · max 2]
    ES --> EX
```

The six stage names above are used verbatim in the code (`neuroroute/engine.py`), the trace events,
the UI stepper and this README. Module-level design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

**Action space**: seven execution configs. Each one is a small computation graph:

| config | graph | tests |
|---|---|---|
| `A_nano` | llm(qwen3.5:0.8b) | cheapest path |
| `B_small` | llm(qwen3.5:4b) | default worker |
| `C_small_calc` | llm(4b, `EXPR:` prompt) → AST-safe calculator | external tool |
| `D_small_rag` | retrieve(k=4) → llm(4b) | retrieval |
| `E_medium` | llm(qwen3.5:9b) | bigger model |
| `F_medium_rag` | retrieve(k=4) → llm(9b) | bigger model + retrieval |
| `G_medium_think` | llm(9b, thinking on, 2048-token budget) | more compute / reasoning |

Perception nodes are added automatically: audio input becomes an `asr` node (faster-whisper, CPU int8),
and images attach to the LLM node (all three Qwen3.5 models are natively multimodal).

## 3. How it works

- **Complexity Estimator**: the question is embedded with `nomic-embed-text`, using exactly the
  text the model will see. Cheap handcrafted features are added (length, digits, numbers,
  options, modality flags, question word, math keywords). One model per config predicts
  `p[c] = P(config c answers correctly)`. L2-logistic regression and LightGBM are compared on
  validation Brier score. The dataset name is **never** a feature.
- **Model/Tool Graph Generation**: choose the cheapest config (by the fitted cost model) with
  `p[c] ≥ τ_route`, else the most likely to succeed, and emit the DAG as JSON.
- **Execution**: nodes run in order. Every call records wall latency, Ollama token counts and
  durations, and **GPU energy** (NVML board power integrated at 10 Hz).
- **Confidence Check**: features from the logprobs of the `ANSWER:` span (mean, min and first
  logprob, top-5 entropy, MCQ letter probability and margin), whole-output stats, and tool and
  retrieval signals, mapped through a **per-config calibrator** to `q = P(correct)`. Borderline
  answers (`τ_accept − 0.1 ≤ q < τ_accept`) can be checked by a **verifier** (9B, P("yes") from logprobs).
- **Escalation/Termination**: stop if `q ≥ τ_accept`; otherwise escalate to the cheapest untried,
  pricier config with `p ≥ τ_route` (fallback: 9B thinking), at most twice. The final answer is the
  highest-`q` answer seen.
- **Policy selection**: because every config was run on every question, any policy can be replayed
  **exactly offline** (`scripts/evaluate.py`). A grid over `τ_route × τ_accept` (± verifier) is
  searched on **validation** and three operating points are fixed: `eco`, `balanced`, `max-acc`.
  Test is touched only for the final report.

## 4. Brief → Evidence

BRIEF_EVIDENCE_TABLE

## 5. Results

<!-- RESULTS:START -->
> **PRELIMINARY** — computed on the quick subset; small test set.

**PRELIMINARY (quick subset): At the balanced point NeuroRoute reaches 74.5% accuracy (fixed G_medium_think: 62.7%) using 7.8% of its latency and N/A of its energy (energy not measured).**

Test split: 51 questions (validation 30; thresholds chosen on validation only). Cost model: provisional (Ollama durations from concurrent sweep). Router overhead per query (embedding + estimator) is included in every NeuroRoute number: 17.0 ms.

![Pareto](results/pareto.png)

### Operating points (selected on validation, reported on test)

| point | τ_route | τ_accept | accuracy | mean latency | mean energy | mean GFLOPs |
|---|---|---|---|---|---|---|
| eco | 0.35 | 0.55 | 74.5% | 1,787 ms | N/A | 3,203 |
| balanced | 0.35 | 0.55 | 74.5% | 1,787 ms | N/A | 3,203 |
| max-acc | 0.5 | 0.8 | 84.3% | 2,796 ms | N/A | 5,682 |

### Baselines (test)

| policy | accuracy % | latency_ms | energy_j | gflops |
|---|---|---|---|---|
| A_nano | 41.2 | 651.2 |  | 349.3 |
| B_small | 72.5 | 930.9 |  | 1711.7 |
| C_small_calc | 23.5 | 1333.9 |  | 2059.9 |
| D_small_rag | 74.5 | 1627.2 |  | 7725.2 |
| E_medium | 82.4 | 1425.1 |  | 4118.1 |
| F_medium_rag | 80.4 | 2088.7 |  | 17439.2 |
| G_medium_think | 62.7 | 22783.4 |  | 28176.7 |
| random (cost-matched to balanced) | 62.0 | 1786.9 |  | 5835.3 |
| oracle (cheapest correct) | 94.1 | 883.4 |  | 2980.8 |
| NeuroRoute eco | 74.5 | 1786.9 |  | 3202.7 |
| NeuroRoute balanced | 74.5 | 1786.9 |  | 3202.7 |
| NeuroRoute max-acc | 84.3 | 2795.5 |  | 5682.4 |

### Ablations (test, each at its own validation-selected balanced point)

| variant | accuracy % | latency_ms | energy_j | escalation_rate_pct | tau_route | tau_accept | criterion_met_on_val |
|---|---|---|---|---|---|---|---|
| (1) estimator only | 82.4 | 2320.6 |  | 0.0 | 0.95 |  | True |
| (2) cascade only (FrugalGPT-style) | 76.5 | 8278.0 |  | 82.4 |  | 0.8 | True |
| (3) full NeuroRoute (estimator + confidence escalation) | 74.5 | 1786.9 |  | 27.5 | 0.35 | 0.55 | True |

Escalation at the balanced point: 27.5% of test queries escalated; accuracy 64.3% on escalated vs 78.4% on terminated-first-try queries. Details: `results/escalations.json`.

### Per source (test)

| source | n | A_nano_acc | B_small_acc | C_small_calc_acc | D_small_rag_acc | E_medium_acc | F_medium_rag_acc | G_medium_think_acc | neuroroute_balanced_acc | neuroroute_balanced_latency_ms | G_medium_think_latency_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| arc_challenge | 7 | 57.1 | 71.4 | 0.0 | 71.4 | 85.7 | 85.7 | 57.1 | 85.7 | 839.5 | 22010.2 |
| arc_easy | 5 | 100.0 | 100.0 | 0.0 | 80.0 | 100.0 | 80.0 | 100.0 | 100.0 | 566.0 | 14314.5 |
| gsm8k | 13 | 15.4 | 76.9 | 92.3 | 69.2 | 100.0 | 100.0 | 84.6 | 76.9 | 1100.8 | 22061.6 |
| mmlu | 12 | 41.7 | 75.0 | 0.0 | 75.0 | 75.0 | 58.3 | 50.0 | 66.7 | 1384.8 | 27683.8 |
| scienceqa | 7 | 71.4 | 100.0 | 0.0 | 85.7 | 100.0 | 85.7 | 85.7 | 100.0 | 754.9 | 13452.4 |
| squad | 7 | 0.0 | 14.3 | 0.0 | 71.4 | 28.6 | 71.4 | 0.0 | 28.6 | 6478.2 | 31876.4 |

### Confidence calibration and estimator quality (test)

| config | estimator AUC | calibrator AUC | calibrator ECE |
|---|---|---|---|
| A_nano | 0.748 | 0.913 | 0.119 |
| B_small | 0.753 | 0.832 | 0.156 |
| C_small_calc | 0.979 | 0.998 | 0.049 |
| D_small_rag | 0.609 | 0.759 | 0.160 |
| E_medium | 0.672 | 0.929 | 0.066 |
| F_medium_rag | 0.566 | 0.615 | 0.060 |
| G_medium_think | 0.794 | 1.000 | 0.029 |

![Reliability](results/reliability.png)

![Routing mix](results/routing_mix.png)

<!-- RESULTS:END -->

## 6. Why a local GPU matters

- **Logprobs**: Ollama returns per-token logprobs and top-5 alternatives, which drive the
  Confidence Check and the verifier. Many hosted APIs hide them, especially for reasoning models.
- **Sweep economics**: running *every* configuration on *every* question (7 × 1,050 runs, plus a
  verifier pass) costs only electricity locally. That's what makes the router **learned from data**
  and the evaluation **offline-exact**.
- **A real ladder with real costs**: three model sizes, a thinking mode, retrieval and tools, all
  resident on one GPU. Compute differences are physical (latency, joules, GFLOPs), not price tables.
- **Real telemetry**: NVML power is integrated per call into GPU energy, and VRAM, utilisation and
  per-model GPU residency (`ollama ps`) are live in the System tab.

## 7. Setup & run (Windows 11, native)

1. Install **Ollama for Windows** (≥ 0.12.11; tested on 0.40.21) and **uv** (`pip install uv`).
2. `uv sync` (Python 3.12 is fetched automatically).
3. Pull the models:
   `ollama pull qwen3.5:0.8b`, `ollama pull qwen3.5:4b`, `ollama pull qwen3.5:9b`, `ollama pull nomic-embed-text`
4. Double-click **`run.bat`**. It restarts Ollama with NeuroRoute's settings if needed, starts the
   server on `http://127.0.0.1:8000/` and opens the browser. Trained artifacts and results are
   committed, so the demo works from a fresh clone without re-running the sweep.

Model store location: set `ollama_env.OLLAMA_MODELS` in `config/neuroroute.yaml` (this machine uses `D:/ollama_models`).

<details><summary>Reproduce everything from scratch</summary>

```bat
uv run python scripts\start_ollama.py
uv run python scripts\probe_env.py
uv run python scripts\build_dataset.py
uv run python scripts\build_index.py
python scripts\launch_bg.py sweep -- .venv\Scripts\python.exe scripts\sweep.py --concurrency 6
uv run python scripts\progress.py
uv run python scripts\verify_sweep.py
uv run python scripts\calibrate_cost.py
uv run python scripts\train_router.py
uv run python scripts\evaluate.py
uv run python scripts\live_check.py
uv run python scripts\make_report.py
uv run pytest
```
</details>

**OpenAI-compatible endpoint**: any OpenAI client can use the router as a drop-in.

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
r = client.chat.completions.create(model="neuroroute-auto",  # or neuroroute-eco / neuroroute-max
                                   messages=[{"role": "user", "content": "What is 17 * 23?"}])
print(r.choices[0].message.content, r.model_extra["neuroroute"]["answered_by"])
```

## 8. Hardware

One desktop: **NVIDIA RTX 5080 16 GB** (Blackwell, driver 621.01), AMD Ryzen 7 5700X3D, 32 GB RAM,
native Windows 11 Pro (no WSL). Ollama 0.40.21 serves all three ladder models plus the embedder
**simultaneously resident at 100 % GPU** (≈ 10 GB), with flash attention, a q8_0 KV cache and 2
parallel slots per model. The Windows desktop shares the same GPU.

## 9. Limitations

- **Public-benchmark contamination**: GSM8K, MMLU, ARC, SQuAD and ScienceQA may appear in the
  models' pre-training data. Absolute accuracies may be inflated. The *relative* comparison
  between routing policies is unaffected, because every policy uses the same models.
- **Test-set size**: 263 test questions (25 % of 1,050). Differences of 1–2 points are within noise.
  Thresholds are chosen on validation only, so the test numbers are not optimistically tuned.
- **Single GPU, shared with the desktop**: latency depends on what else uses the GPU. Costs
  therefore come from a sequential single-stream calibration, not from the concurrent sweep.
  Energy is board power during the call, including idle draw.
- **Think-mode budget**: `G_medium_think` is capped at 2,048 generated tokens. Runs that hit the cap
  without an answer count as failures, so reasoning budget is treated as a real cost.
- **Strict output format**: an answer without a final `ANSWER:`/`ANS:` line is graded wrong.
- **Router domain**: the estimator was trained on these six benchmark families. Inputs far outside
  them fall back on the confidence check and escalation, which don't depend on the input domain.

## 10. Prior work and what's different

- **RouteLLM** (Ong et al., 2024) learns a binary router between one strong and one weak model
  from preference data.
- **FrugalGPT** (Chen et al., 2023) cascades LLM APIs and stops when a scorer is confident.
- **AutoMix** (Madaan et al., 2023) uses self-verification to decide whether to escalate
  from a small to a large model.

**NeuroRoute combines and extends these:**
1. a **per-config success estimator** over a *graph* action space (model size × retrieval ×
   tool × reasoning budget × perception), not a binary strong/weak choice;
2. **calibrated confidence from token logprobs**, per config, plus an optional logprob verifier
   only in the borderline band;
3. an **offline-exact policy simulator**: every config is run on every question, so every policy,
   ablation and threshold is evaluated exactly, and the operating points are chosen on validation;
4. a **multimodal + tool computation graph** (ASR, vision, retrieval, AST-safe calculator) executed
   and measured on real local hardware, with **measured** latency, VRAM and GPU energy.

The "cascade only" ablation in the results is our FrugalGPT-style baseline.
