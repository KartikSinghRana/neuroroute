# NeuroRoute — a learned computation path for every input, on one local GPU

**NeuroRoute** is an adaptive inference system. For each input it decides which model to run,
whether to use retrieval, vision, audio or a calculator, whether a second model should verify the
answer, how much compute to spend, and when to stop. The router is not hand-written if-else. It is
**learned from real GPU runs**: every configuration on every benchmark question (7,350 runs) on a single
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
    I["Input<br/>text · image · audio→ASR"] --> CE["Complexity Estimator<br/>embedding + features → p[c] for 7 configs"]
    CE --> GG["Model/Tool Graph Generation<br/>cheapest config with p ≥ τ_route → DAG"]
    GG --> EX["Execution<br/>retrieve · LLM 0.8B/4B/9B · think · calculator"]
    EX --> CC["Confidence Check<br/>logprob features → calibrated q<br/>borderline → verifier"]
    CC -->|"q ≥ τ_accept"| T["Termination<br/>answer + cost"]
    CC -->|"q < τ_accept"| ES["Escalation<br/>next cheapest config with p ≥ τ_route,<br/>else 9B think · max 2"]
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

<!-- EVIDENCE:START -->
| brief requirement | where | evidence (test split unless noted) |
|---|---|---|
| ≥ 3 computational components / models | `config/neuroroute.yaml`, `neuroroute/backends/ollama.py`, `neuroroute/nodes/` | Ladder `qwen3.5:0.8b`, `qwen3.5:4b`, `qwen3.5:9b`, plus `nomic-embed-text` and faster-whisper; all resident at 100% GPU: True (`results/env_probe.json`). 7 configs × 5 node types. |
| Dynamic routing | `neuroroute/estimator/`, `neuroroute/planner.py` | At balanced, test queries were answered by 6 different configs (B_small 153, A_nano 39, D_small_rag 39, E_medium 13, F_medium_rag 10, C_small_calc 9; `results/escalations.json`, `results/routing_mix.png`). |
| Confidence estimation | `neuroroute/confidence.py`, `artifacts/` | Per-config calibrated logprob confidence; test ECE 0.004–0.081, AUC 0.754–0.999 (`results/reliability.png`). |
| Cost & latency tracking | `neuroroute/costmodel.py`, `neuroroute/telemetry.py`, `scripts/calibrate_cost.py` | Per-call latency, tokens, NVML GPU energy and GFLOPs; fitted per-model cost model (`results/costmodel.json`); live mean latency 748 ms vs cost-model estimate 711 ms (`results/live_check.json`). |
| Automatic escalation | `neuroroute/policy.py`, `neuroroute/engine.py` | 2.7% of test queries escalated at balanced (paths: A_nano > B_small ×4, B_small > D_small_rag ×2, B_small > G_medium_think ×1); ≤ 2 escalations; drawn live as dashed red edges in the UI. |
| Measurable improvement over a fixed pipeline | `scripts/evaluate.py`, `results/metrics.json`, `results/pareto.png` | 84.8% vs 63.5% for fixed G_medium_think, at 6.2% of its latency and 4.4% of its energy; same accuracy as the best fixed config (F_medium_rag) at 73% of its latency; cost-matched random router 64.0%. |
| Retrieval decision | `neuroroute/nodes/retrieve.py`, `scripts/build_index.py` | 19% of test queries answered with retrieval; closed-book SQuAD 68.4% routed vs 18.4% for fixed B_small (`results/per_source.csv`). |
| Vision decision | `neuroroute/query.py`, `neuroroute/planner.py`, `neuroroute/nodes/llm.py` | Image inputs are attached to the multimodal LLM node; ScienceQA-IMG 94.7% at balanced. Demo: preset 5 (`docs/img/playground_preset5.png`). |
| Audio decision | `neuroroute/nodes/asr.py` | Audio adds an `asr` node (faster-whisper, CPU int8) whose transcript is routed like text. Demo: preset 6 (`docs/img/playground_preset6.png`). |
| External tool decision | `neuroroute/nodes/calculator.py` (AST whitelist, no eval) | `C_small_calc` reaches 85.5% on GSM8K but 20.9% overall, so the router uses it selectively (9 test queries). |
| Verification by another model | `neuroroute/nodes/verify.py`, `scripts/verify_sweep.py` | 9B P("yes") verifier runs only in the borderline band: 1.5% of queries at balanced; same accuracy as without it at 833 vs 863 ms (`results/ablations.csv`). |
| How much compute to allocate | `neuroroute/planner.py`, `neuroroute/costmodel.py` | Configs range from 347 to 26,409 GFLOPs per query; balanced spends 3,387 on average (13% of G_medium_think). |
| When to stop reasoning | `neuroroute/policy.py` (τ_accept), `config/neuroroute.yaml` (think budget) | 97.3% of test queries terminate after the first config (q ≥ τ_accept). 9B thinking ran on 1 of 263 queries, capped at 2,048 tokens. |
<!-- EVIDENCE:END -->

## 5. Results

<!-- RESULTS:START -->
**At the balanced point NeuroRoute reaches 84.8% accuracy (fixed G_medium_think: 63.5%) using 6.2% of its latency and 4.4% of its energy.**

Against the strongest fixed pipeline (F_medium_rag, chosen on validation: 84.8% on test), NeuroRoute balanced reaches 84.8% at 73% of its latency, and max-acc reaches 87.5% at 445% of its latency.

Test split: 263 questions (validation 157; thresholds chosen on validation only). Cost model: calibrated (sequential single-stream pass, GPU otherwise idle). Router overhead per query (embedding + estimator) is included in every NeuroRoute number: 26.2 ms.

![Pareto](results/pareto.png)

![Pareto energy](results/pareto_energy.png)

### Operating points (selected on validation, reported on test)

| point | τ_route | τ_accept | accuracy | mean latency | mean energy | mean GFLOPs |
|---|---|---|---|---|---|---|
| eco | 0.65 | 0.3 | 84.4% | 819 ms | 133.4 J | 3,021 |
| balanced | 0.7 | 0.3 | 84.8% | 833 ms | 140.1 J | 3,387 |
| max-acc | 0.7 | 0.9 | 87.5% | 5,087 ms | 1,104.9 J | 16,431 |

### Baselines (test)

| policy | accuracy % | latency_ms | energy_j | gflops |
|---|---|---|---|---|
| A_nano | 44.9 | 484.8 | 46.6 | 346.9 |
| B_small | 77.2 | 701.6 | 114.8 | 1802.3 |
| C_small_calc | 20.9 | 823.0 | 137.8 | 2024.6 |
| D_small_rag | 78.7 | 827.7 | 146.5 | 7859.8 |
| E_medium | 81.7 | 914.8 | 194.3 | 4177.2 |
| F_medium_rag | 84.8 | 1143.6 | 253.0 | 17814.3 |
| G_medium_think | 63.5 | 13434.8 | 3152.3 | 26408.8 |
| random (cost-matched to balanced) | 64.0 | 832.9 | 151.8 | 5390.3 |
| oracle (cheapest correct) | 95.8 | 564.2 | 87.2 | 2820.1 |
| NeuroRoute eco | 84.4 | 818.5 | 133.4 | 3020.6 |
| NeuroRoute balanced | 84.8 | 832.9 | 140.1 | 3386.7 |
| NeuroRoute max-acc | 87.5 | 5087.3 | 1104.9 | 16431.3 |

### Ablations (test, each at its own validation-selected balanced point)

| variant | accuracy % | latency_ms | energy_j | escalation_rate_pct | tau_route | tau_accept | criterion_met_on_val |
|---|---|---|---|---|---|---|---|
| (1) estimator only | 86.3 | 778.4 | 132.4 | 0.0 | 0.75 |  | True |
| (2) cascade only (FrugalGPT-style) | 82.9 | 6751.5 | 1455.6 | 93.9 |  | 0.85 | True |
| (3) full NeuroRoute (estimator + confidence escalation) | 84.8 | 863.1 | 146.7 | 3.8 | 0.7 | 0.3 | True |
| (4) full NeuroRoute + borderline verifier | 84.8 | 832.9 | 140.1 | 2.7 | 0.7 | 0.3 | True |

Escalation at the balanced point: 2.7% of test queries escalated; accuracy 71.4% on escalated vs 85.2% on terminated-first-try queries. Details: `results/escalations.json`.

### Per source (test)

| source | n | A_nano_acc | B_small_acc | C_small_calc_acc | D_small_rag_acc | E_medium_acc | F_medium_rag_acc | G_medium_think_acc | neuroroute_balanced_acc | neuroroute_balanced_latency_ms | G_medium_think_latency_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| arc_challenge | 38 | 63.2 | 78.9 | 0.0 | 78.9 | 92.1 | 89.5 | 76.3 | 86.8 | 798.0 | 12842.0 |
| arc_easy | 25 | 92.0 | 96.0 | 0.0 | 88.0 | 96.0 | 88.0 | 92.0 | 100.0 | 555.1 | 9410.6 |
| gsm8k | 62 | 25.8 | 83.9 | 85.5 | 71.0 | 93.5 | 88.7 | 67.7 | 85.5 | 786.8 | 14343.6 |
| mmlu | 62 | 48.4 | 83.9 | 0.0 | 77.4 | 85.5 | 77.4 | 56.5 | 80.6 | 830.2 | 15383.4 |
| scienceqa | 38 | 63.2 | 100.0 | 0.0 | 92.1 | 97.4 | 97.4 | 86.8 | 94.7 | 635.0 | 7093.8 |
| squad | 38 | 2.6 | 18.4 | 5.3 | 73.7 | 21.1 | 71.1 | 13.2 | 68.4 | 1146.4 | 18353.9 |

### Confidence calibration and estimator quality (test)

| config | estimator AUC | calibrator AUC | calibrator ECE |
|---|---|---|---|
| A_nano | 0.733 | 0.869 | 0.081 |
| B_small | 0.761 | 0.885 | 0.055 |
| C_small_calc | 0.978 | 0.990 | 0.038 |
| D_small_rag | 0.631 | 0.810 | 0.044 |
| E_medium | 0.786 | 0.937 | 0.059 |
| F_medium_rag | 0.643 | 0.754 | 0.044 |
| G_medium_think | 0.756 | 0.999 | 0.004 |

![Reliability](results/reliability.png)

![Routing mix](results/routing_mix.png)

### Live check (real engine end-to-end vs offline simulator)

40 test questions, policy `balanced`: live accuracy 87.5% vs simulated 85.0%; same first config on 100% and same final path on 100% of questions; measured live mean latency 748 ms vs cost-model estimate 711 ms.

### Reading the results honestly

- At the balanced point the estimator alone (86.3%, 778 ms) is +1.5 points vs the full system (84.8%, 833 ms), i.e. +4 of 263 test questions: within noise. Most of the saving at low cost comes from the Complexity Estimator picking the right config first.
- The Confidence Check and escalation pay off at higher accuracy: the full test frontier reaches 90.5% at 1,856 ms, versus 87.5% for the estimator alone and 84.4% (at 13,365 ms) for the FrugalGPT-style cascade. These frontier points are shown for illustration and were not used to pick any operating point.
- The `max-acc` rule (highest validation accuracy) chose an expensive point: 87.5% at 5,087 ms on test. It was not re-tuned after seeing test.
- Fixed `G_medium_think` is weak here (63.5%) because the 2,048-token reasoning budget often runs out before an answer. That is why the comparison against the best fixed pipeline is reported as well.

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

The retrieval index in `data/index/` is committed so the demo works offline from a fresh clone. It contains SQuAD v1.1 validation passages (Rajpurkar et al., CC BY-SA 4.0) and chunks of `data/docs/`.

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
