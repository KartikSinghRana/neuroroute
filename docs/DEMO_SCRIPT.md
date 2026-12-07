# NeuroRoute — 3-minute demo video script

**Before recording:**
- Close other GPU apps.
- Double-click `run.bat`, wait for the browser to open, and wait for the GPU pill (top right) to show the models loaded.
- Use the **balanced** policy unless noted (preset 3 switches to **max-acc** by itself).

Numbers quoted below come from `results/metrics.json` (test split, 263 questions). Numbers read
off the screen come from the live run.

| time | on screen | say (one-liner) | criterion |
|---|---|---|---|
| 0:00–0:15 | **System** tab: 3 Qwen3.5 models + embedder, all **100% on GPU**, live VRAM and power | "NeuroRoute designs a different computation path for every input, and it all runs on one local RTX 5080." | Presentation |
| 0:15–0:35 | Playground → **preset 1 (easy science MCQ)**. The stepper lights up through all 6 stages; the graph is Input → LLM (0.8B) → Answer, and the gauge shows q above τ_accept | "An easy question goes to the 0.8B model. The logprob of its answer letter gives a calibrated confidence above τ_accept, so it stops right there, in about half a second." | Technical / UX |
| 0:35–0:55 | **Preset 2 (arithmetic)**: the graph shows LLM (4B) → Calculator | "Word problems are routed to a tool. The model writes an expression, and an AST-whitelisted calculator evaluates it. No eval, no hallucinated arithmetic." | Innovation |
| 0:55–1:25 | **Preset 3 (hard multi-step, max-acc)**: 9B → dashed red **escalate** edge → 9B + retrieval → escalate → 9B thinking | "Here each answer's confidence stays below τ_accept, so the router escalates twice, ending at the 9B model with a reasoning budget. That's automatic escalation, compute allocation and deciding when to stop, all live." | Problem solving |
| 1:25–1:40 | **Preset 4 (handbook question)**: a retrieve node, the top passages, then the 9B model | "A question about a private document triggers retrieval. The estimator learned from data when retrieval pays off." | Technical |
| 1:40–1:55 | **Preset 5 (image)**, then **preset 6 (spoken question)**: an ASR node appears and the transcript is routed like text (answer 35) | "Images go straight into the multimodal models, and audio is transcribed by Whisper on the CPU first. Perception nodes are added to the graph automatically." | UX |
| 1:55–2:15 | Switch mode to **Compare** on preset 2: side-by-side measured table | "Against the fixed 9B thinking pipeline: the same answer for a fraction of the latency and energy, measured on this GPU right now." | Impact |
| 2:15–2:45 | **Benchmarks** tab: headline sentence, Pareto chart (hover the points), ablation table | "Every config was run on every question, 7,350 real runs, so every policy replays exactly offline. Thresholds are picked on validation and reported on test. At the balanced point: 84.8% accuracy, versus 63.5% for fixed 9B thinking, at 6% of its latency and 4% of its energy. It matches the best fixed pipeline at 73% of its latency, and a cost-matched random router gets 64%." | Technical / Impact |
| 2:45–3:00 | README Brief → Evidence table; `run.bat`; the OpenAI-compatible endpoint snippet | "One command to run, an OpenAI-compatible endpoint so any app can use the router as a drop-in, and every number traces back to a results file." | Scalability |

## Backup lines for Q&A
- *Why not just use the biggest model?* The Pareto chart answers it. Fixed 9B thinking is the
  most expensive option and runs out of its 2,048-token budget often. Routing gets higher accuracy
  per second and per joule.
- *How is confidence computed?* From the logprobs of the answer tokens (plus MCQ letter margins),
  through a per-config logistic calibrator. Test ECE is 0.004–0.081, and the reliability
  diagram shows it.
- *Does escalation actually help?* At the cheap balanced point, the estimator alone is level with
  the full system (+4 of 263 questions, within noise): picking the right config first does most
  of the work. Escalation pays off higher up the curve. The full frontier reaches 90.5% at about
  1.9 s, versus 87.5% for the estimator alone, and the FrugalGPT-style cascade needs about 13 s for
  84%. We report all of this in the README rather than hiding it.
- *Isn't this overfit?* Thresholds and model choices are selected on validation only. Test is
  reported once, and `live_check.py` confirms that the live engine took the same path as the
  offline simulator on 40 of 40 test questions.
