# NeuroRoute — 3-minute demo video script

Setup before recording: close other GPU apps, double-click `run.bat`, wait for the browser to open
and the GPU pill (top right) to show the models loaded. Use the **balanced** policy unless noted.
Every number shown on screen comes from the live run or from `results/` files.

| time | on screen | say (one-liner) | criterion |
|---|---|---|---|
| 0:00–0:15 | Title bar + System tab: 3 Qwen3.5 models + embedder, all **100 % on GPU**, live VRAM/power | "NeuroRoute designs a different computation path for every input, and it all runs on one local RTX 5080." | Presentation |
| 0:15–0:35 | Playground → **preset 1 (trivial fact)**. Stepper lights up through all 6 stages; graph = Input → LLM nano → Answer | "An easy question goes to the 0.8B model. Its answer-token logprobs give a calibrated confidence above τ_accept, so it stops immediately, in milliseconds." | Technical / UX |
| 0:35–0:55 | **Preset 2 (arithmetic)**: graph shows LLM → Calculator | "Word problems are routed to a tool. The model writes an expression, and an AST-whitelisted calculator evaluates it. No eval, no hallucinated arithmetic." | Innovation |
| 0:55–1:25 | **Preset 3 (hard reasoning)**: low q → dashed red **escalate** edge appears live → larger model / thinking mode | "Here the first answer's confidence is below τ_accept, so the router escalates to the 9B model with a reasoning budget. That's automatic escalation and deciding how much compute to spend, live." | Problem solving |
| 1:25–1:40 | **Preset 4 (handbook question)** → retrieve node, top passages | "A question about a private document triggers retrieval. The estimator learned when retrieval pays off." | Technical |
| 1:40–1:55 | **Preset 5 (image)** and **preset 6 (spoken question)** → ASR node appears in the graph | "Images go straight into the multimodal models, and audio is transcribed by Whisper on the CPU first. Perception nodes are added to the graph automatically." | UX |
| 1:55–2:15 | Switch mode to **Compare** on preset 2 → measured side-by-side table | "Against the fixed 9B thinking pipeline: same answer, a fraction of the latency and energy, measured on this GPU right now." | Impact |
| 2:15–2:45 | **Benchmarks** tab: headline sentence, Pareto chart (hover), ablations | "The router is learned from 7,350 real runs: every config on every question. Because of that, every policy can be replayed exactly offline. Thresholds are picked on validation and reported on test. Full NeuroRoute beats each ablation and the cost-matched random router." | Technical / Impact |
| 2:45–3:00 | README Brief → Evidence table; `run.bat`; OpenAI-compatible endpoint snippet | "One command to run, an OpenAI-compatible endpoint so any app can use the router as a drop-in, and every number traces back to a results file." | Scalability |

## Backup lines for Q&A
- *Why not just use the biggest model?* The Pareto chart shows it: accuracy per joule and per second.
- *How is confidence computed?* From the logprobs of the answer tokens (plus MCQ letter margins),
  through a per-config logistic calibrator. The reliability diagram shows it is calibrated.
- *Isn't this overfit?* Thresholds and model choices are selected on validation only. Test is
  reported once, and `live_check.py` confirms the offline simulator matches the live engine.
