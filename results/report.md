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
