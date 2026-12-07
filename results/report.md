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
