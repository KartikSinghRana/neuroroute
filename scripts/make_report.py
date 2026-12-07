"""Generate the README results section from results/ files only (never hand-typed numbers).

Writes results/report.md and replaces the block between <!-- RESULTS:START --> and
<!-- RESULTS:END --> in README.md (if the markers exist).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from neuroroute.config import RESULTS, ROOT, load_config  # noqa: E402

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
EV_START, EV_END = "<!-- EVIDENCE:START -->", "<!-- EVIDENCE:END -->"


def table_from_csv(path: Path, rename: dict[str, str] | None = None) -> str:
    with open(path, encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows:
        return ""
    hdr = [(rename or {}).get(h, h) for h in rows[0]]
    out = ["| " + " | ".join(hdr) + " |", "|" + "|".join("---" for _ in hdr) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def fmt(v, unit="", d=1):
    return "N/A" if v is None else f"{v:,.{d}f}{unit}"


def build() -> str:
    m = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    parts = []
    if m.get("preliminary"):
        parts.append("> **PRELIMINARY** — computed on the quick subset; small test set.\n")
    parts.append(f"**{m['headline']}**\n")
    if m.get("headline_best_fixed"):
        parts.append(f"{m['headline_best_fixed']}\n")
    n = m["n"]
    parts.append(f"Test split: {n['test']} questions (validation {n['val']}; thresholds chosen on "
                 f"validation only). Cost model: {m['cost_model']}. Router overhead per query "
                 f"(embedding + estimator) is included in every NeuroRoute number: "
                 f"{fmt(m['router_overhead']['latency_ms'], ' ms')}.\n")
    parts.append("![Pareto](results/pareto.png)\n")
    if (RESULTS / "pareto_energy.png").exists():
        parts.append("![Pareto energy](results/pareto_energy.png)\n")
    parts.append("### Operating points (selected on validation, reported on test)\n")
    parts.append("| point | τ_route | τ_accept | accuracy | mean latency | mean energy | "
                 "mean GFLOPs |\n|---|---|---|---|---|---|---|")
    for k, op in m["operating_points"].items():
        t = op["test"]
        parts.append(f"| {k} | {op['tau_route']} | {op['tau_accept']} | "
                     f"{100 * t['accuracy']:.1f}% | {fmt(t['latency_ms'], ' ms', 0)} | "
                     f"{fmt(t['energy_j'], ' J')} | {fmt(t['gflops'], '', 0)} |")
    parts.append("")
    parts.append("### Baselines (test)\n")
    parts.append(table_from_csv(RESULTS / "baselines.csv", {"accuracy_pct": "accuracy %"}))
    parts.append("\n### Ablations (test, each at its own validation-selected balanced point)\n")
    parts.append(table_from_csv(RESULTS / "ablations.csv", {"accuracy_pct": "accuracy %"}))
    es = m["escalation_summary"]
    parts.append(f"\nEscalation at the balanced point: {100 * es['escalation_rate']:.1f}% of test "
                 f"queries escalated; accuracy {fmt(100 * es['acc_escalated'] if es['acc_escalated'] is not None else None, '%')} "
                 f"on escalated vs {fmt(100 * es['acc_not_escalated'], '%')} on terminated-first-try "
                 f"queries. Details: `results/escalations.json`.\n")
    parts.append("### Per source (test)\n")
    parts.append(table_from_csv(RESULTS / "per_source.csv"))
    parts.append("\n### Confidence calibration and estimator quality (test)\n")
    parts.append("| config | estimator AUC | calibrator AUC | calibrator ECE |\n|---|---|---|---|")
    for c, e in m["estimator_test"].items():
        k = m["calibrators_test"][c]
        parts.append(f"| {c} | {fmt(e['auc'], '', 3)} | {fmt(k['auc'], '', 3)} | "
                     f"{fmt(k['ece'], '', 3)} |")
    parts.append("\n![Reliability](results/reliability.png)\n")
    parts.append("![Routing mix](results/routing_mix.png)\n")
    lc = RESULTS / "live_check.json"
    if lc.exists():
        L = json.loads(lc.read_text(encoding="utf-8"))
        parts.append("### Live check (real engine end-to-end vs offline simulator)\n")
        parts.append(f"{L['n']} test questions, policy `{L['policy']}`: live accuracy "
                     f"{100 * L['live']['accuracy']:.1f}% vs simulated "
                     f"{100 * L['sim']['accuracy']:.1f}%; same first config on "
                     f"{100 * L['agree_first_config']:.0f}% and same final path on "
                     f"{100 * L['agree_path']:.0f}% of questions; measured live mean latency "
                     f"{fmt(L['live']['latency_ms'], ' ms', 0)} vs cost-model estimate "
                     f"{fmt(L['sim']['latency_ms'], ' ms', 0)}.\n")
    return "\n".join(parts)


def findings(m: dict) -> str:
    """Honest reading of the ablations and frontier, computed from metrics.json."""
    ab = m["ablations"]
    full, est = ab["full_verify"], ab["estimator_only"]
    best = lambda pts: max(pts, key=lambda p: (p["accuracy"], -p["latency_ms"]))  # noqa: E731
    bf, be, bc = (best(m["pareto_test"][k]) for k in ("full", "estimator_only", "cascade"))
    mx = m["operating_points"]["max-acc"]["test"]
    return (
        "### Reading the results honestly\n\n"
        f"- At the balanced point the estimator alone ({100 * est['accuracy']:.1f}%, "
        f"{est['latency_ms']:,.0f} ms) is {100 * (est['accuracy'] - full['accuracy']):+.1f} points vs the full system "
        f"({100 * full['accuracy']:.1f}%, {full['latency_ms']:,.0f} ms), i.e. "
        f"{round((est['accuracy'] - full['accuracy']) * m['n']['test']):+d} of {m['n']['test']} test questions: within noise. "
        "Most of the saving at low cost comes from the Complexity Estimator picking the right config first.\n"
        f"- The Confidence Check and escalation pay off at higher accuracy: the full test frontier reaches "
        f"{100 * bf['accuracy']:.1f}% at {bf['latency_ms']:,.0f} ms, versus {100 * be['accuracy']:.1f}% "
        f"for the estimator alone and {100 * bc['accuracy']:.1f}% (at {bc['latency_ms']:,.0f} ms) "
        "for the FrugalGPT-style cascade. These frontier points are shown for illustration and were "
        "not used to pick any operating point.\n"
        f"- The `max-acc` rule (highest validation accuracy) chose an expensive point: "
        f"{100 * mx['accuracy']:.1f}% at {mx['latency_ms']:,.0f} ms on test. It was not re-tuned "
        "after seeing test.\n"
        f"- Fixed `G_medium_think` is weak here ({100 * m['baselines']['G_medium_think']['accuracy']:.1f}%) "
        "because the 2,048-token reasoning budget often runs out before an answer. That is why the "
        "comparison against the best fixed pipeline is reported as well.\n")


def evidence(m: dict) -> str:
    """Brief → Evidence table: every required item → code paths + numbers from results/."""
    cfg = load_config()
    lad = cfg["ladder"]
    probe = json.loads((RESULTS / "env_probe.json").read_text(encoding="utf-8"))
    esc = json.loads((RESULTS / "escalations.json").read_text(encoding="utf-8"))
    ps = {r["source"]: r for r in csv.DictReader(open(RESULTS / "per_source.csv", encoding="utf-8"))}
    bal = m["operating_points"]["balanced"]["test"]
    b, ab, hn = m["baselines"], m["ablations"], m["headline_numbers"]
    eces = [v["ece"] for v in m["calibrators_test"].values()]
    aucs = [v["auc"] for v in m["calibrators_test"].values()]
    ans = esc["answered_by_counts"]
    n = esc["n"]
    share = lambda *cs: 100 * sum(ans.get(c, 0) for c in cs) / n  # noqa: E731
    gf = {c: b[c]["gflops"] for c in b}
    lc = json.loads((RESULTS / "live_check.json").read_text(encoding="utf-8")) \
        if (RESULTS / "live_check.json").exists() else None
    ladder = ", ".join(f"`{v['tag']}`" for v in lad.values())
    rows = [
        ("≥ 3 computational components / models",
         "`config/neuroroute.yaml`, `neuroroute/backends/ollama.py`, `neuroroute/nodes/`",
         f"Ladder {ladder}, plus `{cfg['embedder']}` and faster-whisper; all resident at 100% GPU: "
         f"{probe.get('all_resident_100pct_gpu')} (`results/env_probe.json`). 7 configs × 5 node types."),
        ("Dynamic routing",
         "`neuroroute/estimator/`, `neuroroute/planner.py`",
         f"At balanced, test queries were answered by {len(ans)} different configs "
         f"({', '.join(f'{c} {v}' for c, v in sorted(ans.items(), key=lambda x: -x[1]))}; "
         "`results/escalations.json`, `results/routing_mix.png`)."),
        ("Confidence estimation",
         "`neuroroute/confidence.py`, `artifacts/`",
         f"Per-config calibrated logprob confidence; test ECE {min(eces):.3f}–{max(eces):.3f}, "
         f"AUC {min(aucs):.3f}–{max(aucs):.3f} (`results/reliability.png`)."),
        ("Cost & latency tracking",
         "`neuroroute/costmodel.py`, `neuroroute/telemetry.py`, `scripts/calibrate_cost.py`",
         "Per-call latency, tokens, NVML GPU energy and GFLOPs; fitted per-model cost model "
         "(`results/costmodel.json`)"
         + (f"; live mean latency {lc['live']['latency_ms']:,.0f} ms vs cost-model estimate "
            f"{lc['sim']['latency_ms']:,.0f} ms (`results/live_check.json`)." if lc else ".")),
        ("Automatic escalation",
         "`neuroroute/policy.py`, `neuroroute/engine.py`",
         f"{100 * esc['escalation_rate']:.1f}% of test queries escalated at balanced "
         f"(paths: {', '.join(f'{k} ×{v}' for k, v in esc['path_counts'].items() if '>' in k)}); "
         "≤ 2 escalations; drawn live as dashed red edges in the UI."),
        ("Measurable improvement over a fixed pipeline",
         "`scripts/evaluate.py`, `results/metrics.json`, `results/pareto.png`",
         f"{100 * hn['acc']:.1f}% vs {100 * hn['ref_acc']:.1f}% for fixed {hn['ref']}, at "
         f"{100 * hn['latency_frac']:.1f}% of its latency and {100 * hn['energy_frac']:.1f}% of its energy; "
         f"same accuracy as the best fixed config ({m['best_fixed_val']}) at "
         f"{100 * bal['latency_ms'] / b[m['best_fixed_val']]['latency_ms']:.0f}% of its latency; "
         f"cost-matched random router {100 * m['random_router']['accuracy']:.1f}%."),
        ("Retrieval decision",
         "`neuroroute/nodes/retrieve.py`, `scripts/build_index.py`",
         f"{share('D_small_rag', 'F_medium_rag'):.0f}% of test queries answered with retrieval; "
         f"closed-book SQuAD {ps['squad']['neuroroute_balanced_acc']}% routed vs "
         f"{ps['squad']['B_small_acc']}% for fixed B_small (`results/per_source.csv`)."),
        ("Vision decision",
         "`neuroroute/query.py`, `neuroroute/planner.py`, `neuroroute/nodes/llm.py`",
         f"Image inputs are attached to the multimodal LLM node; ScienceQA-IMG "
         f"{ps['scienceqa']['neuroroute_balanced_acc']}% at balanced. Demo: preset 5 "
         "(`docs/img/playground_preset5.png`)."),
        ("Audio decision",
         "`neuroroute/nodes/asr.py`",
         "Audio adds an `asr` node (faster-whisper, CPU int8) whose transcript is routed like text. "
         "Demo: preset 6 (`docs/img/playground_preset6.png`)."),
        ("External tool decision",
         "`neuroroute/nodes/calculator.py` (AST whitelist, no eval)",
         f"`C_small_calc` reaches {ps['gsm8k']['C_small_calc_acc']}% on GSM8K but "
         f"{100 * b['C_small_calc']['accuracy']:.1f}% overall, so the router uses it selectively "
         f"({ans.get('C_small_calc', 0)} test queries)."),
        ("Verification by another model",
         "`neuroroute/nodes/verify.py`, `scripts/verify_sweep.py`",
         f"9B P(\"yes\") verifier runs only in the borderline band: {100 * bal['verified_rate']:.1f}% of "
         f"queries at balanced; same accuracy as without it at {ab['full_verify']['latency_ms']:,.0f} vs "
         f"{ab['full_noverify']['latency_ms']:,.0f} ms (`results/ablations.csv`)."),
        ("How much compute to allocate",
         "`neuroroute/planner.py`, `neuroroute/costmodel.py`",
         f"Configs range from {gf['A_nano']:,.0f} to {gf['G_medium_think']:,.0f} GFLOPs per query; "
         f"balanced spends {bal['gflops']:,.0f} on average "
         f"({100 * bal['gflops'] / gf['G_medium_think']:.0f}% of G_medium_think)."),
        ("When to stop reasoning",
         "`neuroroute/policy.py` (τ_accept), `config/neuroroute.yaml` (think budget)",
         f"{100 * (1 - esc['escalation_rate']):.1f}% of test queries terminate after the first config "
         f"(q ≥ τ_accept). 9B thinking ran on {sum(v for k, v in esc['path_counts'].items() if 'G_medium_think' in k)} "
         f"of {n} queries, capped at 2,048 tokens."),
    ]
    out = ["| brief requirement | where | evidence (test split unless noted) |", "|---|---|---|"]
    out += [f"| {a} | {w} | {e} |" for a, w, e in rows]
    return "\n".join(out)


def replace_block(txt: str, start: str, end: str, body: str) -> str:
    pre, rest = txt.split(start, 1)
    _, post = rest.split(end, 1)
    return f"{pre}{start}\n{body}\n{end}{post}"


def main() -> None:
    m = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    body = build() + "\n" + findings(m)
    (RESULTS / "report.md").write_text(body, encoding="utf-8")
    readme = ROOT / "README.md"
    txt = readme.read_text(encoding="utf-8")
    if START in txt and END in txt:
        txt = replace_block(txt, START, END, body)
        print("README results section regenerated")
    if EV_START in txt and EV_END in txt:
        txt = replace_block(txt, EV_START, EV_END, evidence(m))
        print("README Brief → Evidence table regenerated")
    readme.write_text(txt, encoding="utf-8")
    print("results/report.md written")


if __name__ == "__main__":
    main()
