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
from neuroroute.config import RESULTS, ROOT  # noqa: E402

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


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


def main() -> None:
    body = build()
    (RESULTS / "report.md").write_text(body, encoding="utf-8")
    readme = ROOT / "README.md"
    txt = readme.read_text(encoding="utf-8")
    if START in txt and END in txt:
        pre, rest = txt.split(START, 1)
        _, post = rest.split(END, 1)
        readme.write_text(f"{pre}{START}\n{body}\n{END}{post}", encoding="utf-8")
        print("README results section regenerated")
    print("results/report.md written")


if __name__ == "__main__":
    main()
