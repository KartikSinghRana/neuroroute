"""Matplotlib figures for results/ (light surface, validated reference palette, thin marks)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#8a8a8a"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
    "legend.frameon": False, "legend.labelcolor": INK2,
})


def _unit(key: str) -> tuple[str, float]:
    return ("Mean latency per query (s, log scale)", 1000.0) if key == "latency_ms" else \
        ("Mean GPU energy per query (J, log scale)", 1.0)


def pareto(metrics: dict, grids: dict, out: Path, key: str = "latency_ms") -> None:
    label, div = _unit(key)
    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=150)
    # router families: frontier lines
    fam = [("full", "NeuroRoute (estimator + confidence escalation)", SERIES[0], "-"),
           ("cascade", "Ablation: cascade only", SERIES[1], "--"),
           ("estimator_only", "Ablation: estimator only", SERIES[2], ":")]
    for mode, name, col, ls in fam:
        pts = [p for p in grids[mode] if p.get(key) is not None]
        if not pts:
            continue
        pts = sorted(pts, key=lambda p: (p[key], -p["accuracy"]))
        front, best = [], -1
        for p in pts:
            if p["accuracy"] > best:
                front.append(p)
                best = p["accuracy"]
        ax.plot([p[key] / div for p in front], [100 * p["accuracy"] for p in front], ls=ls,
                color=col, lw=2, marker="o", ms=3.5, label=name, zorder=3)
    # fixed baselines: neutral points, direct labels
    for c, v in metrics["baselines"].items():
        if v.get(key) is None:
            continue
        ax.scatter(v[key] / div, 100 * v["accuracy"], s=46, color=NEUTRAL, edgecolor="white",
                   linewidth=1.5, zorder=4)
        ax.annotate(c, (v[key] / div, 100 * v["accuracy"]), textcoords="offset points",
                    xytext=(6, -11), fontsize=8.5, color=INK2)
    rnd, orc = metrics["random_router"], metrics["oracle"]
    if rnd.get(key) is not None:
        ax.scatter(rnd[key] / div, 100 * rnd["accuracy"], marker="X", s=60, color=NEUTRAL,
                   edgecolor="white", linewidth=1, zorder=4)
        ax.annotate("random (cost-matched)", (rnd[key] / div, 100 * rnd["accuracy"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=8.5, color=INK2)
    if orc.get(key) is not None:
        ax.scatter(orc[key] / div, 100 * orc["accuracy"], marker="*", s=130, facecolor="white",
                   edgecolor=INK2, linewidth=1.2, zorder=4)
        ax.annotate("oracle (upper bound)", (orc[key] / div, 100 * orc["accuracy"]),
                    textcoords="offset points", xytext=(7, -3), fontsize=8.5, color=INK2)
    # operating points (selected on validation, shown on test)
    groups: dict[tuple, list[str]] = {}
    for name, op in metrics["operating_points"].items():
        t = op["test"]
        if t.get(key) is None:
            continue
        groups.setdefault((round(t[key], 3), round(t["accuracy"], 5)), []).append(name)
    offsets = [((-10, 10), "right"), ((10, -16), "left"), ((-10, -18), "right")]
    for i, ((x, acc), names) in enumerate(groups.items()):
        ax.scatter(x / div, 100 * acc, s=110, color=SERIES[0], edgecolor="white",
                   linewidth=2, zorder=5)
        xy, ha = offsets[i % len(offsets)]
        ax.annotate(" = ".join(names), (x / div, 100 * acc), textcoords="offset points",
                    xytext=xy, fontsize=9.5, color=INK, fontweight="bold", ha=ha)
    ax.set_xscale("log")
    ax.set_xlabel(label)
    ax.set_ylabel("Accuracy on test split (%)")
    pre = " (PRELIMINARY)" if metrics.get("preliminary") else ""
    ax.set_title(f"Accuracy vs cost: NeuroRoute vs fixed pipelines{pre}", loc="left")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _rel_curve(pairs, bins=10):
    p = np.array([a for a, _ in pairs])
    y = np.array([float(b) for _, b in pairs])
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    xs, ys, ns = [], [], []
    for b in range(bins):
        m = idx == b
        if m.sum() >= 5:
            xs.append(p[m].mean())
            ys.append(y[m].mean())
            ns.append(int(m.sum()))
    ece = sum(n / len(p) * abs(x - yy) for x, yy, n in zip(xs, ys, ns))
    return xs, ys, ece


def reliability(conf_pairs, est_pairs, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 5.0), dpi=150)
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--", label="perfect calibration")
    for pairs, name, col in [(conf_pairs, "Confidence Check q (post-execution)", SERIES[0]),
                             (est_pairs, "Complexity Estimator p (pre-execution)", SERIES[1])]:
        xs, ys, ece = _rel_curve(pairs)
        ax.plot(xs, ys, color=col, lw=2, marker="o", ms=5, label=f"{name}, ECE={ece:.3f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted P(correct)")
    ax.set_ylabel("Observed accuracy")
    ax.set_title("Reliability (test, all configs pooled)", loc="left")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def routing_mix(mix: dict, configs: list[str], out: Path) -> None:
    srcs = sorted(mix)
    fig, ax = plt.subplots(figsize=(8.2, 0.55 * len(srcs) + 1.8), dpi=150)
    left = np.zeros(len(srcs))
    for i, c in enumerate(configs):
        vals = np.array([mix[s][c] / max(1, sum(mix[s].values())) for s in srcs]) * 100
        ax.barh(srcs, vals, left=left, color=SERIES[i % len(SERIES)], edgecolor="white",
                linewidth=2, height=0.6, label=c)
        left += vals
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of test questions answered by config (%)")
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_title("Routing mix at the balanced operating point", loc="left")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
