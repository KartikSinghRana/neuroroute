import numpy as np

from neuroroute import costmodel


def test_fit_linear_recovers_coefficients():
    rng = np.random.default_rng(0)
    p = rng.integers(50, 1500, 200).astype(float)
    o = rng.integers(10, 2000, 200).astype(float)
    y = 30 + 0.05 * p + 9.5 * o
    a, b, c = costmodel.fit_linear(p, o, y)
    assert abs(a - 30) < 1e-6 and abs(b - 0.05) < 1e-6 and abs(c - 9.5) < 1e-6


def test_fit_linear_never_negative():
    p = np.array([100.0, 200, 300, 400])
    o = np.array([10.0, 20, 30, 40])
    y = np.array([50.0, 40, 30, 20])  # decreasing => would need negative slope
    assert all(v >= 0 for v in costmodel.fit_linear(p, o, y))


def test_config_cost_adds_overheads_and_gflops():
    cm = {"energy_available": True,
          "models": {m: {"latency": [10.0, 0.1, 10.0], "energy": [1.0, 0.0, 0.5]}
                     for m in ("nano", "small", "medium")},
          "overhead_ms": {"embed": 20.0, "retrieve": 2.0, "calculator": 0.5, "estimator": 1.0},
          "overhead_j": {"embed": 3.0}}
    base = costmodel.config_cost("B_small", 100, 50, cm)
    rag = costmodel.config_cost("D_small_rag", 100, 50, cm)
    assert base["latency_ms"] == 10 + 10 + 500
    assert rag["latency_ms"] == base["latency_ms"] + 22
    assert rag["energy_j"] == base["energy_j"] + 3
    assert base["gflops"] == 2 * 4.0 * 150
    assert costmodel.config_cost("B_small", 100, 50, {**cm, "energy_available": False})[
        "energy_j"] is None
    assert costmodel.router_overhead(cm)["latency_ms"] == 21.0
