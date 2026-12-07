from neuroroute.planner import choose_config
from neuroroute.policy import PolicyParams, final_index, next_config, simulate

COST = {"A_nano": 100, "B_small": 400, "C_small_calc": 450, "D_small_rag": 500,
        "E_medium": 900, "F_medium_rag": 1000, "G_medium_think": 9000}


def test_choose_cheapest_above_threshold():
    p = dict.fromkeys(COST, 0.2) | {"B_small": 0.7, "E_medium": 0.9}
    assert choose_config(p, COST, 0.6) == "B_small"
    assert choose_config(p, COST, 0.8) == "E_medium"
    # nothing qualifies -> highest p
    assert choose_config(p, COST, 0.95) == "E_medium"


def test_escalation_cheapest_pricier_then_strongest():
    p = dict.fromkeys(COST, 0.1) | {"E_medium": 0.7}
    pp = PolicyParams(tau_route=0.6, tau_accept=0.8)
    assert next_config(p, COST, ["A_nano"], pp) == "E_medium"
    assert next_config(p, COST, ["A_nano", "E_medium"], pp) == "G_medium_think"
    assert next_config(p, COST, ["A_nano", "E_medium", "G_medium_think"], pp) is None


def test_max_escalations_respected():
    p = dict.fromkeys(COST, 0.9)
    pp = PolicyParams(tau_route=0.5, tau_accept=0.99, max_escalations=2)
    out = simulate(p, COST, lambda c: (0.1, False, {"latency_ms": COST[c], "energy_j": 1.0,
                                                    "gflops": 1.0}), pp)
    assert out["escalations"] == 2 and len(out["path"]) == 3
    assert out["latency_ms"] == sum(COST[c] for c in out["path"])


def test_terminate_when_confident():
    p = dict.fromkeys(COST, 0.9)
    pp = PolicyParams(tau_route=0.5, tau_accept=0.6)
    out = simulate(p, COST, lambda c: (0.95, True, {"latency_ms": 1, "energy_j": None,
                                                    "gflops": 1}), pp)
    assert out["path"] == ["A_nano"] and out["correct"]
    assert out["energy_j"] is None


def test_verifier_only_in_borderline_band():
    p = dict.fromkeys(COST, 0.9)
    pp = PolicyParams(tau_route=0.5, tau_accept=0.7, use_verifier=True)
    unit = {"latency_ms": 10, "energy_j": 1, "gflops": 1}
    # q=0.65 is borderline; verifier says yes => accept without escalating, cost includes verifier
    out = simulate(p, COST, lambda c: (0.65, True, unit), pp, lambda c: (0.9, unit))
    assert out["path"] == ["A_nano"] and out["verified"] == 1 and out["latency_ms"] == 20
    # verifier says no => escalate
    out = simulate(p, COST, lambda c: (0.65, False, unit), pp, lambda c: (0.1, unit))
    assert len(out["path"]) > 1
    # q=0.3 is far below the band => no verifier call
    out = simulate(p, COST, lambda c: (0.3, False, unit), pp, lambda c: (0.9, unit))
    assert out["verified"] == 0


def test_final_answer_highest_q_ties_later():
    assert final_index([0.3, 0.7, 0.5]) == 1
    assert final_index([0.5, 0.5]) == 1


def test_cascade_and_estimator_only_ablations():
    p = dict.fromkeys(COST, 0.0)
    casc = PolicyParams(tau_accept=0.9, use_estimator=False)
    out = simulate(p, COST, lambda c: (0.1, False, {"latency_ms": 1, "energy_j": 1, "gflops": 1}),
                   casc)
    assert out["path"] == ["A_nano", "B_small", "E_medium", "G_medium_think"]
    est = PolicyParams(tau_route=0.5, use_confidence=False)
    out = simulate(dict.fromkeys(COST, 0.6), COST,
                   lambda c: (0.0, False, {"latency_ms": 1, "energy_j": 1, "gflops": 1}), est)
    assert out["path"] == ["A_nano"]
