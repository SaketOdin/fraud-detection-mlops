from __future__ import annotations

from fdm.registry.gate import GateRules, decide


def m(pr_auc: float, cost: float, alerts: float = 10.0) -> dict[str, float]:
    return {"pr_auc": pr_auc, "expected_cost": cost, "alerts_per_day": alerts}


def test_first_model_promoted_on_absolute_checks():
    d = decide(m(0.5, 1000), "h1")
    assert d.promote and "same_holdout" not in d.checks


def test_first_model_rejected_below_floor_or_over_capacity():
    assert not decide(m(0.1, 1000), "h1").promote
    assert not decide(m(0.5, 1000, alerts=500), "h1", rules=GateRules(alerts_per_day=60)).promote


def test_challenger_must_beat_on_both_cost_and_pr_auc():
    champ = m(0.60, 1000)
    assert decide(m(0.65, 900), "h", champ, "h").promote
    assert not decide(m(0.65, 1100), "h", champ, "h").promote  # better ranking, costs more
    assert not decide(m(0.55, 900), "h", champ, "h").promote  # cheaper, worse ranking
    assert not decide(m(0.60, 1000), "h", champ, "h").promote  # a tie is not a win


def test_margins_apply():
    champ = m(0.60, 1000)
    rules = GateRules(min_pr_auc_gain=0.02, min_cost_reduction_pct=5)
    assert not decide(m(0.61, 900), "h", champ, "h", rules).promote
    assert not decide(m(0.65, 960), "h", champ, "h", rules).promote
    assert decide(m(0.65, 940), "h", champ, "h", rules).promote


def test_different_holdouts_are_never_compared():
    d = decide(m(0.9, 10), "h-new", m(0.5, 1000), "h-old")
    assert not d.promote and not d.checks["same_holdout"]
    assert any("mismatch" in r for r in d.reasons)
