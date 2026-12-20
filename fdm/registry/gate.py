"""Champion/challenger promotion gate.

A challenger replaces the champion only if, **on the same holdout** (same rows, same labels,
checked by fingerprint), it has strictly lower expected cost *and* strictly higher PR-AUC (each
by a configurable margin), clears an absolute PR-AUC floor, and keeps the analyst queue within
capacity. With no champion yet, the floor and capacity checks alone decide.

Pure function, no I/O: ``tests/test_gate.py`` covers every branch.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class GateRules:
    min_pr_auc_gain: float = 0.0  # challenger.pr_auc must exceed champion.pr_auc + this
    min_cost_reduction_pct: float = 0.0  # challenger.cost must be below champion.cost * (1 - pct/100)
    floor_pr_auc: float = 0.20
    alerts_per_day: float = 60.0
    capacity_tolerance: float = 1.25  # holdout alert volume may exceed the validation-tuned target a bit


@dataclass
class GateDecision:
    promote: bool
    reasons: list[str]
    checks: dict[str, bool]
    holdout_id: str
    challenger: dict[str, float]
    champion: dict[str, float] | None = None
    rules: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def decide(challenger: dict[str, float], challenger_holdout: str, champion: dict[str, float] | None = None,
           champion_holdout: str | None = None, rules: GateRules | None = None) -> GateDecision:
    """``challenger`` / ``champion`` are metric dicts from ``evaluate_scores`` on the holdout."""
    rules = rules or GateRules()
    checks: dict[str, bool] = {}
    reasons: list[str] = []

    checks["pr_auc_floor"] = challenger["pr_auc"] >= rules.floor_pr_auc
    reasons.append(f"PR-AUC {challenger['pr_auc']:.4f} {'>=' if checks['pr_auc_floor'] else '<'} "
                   f"floor {rules.floor_pr_auc:.2f}")
    cap = rules.alerts_per_day * rules.capacity_tolerance
    checks["within_capacity"] = challenger["alerts_per_day"] <= cap
    reasons.append(f"{challenger['alerts_per_day']:.1f} alerts/day {'<=' if checks['within_capacity'] else '>'} "
                   f"{cap:.1f} allowed")

    if champion is not None:
        checks["same_holdout"] = champion_holdout == challenger_holdout
        if not checks["same_holdout"]:
            reasons.append(f"holdout mismatch: champion {champion_holdout} vs challenger {challenger_holdout}; "
                           "metrics are not comparable")
        cost_bar = champion["expected_cost"] * (1 - rules.min_cost_reduction_pct / 100.0)
        checks["beats_cost"] = challenger["expected_cost"] < cost_bar
        reasons.append(f"expected cost ${challenger['expected_cost']:,.0f} vs champion "
                       f"${champion['expected_cost']:,.0f} (must be < ${cost_bar:,.0f})")
        pr_bar = champion["pr_auc"] + rules.min_pr_auc_gain
        checks["beats_pr_auc"] = challenger["pr_auc"] > pr_bar
        reasons.append(f"PR-AUC {challenger['pr_auc']:.4f} vs champion {champion['pr_auc']:.4f} "
                       f"(must be > {pr_bar:.4f})")
    else:
        reasons.append("no champion yet: promotion decided by the absolute checks only")

    return GateDecision(
        promote=all(checks.values()), reasons=reasons, checks=checks, holdout_id=challenger_holdout,
        challenger=challenger, champion=champion, rules=asdict(rules),
    )
