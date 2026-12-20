"""Model cards, rendered per registered version from the bundle itself.

The section list mirrors ``docs/MODEL_CARD_TEMPLATE.md``; a test keeps the two in sync.
"""

from __future__ import annotations

from typing import Any

from fdm.features.definitions import DESCRIPTIONS
from fdm.training.models import ModelBundle

SECTIONS = [
    "Model details",
    "Intended use",
    "Training data",
    "Features",
    "Training procedure",
    "Evaluation",
    "Decision thresholds and cost model",
    "Explanations",
    "Promotion",
    "Limitations and risks",
    "Monitoring",
]

_METRIC_ROWS = [
    ("pr_auc", "PR-AUC", "{:.4f}"),
    ("roc_auc", "ROC-AUC", "{:.4f}"),
    ("recall_at_p80", "Recall @ precision 0.80", "{:.3f}"),
    ("recall_at_p50", "Recall @ precision 0.50", "{:.3f}"),
    ("expected_cost", "Expected cost (USD)", "{:,.0f}"),
    ("no_model_cost", "Cost with no model (USD)", "{:,.0f}"),
    ("savings_pct", "Savings vs no model (%)", "{:.1f}"),
    ("cost_per_1k_txn", "Cost per 1k transactions (USD)", "{:.2f}"),
    ("alerts_per_day", "Analyst alerts / day", "{:.1f}"),
    ("recall_at_threshold", "Fraud caught at thresholds", "{:.3f}"),
    ("precision_at_threshold", "Precision of flagged", "{:.3f}"),
    ("brier", "Brier score", "{:.5f}"),
    ("ece", "ECE (equal-mass bins)", "{:.5f}"),
    ("n", "Rows", "{:,.0f}"),
    ("n_fraud", "Fraud rows (observed labels)", "{:,.0f}"),
]


def _metrics_table(metrics: dict[str, dict[str, float]]) -> str:
    splits = [s for s in ("valid", "test", "holdout") if s in metrics]
    lines = ["| Metric | " + " | ".join(splits) + " |", "|---|" + "---|" * len(splits)]
    for key, label, fmt in _METRIC_ROWS:
        cells = [fmt.format(metrics[s][key]) if key in metrics[s] else "-" for s in splits]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_model_card(bundle: ModelBundle, name: str, version: str, gate: dict[str, Any] | None = None) -> str:
    w = bundle.window
    split = bundle.data_meta.get("split", {})
    gen = bundle.data_meta.get("generator", {})
    seed = gen.get("seed", bundle.data_meta.get("seed", "n/a"))
    top = bundle.global_importance[:10]
    imp_lines = "\n".join(
        f"| {i + 1} | `{f}` | {DESCRIPTIONS.get(f, f)} | {v:.4f} |" for i, (f, v) in enumerate(top)
    )
    split_lines = "\n".join(
        f"| {s} | {info.get('start', '')[:19]} | {info.get('end', '')[:19]} | {info.get('n', 0):,} | "
        f"{info.get('n_fraud', 0):,} |"
        for s, info in split.items()
    )
    params = ", ".join(f"`{k}={v}`" for k, v in sorted(bundle.params.items()))
    th = bundle.thresholds
    c = bundle.cost
    decline = "never (precision target not reachable on validation)" if th.decline > 1 else f"p >= {th.decline:.4f}"
    review = "never (capacity or cost)" if th.review >= 1e11 else f"${th.review:,.2f}"
    gate_md = "Not evaluated yet (registered as challenger)."
    if gate:
        verdict = "PROMOTED" if gate.get("promote") else "REJECTED"
        gate_md = f"**{verdict}** on holdout `{gate.get('holdout_id')}`.\n\n" + "\n".join(
            f"- {r}" for r in gate.get("reasons", []))

    return f"""# Model card: {name} v{version}

> Trained on **synthetic data** (generator seed {seed}). Numbers below describe behaviour on that
> synthetic distribution only and do not transfer to real card-fraud data.

## Model details

| | |
|---|---|
| Registered name / version | `{name}` / `{version}` |
| Model id | `{bundle.model_id}` |
| Family | `{bundle.kind}` ({'LightGBM gradient boosting' if bundle.kind == 'lgbm' else 'logistic regression'}) |
| Calibration | {bundle.params.get('calibration', 'platt')} on the validation window |
| Feature version | `{bundle.feature_version}` ({len(bundle.feature_names)} features) |
| Created | {bundle.created_at} |

## Intended use

Real-time scoring of card authorisations into approve / review / decline, with the top reasons
for each decision. Reviews go to a human analyst queue; declines are automatic only above a
high-precision threshold. Not intended for credit decisions, customer profiling, or any use on
data that does not follow the feature definitions in `fdm/features/definitions.py`.

## Training data

Synthetic transactions from `fdm.data.generator` (customers, merchants, devices, card-present and
online, planted card-testing, account-takeover, merchant-collusion and amount-anomaly fraud, plus
unlearnable friendly-fraud label noise). Labels are those observed at `as_of = {w.get('as_of', 'n/a')}`;
rows younger than the label-maturity window were excluded.

| Split | Start | End | Rows | Fraud |
|---|---|---|---|---|
{split_lines}

## Features

Point-in-time features computed only from events strictly before each transaction: velocity
counts and spend per card / device / merchant over 1h / 24h / 7d, time since the card's last
transaction, geo distance and implied speed from the previous transaction, device novelty and
age on the card, amount relative to the card's 7-day mean, merchant risk from past labels only
(label delay respected), hour / night flag and merchant category.

## Training procedure

Time-based split (train < valid < test). Class imbalance handled with
{'class weights (`class_weight=balanced`)' if bundle.kind == 'logreg' else '`scale_pos_weight` (tuned)'};
probabilities recalibrated on the validation window. Parameters: {params}.

## Evaluation

{_metrics_table(bundle.metrics)}

## Decision thresholds and cost model

Chosen on the validation window to minimise expected cost under an analyst-capacity constraint.
The review rule is amount-aware: it compares expected loss in dollars, not the probability alone.

- Decline automatically if {decline}.
- Otherwise review if the expected loss p x (amount + ${th.chargeback_fee:.0f}) is at least {review}.
- Missed fraud costs the amount + ${c.chargeback_fee:.0f} chargeback fee; each review costs
  ${c.review_cost:.2f}; each false decline costs ${c.false_decline_cost:.2f}.
- Capacity: {c.alerts_per_day:.0f} alerts/day; auto-decline needs validation precision >= {c.decline_precision:.2f}.

## Explanations

Global importance = mean |SHAP| on the test window (log-odds units). Per-prediction reasons use
the same SHAP values.

| # | Feature | Meaning | Mean abs SHAP |
|---|---|---|---|
{imp_lines}

## Promotion

{gate_md}

## Limitations and risks

- Synthetic data: patterns are planted and cleaner than reality; absolute numbers are not evidence
  of real-world performance.
- Labels are delayed and incomplete (some frauds are never reported, some disputes are friendly
  fraud); metrics on recent windows are biased low until labels mature.
- Merchant risk adapts only as fast as labels arrive; a brand-new collusion ring is invisible to it.
- Thresholds are tied to the cost assumptions above; change the costs and re-select thresholds.
- Fairness: no protected attributes are used, but location features can proxy for them on real data
  and would need a disparate-impact review before production use.

## Monitoring

PSI per feature and on the score distribution against the frozen reference (test window,
{bundle.reference.n if bundle.reference else 0:,} rows), plus PR-AUC / cost decay once labels mature.
Retraining is recommended on major drift (PSI > 0.2) or a material PR-AUC drop. See `fdm monitor`.
"""
