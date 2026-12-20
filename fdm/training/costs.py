"""Cost model and cost-based decision thresholds.

Three outcomes per transaction, from the calibrated probability ``p`` and the amount:

* ``p >= decline``                                -> auto-decline (no analyst; a legit decline
  costs customer friction);
* otherwise, expected loss ``p * (amount + chargeback_fee) >= review`` -> analyst review (costs
  ``review_cost``; a reviewed fraud is caught);
* otherwise approve (a missed fraud costs the amount plus the chargeback fee).

The review rule is on *expected loss in dollars*, not on ``p``: misclassification costs differ per
transaction (a 5% chance on a $2,000 purchase is worth an analyst's time, a 30% chance on $3 is
not). With perfect calibration and no capacity limit the optimal review threshold is simply
``review_cost``; capacity and calibration error are why it is selected on validation data instead.

``decline`` is the lowest probability whose validation precision reaches ``decline_precision``.
``review`` minimises validation expected cost subject to ``alerts_per_day``. Both are frozen into
the model bundle.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

NEVER = 1.01  # a probability threshold nothing reaches
NEVER_LOSS = 1e12  # an expected-loss threshold nothing reaches


@dataclass(frozen=True)
class CostConfig:
    chargeback_fee: float = 15.0
    review_cost: float = 4.0
    false_decline_cost: float = 12.0
    alerts_per_day: float = 60.0
    decline_precision: float = 0.90

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class Thresholds:
    review: float  # minimum expected loss (USD) that sends a transaction to an analyst
    decline: float  # minimum probability for an automatic decline
    chargeback_fee: float = 15.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class CostBreakdown:
    total: float
    missed_fraud_loss: float
    review_cost: float
    false_decline_cost: float
    no_model_cost: float
    n_review: int
    n_decline: int
    n_fraud_caught: int
    n_fraud: int
    fraud_amount_stopped: float
    fraud_amount_total: float
    alerts_per_day: float

    @property
    def savings_pct(self) -> float:
        return 100.0 * (1 - self.total / self.no_model_cost) if self.no_model_cost > 0 else 0.0


def expected_loss(p: np.ndarray, amount: np.ndarray, chargeback_fee: float) -> np.ndarray:
    out: np.ndarray = p * (amount + chargeback_fee)
    return out


def decide(p: np.ndarray, amount: np.ndarray, th: Thresholds) -> np.ndarray:
    out = np.full(len(p), "approve", dtype=object)
    out[expected_loss(p, amount, th.chargeback_fee) >= th.review] = "review"
    out[p >= th.decline] = "decline"
    return out


def expected_cost(y: np.ndarray, p: np.ndarray, amount: np.ndarray, th: Thresholds, cost: CostConfig,
                  days: float) -> CostBreakdown:
    y = y.astype(bool)
    d = decide(p, amount, th)
    decline = d == "decline"
    review = d == "review"
    flagged = decline | review
    fraud_value = amount + cost.chargeback_fee
    missed = float(fraud_value[y & ~flagged].sum())
    rev = float(review.sum() * cost.review_cost)
    fdc = float((decline & ~y).sum() * cost.false_decline_cost)
    return CostBreakdown(
        total=missed + rev + fdc,
        missed_fraud_loss=missed,
        review_cost=rev,
        false_decline_cost=fdc,
        no_model_cost=float(fraud_value[y].sum()),
        n_review=int(review.sum()),
        n_decline=int(decline.sum()),
        n_fraud_caught=int((y & flagged).sum()),
        n_fraud=int(y.sum()),
        fraud_amount_stopped=float(amount[y & flagged].sum()),
        fraud_amount_total=float(amount[y].sum()),
        alerts_per_day=float(review.sum() / max(days, 1e-9)),
    )


def _decline_threshold(y: np.ndarray, p: np.ndarray, target: float, min_positives: int) -> float:
    order = np.argsort(-p, kind="stable")
    ps, ys = p[order], y[order].astype(bool)
    k = np.arange(1, len(ps) + 1)
    tp = np.cumsum(ys)
    realisable = np.concatenate([ps[1:] < ps[:-1], [True]])  # the score changes after this position
    ok = realisable & (tp / k >= target) & (tp >= min_positives)
    return float(ps[int(k[ok].max()) - 1]) if ok.any() else NEVER


def select_thresholds(y: np.ndarray, p: np.ndarray, amount: np.ndarray, cost: CostConfig, days: float,
                      min_decline_positives: int = 3) -> Thresholds:
    """Pick (review, decline) on a validation set. Exhaustive over distinct expected-loss values."""
    y = y.astype(bool)
    t_decline = _decline_threshold(y, p, cost.decline_precision, min_decline_positives)
    declined = p >= t_decline
    legit_declined = int((declined & ~y).sum())

    rest = ~declined
    el = expected_loss(p[rest], amount[rest], cost.chargeback_fee)
    order = np.argsort(-el, kind="stable")
    els = el[order]
    fraud_value = ((amount[rest] + cost.chargeback_fee) * y[rest])[order]
    caught = np.concatenate([[0.0], np.cumsum(fraud_value)])
    total_fraud = caught[-1]
    n = len(els)
    realisable = np.concatenate([els[1:] < els[:-1], [True]]) if n else np.array([], dtype=bool)
    max_reviews = cost.alerts_per_day * days

    best_k, best_cost = 0, total_fraud + cost.false_decline_cost * legit_declined
    for k in np.flatnonzero(realisable) + 1:
        if k > max_reviews:
            break
        c = (total_fraud - caught[k]) + cost.review_cost * k + cost.false_decline_cost * legit_declined
        if c < best_cost:
            best_k, best_cost = int(k), float(c)
    t_review = float(els[best_k - 1]) if best_k > 0 else NEVER_LOSS
    return Thresholds(review=t_review, decline=t_decline, chargeback_fee=cost.chargeback_fee)
