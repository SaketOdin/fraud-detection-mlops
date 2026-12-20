from __future__ import annotations

import numpy as np
import pytest

from fdm.training.costs import NEVER, NEVER_LOSS, CostConfig, Thresholds, decide, expected_cost, select_thresholds
from fdm.training.metrics import evaluate_scores, expected_calibration_error, holdout_id, recall_at_precision

COST = CostConfig(chargeback_fee=10, review_cost=5, false_decline_cost=20, alerts_per_day=100, decline_precision=0.9)


def test_expected_cost_by_hand():
    y = np.array([1, 1, 0, 0, 1])
    p = np.array([0.95, 0.5, 0.6, 0.99, 0.1])
    amt = np.array([100.0, 200.0, 50.0, 70.0, 300.0])
    th = Thresholds(review=30.0, decline=0.9, chargeback_fee=10)
    # expected losses: row 1 0.5 * 210 = 105, row 2 0.6 * 60 = 36, row 4 0.1 * 310 = 31 -> all >= 30
    cb = expected_cost(y, p, amt, th, COST, days=1)
    # declined: rows 0 (fraud, no cost), 3 (legit -> 20); reviewed: rows 1, 2, 4 -> 3 * 5; nothing missed
    assert cb.false_decline_cost == 20 and cb.review_cost == 15 and cb.missed_fraud_loss == 0
    assert cb.total == 35 and cb.no_model_cost == 110 + 210 + 310
    assert cb.n_fraud_caught == 3 and cb.alerts_per_day == 3
    assert list(decide(p, amt, th)) == ["decline", "review", "review", "decline", "review"]
    # the same probability on a smaller amount is not worth a review
    strict = Thresholds(review=32.0, decline=0.9, chargeback_fee=10)
    assert list(decide(p, amt, strict)) == ["decline", "review", "review", "decline", "approve"]
    assert expected_cost(y, p, amt, strict, COST, 1).missed_fraud_loss == 310


def test_thresholds_on_perfect_separation_decline_everything_fraudulent():
    y = np.array([0] * 95 + [1] * 5)
    p = np.concatenate([np.linspace(0.0, 0.3, 95), np.linspace(0.8, 0.9, 5)])
    th = select_thresholds(y, p, np.full(100, 100.0), COST, days=1)
    assert th.decline == pytest.approx(0.8)
    assert th.review == NEVER_LOSS  # nothing left worth reviewing
    assert expected_cost(y, p, np.full(100, 100.0), th, COST, 1).total == 0


def test_review_threshold_near_review_cost_when_calibrated_and_unconstrained():
    rng = np.random.default_rng(3)
    p = rng.beta(0.5, 20, 200_000)
    y = (rng.random(len(p)) < p).astype(int)  # perfectly calibrated by construction
    amt = rng.lognormal(4, 1, len(p))
    cfg = CostConfig(review_cost=5, chargeback_fee=10, alerts_per_day=1e9, decline_precision=0.999)
    th = select_thresholds(y, p, amt, cfg, days=1)
    assert th.review == pytest.approx(5.0, rel=0.5)  # Bayes-optimal: review when expected loss > cost


def test_capacity_constraint_is_respected():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.02).astype(int)
    p = np.clip(0.02 + 0.3 * y + rng.normal(0, 0.1, 5000), 0, 1)
    amt = rng.uniform(10, 500, 5000)
    tight = CostConfig(review_cost=1, alerts_per_day=20, decline_precision=0.999)
    th = select_thresholds(y, p, amt, tight, days=10)
    cb = expected_cost(y, p, amt, th, tight, days=10)
    assert cb.alerts_per_day <= 20
    loose = CostConfig(review_cost=1, alerts_per_day=10_000, decline_precision=0.999)
    th2 = select_thresholds(y, p, amt, loose, days=10)
    assert th2.review <= th.review  # more capacity -> review deeper (lower expected-loss bar)
    assert expected_cost(y, p, amt, th2, loose, 10).total <= cb.total


def test_unreachable_decline_precision_means_never_decline():
    y = np.array([0, 1] * 50)
    p = np.full(100, 0.5)
    th = select_thresholds(y, p, np.full(100, 10.0), COST, days=1)
    assert th.decline == NEVER


def test_recall_at_precision_and_holdout_id():
    y = np.array([1, 1, 0, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.2, 0.1])
    assert recall_at_precision(y, p, 1.0) == pytest.approx(2 / 3)
    assert recall_at_precision(y, p, 0.75) == pytest.approx(1.0)
    ids = np.array(["a", "b", "c"])
    assert holdout_id(ids, np.array([1, 0, 0])) == holdout_id(ids[::-1], np.array([0, 0, 1]))
    assert holdout_id(ids, np.array([1, 0, 0])) != holdout_id(ids, np.array([0, 1, 0]))


def test_ece_and_metric_keys():
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 0.2, 20000)
    y = (rng.random(20000) < p).astype(int)
    assert expected_calibration_error(y, p) < 0.01
    assert expected_calibration_error(y, np.clip(p * 3, 0, 1)) > 0.05
    m = evaluate_scores(y, p, np.full(20000, 50.0), Thresholds(5.0, NEVER), CostConfig(), days=10)
    for k in ("pr_auc", "recall_at_p80", "expected_cost", "cost_per_1k_txn", "savings_pct", "alerts_per_day"):
        assert k in m
