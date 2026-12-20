"""Evaluation metrics: ranking quality, calibration, and money."""

from __future__ import annotations

import hashlib

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score

from fdm.training.costs import CostConfig, Thresholds, decide, expected_cost


def recall_at_precision(y: np.ndarray, p: np.ndarray, precision: float) -> float:
    prec, rec, _ = precision_recall_curve(y, p)
    ok = prec >= precision
    return float(rec[ok].max()) if ok.any() else 0.0


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """ECE over equal-mass bins (equal-width bins are useless at a 1% base rate)."""
    order = np.argsort(p)
    ece = 0.0
    for chunk in np.array_split(order, bins):
        if len(chunk):
            ece += len(chunk) / len(p) * abs(float(p[chunk].mean()) - float(y[chunk].mean()))
    return ece


def holdout_id(txn_ids: np.ndarray, y: np.ndarray) -> str:
    """Fingerprint of an evaluation set (rows + labels). The promotion gate requires equal ids."""
    h = hashlib.sha256()
    order = np.argsort(txn_ids)
    h.update("\n".join(map(str, txn_ids[order])).encode())
    h.update(np.asarray(y)[order].astype(np.int8).tobytes())
    return h.hexdigest()[:16]


def evaluate_scores(y: np.ndarray, p: np.ndarray, amount: np.ndarray, th: Thresholds, cost: CostConfig,
                    days: float) -> dict[str, float]:
    y = np.asarray(y).astype(int)
    has_both = 0 < y.sum() < len(y)
    cb = expected_cost(y, p, amount, th, cost, days)
    n = len(y)
    flagged = decide(p, amount, th) != "approve"
    return {
        "n": float(n),
        "n_fraud": float(y.sum()),
        "fraud_rate": float(y.mean()) if n else 0.0,
        "days": float(days),
        "pr_auc": float(average_precision_score(y, p)) if has_both else 0.0,
        "roc_auc": float(roc_auc_score(y, p)) if has_both else 0.0,
        "recall_at_p50": recall_at_precision(y, p, 0.5) if has_both else 0.0,
        "recall_at_p80": recall_at_precision(y, p, 0.8) if has_both else 0.0,
        "brier": float(brier_score_loss(y, p)) if n else 0.0,
        "ece": expected_calibration_error(y, p) if n else 0.0,
        "expected_cost": cb.total,
        "cost_per_1k_txn": 1000.0 * cb.total / max(n, 1),
        "no_model_cost": cb.no_model_cost,
        "savings_pct": cb.savings_pct,
        "missed_fraud_loss": cb.missed_fraud_loss,
        "review_cost": cb.review_cost,
        "false_decline_cost": cb.false_decline_cost,
        "alerts_per_day": cb.alerts_per_day,
        "n_review": float(cb.n_review),
        "n_decline": float(cb.n_decline),
        "recall_at_threshold": cb.n_fraud_caught / cb.n_fraud if cb.n_fraud else 0.0,
        "precision_at_threshold": float(y[flagged].mean()) if flagged.any() else 0.0,
        "fraud_amount_stopped_pct": 100.0 * cb.fraud_amount_stopped / cb.fraud_amount_total
        if cb.fraud_amount_total else 0.0,
    }
