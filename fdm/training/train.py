"""Training orchestration: split -> fit -> calibrate -> pick thresholds -> evaluate -> bundle.

Data use, by split (all time-ordered):

* train: model fitting (its last 15% is the early-stopping set for boosting);
* valid: hyper-parameter selection, probability calibration, threshold selection, model choice;
* test: reported metrics only. Nothing is tuned on it. Its rows become the drift reference.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np

from fdm.monitoring.psi import build_reference
from fdm.training.costs import CostConfig, select_thresholds
from fdm.training.metrics import evaluate_scores, holdout_id
from fdm.training.models import (
    CalibrationMethod,
    Calibrator,
    ModelBundle,
    ModelKind,
    fit_lgbm,
    fit_logreg,
    raw_scores_for,
)
from fdm.training.split import Frame, time_split
from fdm.training.tuning import search_lgbm


@dataclass(frozen=True)
class TrainConfig:
    kinds: tuple[ModelKind, ...] = ("logreg", "lgbm")
    n_trials: int = 10
    seed: int = 42
    fractions: tuple[float, float, float] = (0.7, 0.15, 0.15)
    calibration: CalibrationMethod = "platt"
    cost: CostConfig = field(default_factory=CostConfig)
    logreg_c: float = 0.5


@dataclass
class TrainResult:
    bundles: dict[str, ModelBundle]
    selected: str
    split: dict[str, dict[str, Any]]
    timings: dict[str, float]

    @property
    def best(self) -> ModelBundle:
        return self.bundles[self.selected]


def _split_info(f: Frame) -> dict[str, Any]:
    return {"start": f.start(), "end": f.end(), "n": len(f), "n_fraud": int(f.y.sum()), "days": round(f.days(), 2)}


def train_on_frame(frame: Frame, feature_names: list[str], feature_version: str, cfg: TrainConfig,
                   name_prefix: str = "fdm", data_meta: dict[str, Any] | None = None,
                   window: dict[str, str] | None = None) -> TrainResult:
    unknown = [k for k in cfg.kinds if k not in ("logreg", "lgbm")]
    if unknown:
        raise ValueError(f"unknown model kind(s): {unknown}; choose from logreg, lgbm")
    train, valid, test = time_split(frame, cfg.fractions)
    for nm, part in (("train", train), ("valid", valid), ("test", test)):
        if part.y.sum() < 5:
            raise ValueError(f"{nm} split has only {int(part.y.sum())} positives; use a longer window")
    n_fit = int(len(train) * 0.85)
    fit_part, es_part = train.subset(np.arange(len(train)) < n_fit), train.subset(np.arange(len(train)) >= n_fit)

    stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    win = {**(window or {}), "train_start": train.start(), "train_end": train.end(),
           "valid_start": valid.start(), "valid_end": valid.end(), "test_start": test.start(), "test_end": test.end()}
    split = {"train": _split_info(train), "valid": _split_info(valid), "test": _split_info(test)}
    test_holdout = holdout_id(test.ids, test.y)
    bundles: dict[str, ModelBundle] = {}
    timings: dict[str, float] = {}

    for kind in cfg.kinds:
        t0 = time.perf_counter()
        params: dict[str, Any]
        if kind == "logreg":
            est: Any = fit_logreg(train.X, train.y, C=cfg.logreg_c)
            params = {"C": cfg.logreg_c, "class_weight": "balanced"}
        else:
            best, best_val = search_lgbm(fit_part.X, fit_part.y, es_part.X, es_part.y, valid.X, valid.y,
                                         n_trials=cfg.n_trials, seed=cfg.seed)
            est = fit_lgbm(fit_part.X, fit_part.y, es_part.X, es_part.y, best, seed=cfg.seed)
            params = {**best, "n_trials": cfg.n_trials, "best_iteration": int(est.best_iteration_ or 0),
                      "optuna_best_valid_pr_auc": round(best_val, 5)}
        calibrator = Calibrator(cfg.calibration).fit(raw_scores_for(kind, est, valid.X), valid.y)
        p_val = calibrator.transform(raw_scores_for(kind, est, valid.X))
        thresholds = select_thresholds(valid.y, p_val, valid.amount, cfg.cost, valid.days())
        bundle = ModelBundle(
            model_id=f"{name_prefix}-{kind}-{stamp}", kind=kind, estimator=est, calibrator=calibrator,
            feature_names=list(feature_names), feature_version=feature_version, thresholds=thresholds,
            cost=cfg.cost, params={**params, "calibration": cfg.calibration, "seed": cfg.seed},
            window=win, data_meta={**(data_meta or {}), "split": split, "test_holdout_id": test_holdout},
        )
        p_test = bundle.predict_proba(test.X)
        bundle.metrics = {
            "valid": evaluate_scores(valid.y, p_val, valid.amount, bundle.thresholds, cfg.cost, valid.days()),
            "test": evaluate_scores(test.y, p_test, test.amount, bundle.thresholds, cfg.cost, test.days()),
        }
        bundle.reference = build_reference(test.X, bundle.feature_names, p_test, test.y, test.start(), test.end())
        sample = test.X[: min(len(test), 5000)]
        contrib, _ = bundle.contributions(sample)
        imp = np.abs(contrib).mean(axis=0)
        bundle.global_importance = [(feature_names[i], round(float(imp[i]), 5)) for i in np.argsort(-imp)]
        timings[kind] = round(time.perf_counter() - t0, 2)
        bundles[kind] = bundle

    selected = min(bundles, key=lambda k: (bundles[k].metrics["valid"]["expected_cost"],
                                           -bundles[k].metrics["valid"]["pr_auc"]))
    return TrainResult(bundles=bundles, selected=selected, split=split, timings=timings)
