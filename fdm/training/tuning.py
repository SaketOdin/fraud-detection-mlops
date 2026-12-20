"""Small-budget Optuna search for the gradient-boosting model (objective: validation PR-AUC)."""

from __future__ import annotations

from typing import Any

import numpy as np
import optuna
from sklearn.metrics import average_precision_score

from fdm.training.models import fit_lgbm


def search_lgbm(X_fit: np.ndarray, y_fit: np.ndarray, X_es: np.ndarray, y_es: np.ndarray,
                X_val: np.ndarray, y_val: np.ndarray, n_trials: int, seed: int) -> tuple[dict[str, Any], float]:
    """Trees early-stop on ``X_es`` (tail of train); trials are ranked on ``X_val``."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "num_leaves": trial.suggest_int("num_leaves", 15, 127, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 200, log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 50.0, log=True),
        }
        model = fit_lgbm(X_fit, y_fit, X_es, y_es, params, seed=seed)
        trial.set_user_attr("best_iteration", int(model.best_iteration_ or model.n_estimators))
        return float(average_precision_score(y_val, model.predict_proba(X_val)[:, 1]))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial({"num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 40,
                         "colsample_bytree": 0.8, "subsample": 0.8, "reg_lambda": 1.0, "scale_pos_weight": 10.0})
    study.optimize(objective, n_trials=max(n_trials, 1))
    return dict(study.best_params), float(study.best_value)
