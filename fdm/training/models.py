"""Model families, calibration and the deployable model bundle.

A :class:`ModelBundle` is everything serving needs, frozen at training time: the estimator, its
calibrator, the feature list and feature version, the decision thresholds and the cost model they
were optimised for, metrics, and the drift reference profile. It is pickled with joblib and stored
as an MLflow artifact; the registry versions it.

Explanations are SHAP values computed natively:

* LightGBM: ``predict(..., pred_contrib=True)`` is TreeSHAP (the algorithm ``shap.TreeExplainer``
  implements), exact for the tree ensemble, in log-odds space;
* logistic regression: ``coef_j * z_j`` on standardised inputs, which is exact linear SHAP with the
  training mean as the baseline (assuming independent features).

``tests/test_explain.py`` checks additivity (contributions + bias == raw score) and, when the
optional ``shap`` package is installed, agreement with ``shap.TreeExplainer``.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from fdm.monitoring.psi import ReferenceProfile
from fdm.training.costs import CostConfig, Thresholds, decide

ModelKind = Literal["logreg", "lgbm"]
CalibrationMethod = Literal["platt", "isotonic"]


def _threads(n_rows: int) -> dict[str, int]:
    # Thread start-up dominates single-row requests: serve them on one thread, batches on all cores.
    return {"num_threads": 1} if n_rows <= 64 else {}


def raw_scores_for(kind: ModelKind, estimator: Any, X: np.ndarray) -> np.ndarray:
    """Uncalibrated score in log-odds space."""
    if kind == "lgbm":
        # the Booster directly: the sklearn wrapper adds ~1-2 ms of validation per call
        return np.asarray(estimator.booster_.predict(X, raw_score=True, **_threads(len(X))), dtype=float)
    return np.asarray(estimator.decision_function(X), dtype=float)


class Calibrator:
    """Maps raw model scores (log-odds) to probabilities.

    Platt scaling by default: it is monotone, so ranking metrics are unchanged, and it is stable
    with the few hundred positives a validation window holds. Isotonic is available for larger sets.
    Class-weighted training inflates raw probabilities; calibration on the (unweighted, time-later)
    validation window undoes that.
    """

    def __init__(self, method: CalibrationMethod = "platt") -> None:
        self.method = method
        self._model: Any = None

    def fit(self, raw: np.ndarray, y: np.ndarray) -> Calibrator:
        if self.method == "isotonic":
            from sklearn.isotonic import IsotonicRegression

            self._model = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1 - 1e-6).fit(raw, y)
        else:
            with _quiet():
                self._model = LogisticRegression(C=1e6, max_iter=1000).fit(raw.reshape(-1, 1), y)
        return self

    def transform(self, raw: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("calibrator is not fitted")
        if self.method == "isotonic":
            return np.asarray(self._model.predict(raw), dtype=float)
        # Platt: sigmoid(a * raw + b), evaluated directly (sklearn's input checks cost more than the math)
        a, b = float(self._model.coef_[0][0]), float(self._model.intercept_[0])
        out: np.ndarray = 1.0 / (1.0 + np.exp(-(a * np.asarray(raw, dtype=float) + b)))
        return out


@dataclass
class ModelBundle:
    model_id: str
    kind: ModelKind
    estimator: Any
    calibrator: Calibrator
    feature_names: list[str]
    feature_version: str
    thresholds: Thresholds
    cost: CostConfig
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)  # split -> metrics
    window: dict[str, str] = field(default_factory=dict)  # window_start, train_end, valid_end, test_end, as_of
    reference: ReferenceProfile | None = None
    global_importance: list[tuple[str, float]] = field(default_factory=list)
    data_meta: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    # -------------------------------------------------------------- scoring
    def raw_scores(self, X: np.ndarray) -> np.ndarray:
        return raw_scores_for(self.kind, self.estimator, X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.calibrator.transform(self.raw_scores(X))

    def decide(self, p: np.ndarray, amount: np.ndarray) -> np.ndarray:
        return decide(p, amount, self.thresholds)

    def contributions(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """SHAP values per feature (log-odds space) and the per-row base value."""
        if self.kind == "lgbm":
            out = np.asarray(self.estimator.booster_.predict(X, pred_contrib=True, **_threads(len(X))), dtype=float)
            return out[:, :-1], out[:, -1]
        pre = self.estimator[:-1]
        lr = self.estimator[-1]
        z = np.asarray(pre.transform(X), dtype=float)
        contrib = z * lr.coef_[0]
        return contrib, np.full(len(X), float(lr.intercept_[0]))

    def reasons(self, x: np.ndarray, k: int = 3) -> list[dict[str, Any]]:
        """Top-k features pushing this single row toward fraud."""
        contrib, _ = self.contributions(x.reshape(1, -1))
        c = contrib[0]
        top = [i for i in np.argsort(-c)[:k] if c[i] > 0]
        return [{"feature": self.feature_names[i], "value": float(x[i]), "contribution": round(float(c[i]), 4)}
                for i in top]

    # ---------------------------------------------------------- persistence
    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: Path) -> ModelBundle:
        obj = joblib.load(path)
        if not isinstance(obj, ModelBundle):
            raise TypeError(f"{path} does not contain a ModelBundle")
        return obj

    def summary(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "kind": self.kind,
            "feature_version": self.feature_version,
            "thresholds": self.thresholds.to_dict(),
            "window": self.window,
            "metrics": self.metrics,
            "params": self.params,
            "created_at": self.created_at,
        }


# ------------------------------------------------------------------ fitting
def signed_log1p(x: np.ndarray) -> np.ndarray:
    """Compress heavy tails (amounts, counts, seconds) while keeping the sign of signed inputs."""
    out: np.ndarray = np.sign(x) * np.log1p(np.abs(x))
    return out


def make_logreg(C: float = 0.5) -> Pipeline:
    return Pipeline([
        ("log1p", FunctionTransformer(signed_log1p, validate=False)),
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(C=C, class_weight="balanced", max_iter=3000)),
    ])


@contextlib.contextmanager
def _quiet() -> Iterator[None]:
    """Silence API-churn deprecations (sklearn's C -> alpha, LightGBM's eval_set -> eval_X/eval_y)
    whose replacements do not exist in the older versions this project also supports."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*'C' was deprecated.*")
        warnings.filterwarnings("ignore", message=".*'eval_set' is deprecated.*")
        yield


def fit_logreg(X: np.ndarray, y: np.ndarray, C: float = 0.5) -> Pipeline:
    with _quiet():
        return make_logreg(C).fit(X, y)


DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "num_leaves": 31,
    "learning_rate": 0.05,
    "min_child_samples": 40,
    "colsample_bytree": 0.8,
    "subsample": 0.8,
    "subsample_freq": 1,
    "reg_lambda": 1.0,
    "scale_pos_weight": 10.0,
}


def fit_lgbm(X: np.ndarray, y: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
             params: dict[str, Any] | None = None, seed: int = 42, max_rounds: int = 800) -> lgb.LGBMClassifier:
    p = {**DEFAULT_LGBM_PARAMS, **(params or {})}
    model = lgb.LGBMClassifier(
        objective="binary", metric="average_precision", n_estimators=max_rounds, random_state=seed,
        n_jobs=-1, verbose=-1,
        deterministic=True, force_col_wise=True, **p,
    )
    with _quiet():
        model.fit(X, y, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(50, verbose=False)])
    return model
