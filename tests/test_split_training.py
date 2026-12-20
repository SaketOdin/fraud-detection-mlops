from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fdm.features.definitions import FEATURE_NAMES
from fdm.training.models import ModelBundle
from fdm.training.split import mature_window, time_split


def test_mature_window_drops_rows_without_trustworthy_labels(small_data, small_features):
    t = small_data.transactions
    as_of = t["ts"].min() + pd.Timedelta(days=40)
    f = mature_window(small_features, t, FEATURE_NAMES, None, as_of, maturity_days=14)
    assert pd.Timestamp(f.ts.max()) < as_of - pd.Timedelta(days=14)
    truth = t.set_index("txn_id").loc[f.ids, "is_fraud"].to_numpy()
    assert f.y.sum() <= truth.sum()  # some frauds not yet charged back at as_of
    assert (f.y <= truth).all()


def test_time_split_is_ordered_and_disjoint(small_data, small_features):
    t = small_data.transactions
    f = mature_window(small_features, t, FEATURE_NAMES, None, t["ts"].max(), 14)
    tr, va, te = time_split(f)
    assert tr.ts.max() < va.ts.min() and va.ts.max() < te.ts.min()
    assert len(tr) + len(va) + len(te) == len(f)
    with pytest.raises(ValueError):
        time_split(f, (0.5, 0.5, 0.5))


def test_trained_bundles_are_complete(trained):
    assert set(trained.bundles) == {"logreg", "lgbm"}
    for b in trained.bundles.values():
        assert b.thresholds.review > 0 and 0 < b.thresholds.decline <= 1.01
        test = b.metrics["test"]
        assert test["pr_auc"] > 5 * test["fraud_rate"]  # far better than random ranking
        assert test["savings_pct"] > 0
        assert b.reference is not None and set(b.reference.features) == set(FEATURE_NAMES)
        assert b.global_importance[0][1] >= b.global_importance[-1][1]
    assert trained.selected in trained.bundles


def test_calibrated_probabilities_and_roundtrip(tmp_path, trained, small_features):
    b = trained.best
    X = small_features[FEATURE_NAMES].to_numpy(float)[:2000]
    p = b.predict_proba(X)
    assert ((p >= 0) & (p <= 1)).all()
    # calibrated to the base rate, not to the class-weighted training distribution
    assert p.mean() < 0.05
    path = b.save(tmp_path / "bundle.joblib")
    np.testing.assert_allclose(ModelBundle.load(path).predict_proba(X), p)


def test_shap_contributions_are_additive(trained, small_features):
    X = small_features[FEATURE_NAMES].to_numpy(float)[:500]
    for b in trained.bundles.values():
        contrib, base = b.contributions(X)
        np.testing.assert_allclose(contrib.sum(axis=1) + base, b.raw_scores(X), rtol=1e-6, atol=1e-6)
        reasons = b.reasons(X[0], k=3)
        assert len(reasons) <= 3
        assert all(r["contribution"] > 0 for r in reasons)
        assert [r["contribution"] for r in reasons] == sorted((r["contribution"] for r in reasons), reverse=True)


def test_native_treeshap_matches_shap_package(trained, small_features):
    shap = pytest.importorskip("shap")
    b = trained.bundles["lgbm"]
    X = small_features[FEATURE_NAMES].to_numpy(float)[:200]
    ours, _ = b.contributions(X)
    theirs = shap.TreeExplainer(b.estimator.booster_).shap_values(X)
    theirs = theirs[1] if isinstance(theirs, list) else theirs
    np.testing.assert_allclose(ours, theirs, rtol=1e-4, atol=1e-4)
