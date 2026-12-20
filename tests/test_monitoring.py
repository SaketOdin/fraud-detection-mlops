from __future__ import annotations

import numpy as np

from fdm.features.definitions import FEATURE_NAMES
from fdm.monitoring.drift import monitor
from fdm.monitoring.psi import build_bins
from fdm.training.split import Frame


def test_psi_is_near_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    ref = rng.lognormal(3, 0.6, 20000)
    bins = build_bins(ref)
    assert len(bins.edges) == 9 and abs(sum(bins.expected) - 1) < 1e-9
    assert bins.psi(rng.lognormal(3, 0.6, 20000)) < 0.01
    assert bins.psi(rng.lognormal(3.5, 0.6, 20000)) > 0.2


def test_low_cardinality_features_get_one_bin_per_value():
    flags = np.array([0.0] * 700 + [1.0] * 300)
    bins = build_bins(flags)
    assert bins.edges == [0.5]
    np.testing.assert_allclose(bins.expected, [0.7, 0.3])
    assert bins.psi(np.array([0.0] * 400 + [1.0] * 600)) > 0.2


def _frame_from(features, idx, y=None):
    X = features[FEATURE_NAMES].to_numpy(float)[idx]
    return Frame(ids=features["txn_id"].to_numpy(str)[idx], ts=features["ts"].to_numpy("datetime64[us]")[idx],
                 X=X, y=np.zeros(len(idx), dtype=np.int8) if y is None else y, amount=X[:, 0])


def test_monitor_quiet_on_reference_like_data_and_alerts_on_shift(trained, small_features):
    b = trained.best
    n = len(small_features)
    idx = np.arange(int(n * 0.8), n)
    quiet = monitor(b, _frame_from(small_features, idx), np.zeros(len(idx), bool), "now")
    assert not any(a.startswith("data drift") for a in quiet.alerts)

    shifted = _frame_from(small_features, idx)
    imp = [b.feature_names.index(f) for f, _ in b.global_importance[:3]]
    shifted.X[:, imp] = shifted.X[:, imp] * 5 + 10
    loud = monitor(b, shifted, np.zeros(len(idx), bool), "now")
    assert loud.retrain_recommended
    assert any(a.startswith("data drift") for a in loud.alerts)
    md, html = loud.to_markdown(), loud.to_html()
    assert "RETRAIN RECOMMENDED" in md and "<table>" in html


def test_performance_decay_needs_matured_labels(trained, small_features):
    b = trained.best
    n = len(small_features)
    idx = np.arange(int(n * 0.5), n)
    y = np.zeros(len(idx), dtype=np.int8)
    y[::40] = 1  # random labels: the model cannot rank these -> decay
    rep = monitor(b, _frame_from(small_features, idx, y), np.ones(len(idx), bool), "now")
    assert rep.performance is not None
    assert any(a.startswith("performance decay") for a in rep.alerts)
    none = monitor(b, _frame_from(small_features, idx, y), np.zeros(len(idx), bool), "now")
    assert none.performance is None
