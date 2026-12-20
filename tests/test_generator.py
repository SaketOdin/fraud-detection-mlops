from __future__ import annotations

import numpy as np
import pandas as pd

from fdm.data.generator import GeneratorConfig, generate, label_events_as_of, labels_as_of


def test_seeded_and_reproducible():
    cfg = GeneratorConfig(seed=3, n_customers=150, n_merchants=80, n_days=30)
    a, b = generate(cfg), generate(cfg)
    pd.testing.assert_frame_equal(a.transactions, b.transactions)
    c = generate(GeneratorConfig(seed=4, n_customers=150, n_merchants=80, n_days=30))
    assert not a.transactions["amount"].equals(c.transactions["amount"])


def test_imbalance_patterns_and_labels(small_data):
    t = small_data.transactions
    assert 0.005 <= t["is_fraud"].mean() <= 0.02
    types = set(t.loc[t["is_fraud"] == 1, "fraud_type"])
    assert {"card_testing", "account_takeover", "collusion", "amount_anomaly"} <= types
    fraud = t[t["is_fraud"] == 1]
    assert (fraud["label_ts"] > fraud["ts"] + pd.Timedelta(hours=23)).all()  # labels arrive >= 1 day later
    assert t.loc[t["is_fraud"] == 0, "label_ts"].isna().all()
    ts = t["ts"].to_numpy()
    assert (np.diff(ts.astype("datetime64[us]").astype(np.int64)) > 0).all()  # unique, increasing


def test_labels_as_of_respects_delay(small_data):
    t = small_data.transactions
    mid = t["ts"].min() + (t["ts"].max() - t["ts"].min()) / 2
    observed = labels_as_of(t, mid)
    assert observed.sum() < t["is_fraud"].sum()
    assert (observed <= t["is_fraud"]).all()
    assert (label_events_as_of(small_data.labels, mid)["label_ts"] <= mid).all()


def test_card_testing_pattern_is_small_amount_burst(small_data):
    t = small_data.transactions
    ct = t[t["fraud_type"] == "card_testing"]
    assert (ct["amount"] < 5).mean() > 0.5
    assert ct["is_online"].all()


def test_drift_changes_behaviour():
    cfg = GeneratorConfig(seed=11, n_customers=400, n_merchants=150, n_days=80, drift_start_day=40)
    t = generate(cfg).transactions
    cut = pd.Timestamp(cfg.start) + pd.Timedelta(days=40)
    pre, post = t[t["ts"] < cut], t[t["ts"] >= cut]
    legit_pre, legit_post = pre[pre["is_fraud"] == 0], post[post["is_fraud"] == 0]
    assert legit_post["amount"].median() > 1.2 * legit_pre["amount"].median()
    assert legit_post["is_online"].mean() > legit_pre["is_online"].mean() + 0.05
    ct_pre = pre[pre["fraud_type"] == "card_testing"]["amount"]
    ct_post = post[post["fraud_type"] == "card_testing"]["amount"]
    assert ct_post.median() > ct_pre.median()
